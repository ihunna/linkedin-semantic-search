from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from parser import parse_linkedin_zip
from embeddings import create_index_if_not_exists, upsert_profiles_to_pinecone, query_pinecone_with_filters
from llm import parse_query_with_llm
import tempfile
import os

app = FastAPI(title="LinkedIn Semantic Search API")

html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LinkedIn Semantic Search Testing Interface</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; }
        .section { margin-bottom: 30px; padding: 20px; border: 1px solid #ddd; border-radius: 8px; }
        .upload-form, .search-form { margin-bottom: 20px; }
        button { background-color: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
        button:hover { background-color: #0056b3; }
        .results { background-color: #f8f9fa; padding: 15px; border-radius: 4px; margin-top: 15px; white-space: pre-wrap; }
        .profile { border: 1px solid #eee; padding: 10px; margin: 10px 0; border-radius: 4px; }
        .error { color: red; }
        input[type="text"] { width: 100%; padding: 8px; margin: 5px 0; box-sizing: border-box; }
    </style>
</head>
<body>
    <h1>LinkedIn Semantic Search Testing Interface</h1>

    <div class="section">
        <h2>Upload LinkedIn ZIP</h2>
        <form id="uploadForm" enctype="multipart/form-data">
            <input type="file" id="zipFile" name="file" accept=".zip" required>
            <button type="submit">Upload and Index</button>
        </form>
        <div id="uploadStatus"></div>
    </div>

    <div class="section">
        <h2>Search Profiles</h2>
        <form id="searchForm">
            <input type="text" id="query" placeholder="Enter your search query (e.g., 'Find designers in NYC who worked at startups')" required>
            <button type="submit">Search</button>
        </form>
        <div id="searchStatus"></div>
    </div>

    <script>
        document.getElementById('uploadForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            const formData = new FormData();
            formData.append('file', document.getElementById('zipFile').files[0]);
            const statusDiv = document.getElementById('uploadStatus');
            statusDiv.innerHTML = 'Uploading... ';
            try {
                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                const result = await response.json();
                if (response.ok) {
                    statusDiv.innerHTML = `<div class="results">${JSON.stringify(result, null, 2)}</div>`;
                } else {
                    statusDiv.innerHTML = `<div class="error">Error: ${result.detail}</div>`;
                }
            } catch (error) {
                statusDiv.innerHTML = `<div class="error">Error: ${error.message}</div>`;
            }
        });

        document.getElementById('searchForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            const query = document.getElementById('query').value;
            const statusDiv = document.getElementById('searchStatus');
            statusDiv.innerHTML = 'Searching... ';
            try {
                const response = await fetch(`/search?query=${encodeURIComponent(query)}`);
                const result = await response.json();
                if (response.ok) {
                    let html = `<div class="results"><h3>Query: ${result.query}</h3><h4>Parsed: ${JSON.stringify(result.parsed)}</h4>`;
                    html += '<h4>Results:</h4>';
                    if (result.results && result.results.length > 0) {
                        result.results.forEach(profile => {
                            html += `
                                <div class="profile">
                                    <strong>${profile.name}</strong> (Score: ${profile.score.toFixed(3)})<br>
                                    ${profile.headline}<br>
                                    Location: ${profile.location}<br>
                                    Skills: ${profile.skills.join(', ')}
                                </div>
                            `;
                        });
                    } else {
                        html += '<p>No results found.</p>';
                    }
                    html += '</div>';
                    statusDiv.innerHTML = html;
                } else {
                    statusDiv.innerHTML = `<div class="error">Error: ${result.detail}</div>`;
                }
            } catch (error) {
                statusDiv.innerHTML = `<div class="error">Error: ${error.message}</div>`;
            }
        });
    </script>
</body>
</html>
"""

@app.get("/test", response_class=HTMLResponse)
async def test_interface():
    """Serve testing interface HTML page."""
    return html_content

@app.post("/upload")
async def upload_zip(file: UploadFile = File(...)):
    """Upload LinkedIn ZIP, parse, embed, and index profiles."""
    if not file.filename.endswith('.zip'):
        raise HTTPException(status_code=400, detail="File must be a ZIP")

    # Create index if not exists
    create_index_if_not_exists()

    # Save ZIP to temp
    with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as temp_file:
        temp_file.write(await file.read())
        zip_path = temp_file.name

    try:
        # Parse ZIP
        profiles = parse_linkedin_zip(zip_path)
        if not profiles:
            raise HTTPException(status_code=400, detail="No valid profiles found in ZIP")

        # Upsert to Pinecone
        upsert_profiles_to_pinecone(profiles)

        return {"message": f"Successfully indexed {len(profiles)} profiles"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(zip_path)

@app.get("/search")
async def search_profiles(query: str, top_k: int = 10):
    """Search for profiles using LLM-parsed hybrid query."""
    try:
        # Parse query with LLM
        parsed = parse_query_with_llm(query)
        filters = parsed.get("filters", {})
        free_text = parsed.get("free_text", query)

        # Query with filters
        results = query_pinecone_with_filters(free_text, filters, top_k=top_k)

        # Format results
        formatted_results = [
            {
                "id": match["id"],
                "score": match["score"],
                "name": match["metadata"]["name"],
                "headline": match["metadata"]["headline"],
                "location": match["metadata"]["location"],
                "skills": match["metadata"]["skills"].split(',') if match["metadata"]["skills"] else []
            }
            for match in results
        ]
        return {"query": query, "parsed": parsed, "results": formatted_results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
