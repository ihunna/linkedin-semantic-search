from configs import client_openai, os, json
from typing import Dict, Any


def parse_query_with_llm(query: str) -> Dict[str, Any]:
    """
    Use LLM to parse natural language query into structured filters and free_text.

    Example output:
    {
      "filters": {"title": ["designer"], "location": ["NYC"], "employment_status": ["unemployed"]},
      "free_text": "designer venture funded startup nyc"
    }
    """
    prompt = f"""
    Parse this LinkedIn search query into structured filters and a condensed free-text summary for embedding search.

    Query: {query}

    Output a JSON object with:
    - filters: object with keys like "title" (array of job titles), "location" (array of locations), "employment_status" (array like ["employed", "unemployed"]), "company_funding" (array like ["venture funded"])
    - free_text: a short string condensing the query for semantic similarity (e.g., "designer startup nyc")

    Possible filter keys: title, location, employment_status, company_funding.

    Output only valid JSON.
    """

    try:
        response = client_openai.chat.completions.create(
            model="gpt-4o-mini",  # Use gpt-5-mini if available, but stuck with 4o-mini for now
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0  # Deterministic
        )
        content = response.choices[0].message.content.strip()
        return json.loads(content)
    except Exception as e:
        # Fallback
        return {"filters": {}, "free_text": query}

if __name__ == "__main__":
    test_query = "Find designers near NYC who worked at venture-funded startups but are currently not working"
    result = parse_query_with_llm(test_query)
    print(json.dumps(result, indent=2))
