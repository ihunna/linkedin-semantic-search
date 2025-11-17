from configs import client_openai, pinecone_pc, INDEX_NAME, DIMENSION, os
from pinecone import ServerlessSpec
from typing import List, Dict, Any

class Utils:
    @staticmethod
    def create_index_if_not_exists():
        """Create Pinecone index if it doesn't exist, or recreate if dimension mismatch."""
        index_list = pinecone_pc.list_indexes()
        if INDEX_NAME not in index_list.names():
            # Index doesn't exist, create it
            pinecone_pc.create_index(
                name=INDEX_NAME,
                dimension=DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=os.getenv("PINECONE_ENV", "us-east-1"))
            )
        else:
            # Index exists, check dimension
            try:
                index_info = pinecone_pc.describe_index(INDEX_NAME)
                existing_dimension = index_info.dimension
                if existing_dimension != DIMENSION:
                    print(f"Index {INDEX_NAME} has dimension {existing_dimension}, but required is {DIMENSION}. Deleting and recreating.")
                    pinecone_pc.delete_index(INDEX_NAME)
                    # Wait a bit for deletion
                    import time
                    time.sleep(5)
                    pinecone_pc.create_index(
                        name=INDEX_NAME,
                        dimension=DIMENSION,
                        metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region=os.getenv("PINECONE_ENV", "us-east-1"))
                    )
            except Exception as e:
                print(f"Error checking index dimension: {e}")

    @staticmethod
    def generate_embedding(text: str) -> List[float]:
        """Generate embedding using OpenAI text-embedding-ada-002."""
        response = client_openai.embeddings.create(
            model="text-embedding-ada-002",
            input=text
        )
        return response.data[0].embedding

    @staticmethod
    def generate_embeddings_batch(texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Generate embeddings in batches."""
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            response = client_openai.embeddings.create(
                model="text-embedding-ada-002",
                input=batch_texts
            )
            embeddings.extend([data.embedding for data in response.data])
        return embeddings

    @staticmethod
    def upsert_profiles_to_pinecone(profiles: List[Dict[str, Any]], index_name: str = INDEX_NAME):
        """Upsert profiles to Pinecone with embeddings and metadata."""
        index = pinecone_pc.Index(index_name)

        # Collect texts and ids
        texts = [p['text_for_embedding'] for p in profiles]
        ids = [str(i) for i in range(len(profiles))]  # or use profile['id'] hashed

        # Generate embeddings in batches
        embeddings = Utils.generate_embeddings_batch(texts)

        # Prepare vectors for upsert
        vectors = []
        for i, (emb, profile) in enumerate(zip(embeddings, profiles)):
            vector = {
                "id": f"{profile['id']}_{i}",  # unique id
                "values": emb,
                "metadata": {
                    "name": profile['name'],
                    "headline": profile['headline'],
                    "location": profile['location'],
                    "skills": ','.join(profile['skills'])
                }
            }
            vectors.append(vector)

        # Upsert in batches
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i+batch_size]
            index.upsert(batch)
            print(f"Upserted batch {i//batch_size + 1} with {len(batch)} vectors")

    @staticmethod
    def query_pinecone_with_filters(query_text: str, filters: Dict[str, Any] = {}, top_k: int = 10, index_name: str = INDEX_NAME) -> List[Dict[str, Any]]:
        """Query Pinecone for similar profiles with optional metadata filters."""
        index = pinecone_pc.Index(index_name)
        query_embedding = Utils.generate_embedding(query_text)

        # Build Pinecone filter dict
        pinecone_filter = {}
        if "title" in filters:
            pinecone_filter["headline"] = {"$in": filters["title"]}  # Check if title in headline
        if "location" in filters:
            pinecone_filter["location"] = {"$in": filters["location"]}

        # Other filters like employment_status would require more metadata, e.g., if employed/unemployed is in text or separate field
        # For now, basic: title and location
        # company_funding would need inference from experience, but Pinecone filters are literal, so perhaps ignore or add to metadata during upsert

        filter_param = None if not pinecone_filter else pinecone_filter

        result = index.query(
            vector=query_embedding,
            top_k=top_k,
            filter=filter_param,
            include_metadata=True
        )
        return result['matches']

    @staticmethod
    def query_pinecone(query_text: str, top_k: int = 10, index_name: str = INDEX_NAME) -> List[Dict[str, Any]]:
        """Query Pinecone for similar profiles."""
        return Utils.query_pinecone_with_filters(query_text, {}, top_k, index_name)
