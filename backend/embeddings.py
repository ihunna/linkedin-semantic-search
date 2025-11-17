from utils import Utils

create_index_if_not_exists = Utils.create_index_if_not_exists
generate_embedding = Utils.generate_embedding
generate_embeddings_batch = Utils.generate_embeddings_batch
upsert_profiles_to_pinecone = Utils.upsert_profiles_to_pinecone
query_pinecone_with_filters = Utils.query_pinecone_with_filters
query_pinecone = Utils.query_pinecone

if __name__ == "__main__":
    create_index_if_not_exists()
    # Test embedding
    emb = generate_embedding("Test query")
    print(f"Embedding dimension: {len(emb)}")

    # Test query (assuming data is upserted)
    results = query_pinecone("software engineer")
    print(f"Query results: {results}")
