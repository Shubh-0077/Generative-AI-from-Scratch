"""
Open-Source Embeddings: Local Sentence-Transformers (Hugging Face)
- Runs `all-MiniLM-L6-v2` (~90 MB) locally at zero API cost.
- Outputs fixed 384-dimensional dense vectors ideal for local RAG & semantic search.
"""

from langchain_huggingface import HuggingFaceEmbeddings

# Downloads model once to local cache and runs locally
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 1. Embed a single query (returns 1D list of length 384)
text = "Delhi is the capital of India"
query_vector = embedding.embed_query(text)
print(f"Single query vector dim: {len(query_vector)}")

# 2. Embed multiple documents (returns 2D list of shape [3, 384])
documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France",
]
doc_vectors = embedding.embed_documents(documents)
print(f"Batch documents shape: ({len(doc_vectors)}, {len(doc_vectors[0])})")