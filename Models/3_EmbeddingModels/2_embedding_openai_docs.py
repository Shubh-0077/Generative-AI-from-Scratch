"""
Closed-Source Embeddings: Batch Documents (OpenAI)
- `.embed_documents()` embeds multiple texts in a single batch call.
- Returns a 2D list of shape (num_documents, dimensions).
"""

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

embedding = OpenAIEmbeddings(
    model="text-embedding-3-large",
    dimensions=32,
)

documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France",
]

doc_vectors = embedding.embed_documents(documents)

print(f"Total documents embedded: {len(doc_vectors)}")
print(f"Dimensions per document: {len(doc_vectors[0])}")
print("2D Embedding matrix:", doc_vectors)