"""
Closed-Source Embeddings: Single Query (OpenAI)
- Converts a single text string into a dense numerical vector capturing semantic meaning.
- `.embed_query()` returns a 1D Python list of floats.
"""

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# text-embedding-3-large supports up to 3072 dimensions (1536 for -3-small).
# Lowering `dimensions` reduces storage and compute cost while retaining core semantics.
embedding = OpenAIEmbeddings(
    model="text-embedding-3-large",
    dimensions=32,
)

vector = embedding.embed_query("Delhi is the capital of India")

print(f"Vector length: {len(vector)}")
print("Embedding vector:", vector)