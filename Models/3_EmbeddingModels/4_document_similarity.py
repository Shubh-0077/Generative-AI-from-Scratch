"""
Mini-RAG Semantic Search Application: Document Similarity
- Embeds a knowledge base of documents and a user query into the same vector space.
- Uses Cosine Similarity to retrieve the most semantically relevant document.
- Production note: In real RAG pipelines, `doc_embeddings` are computed once and
  stored in a Vector Database (e.g., FAISS, Chroma, Pinecone) rather than re-computed
  on every run.
"""

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# Initialize 300-dimensional OpenAI embedding model
embedding = OpenAIEmbeddings(
    model="text-embedding-3-large",
    dimensions=300,
)

# Knowledge base documents
documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers.",
]

query = "Tell me about Bumrah"

# 1. Generate embeddings:
# - doc_embeddings -> 2D list of shape (5, 300)
# - query_embedding -> 1D list of length 300
doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

# 2. Compute cosine similarity
# cosine_similarity() expects two 2D arrays, so wrap `query_embedding` in a list
scores = cosine_similarity([query_embedding], doc_embeddings)[0]

# 3. Pair each score with its original document index, sort ascending, and pick top match
indexed_scores = list(enumerate(scores))
best_index, best_score = sorted(indexed_scores, key=lambda x: x[1])[-1]

# 4. Display retrieved result
print(f"Query: {query}")
print(f"Matched Document: {documents[best_index]}")
print(f"Similarity Score: {best_score:.4f}")