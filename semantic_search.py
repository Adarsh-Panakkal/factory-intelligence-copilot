
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Define project paths
project_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot"
)

chunks_path = project_path / "chunks.json"
embeddings_path = project_path / "embeddings.npy"

# Load chunk records
with open(chunks_path, "r", encoding="utf-8") as file:
    chunk_records = json.load(file)

# Load saved embeddings
embeddings = np.load(embeddings_path)

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Get a question from the user
query = input("Ask a question about the machine: ")

# Convert the question into an embedding
query_embedding = model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Calculate similarity scores
scores = np.dot(embeddings, query_embedding)

# Get the top 5 most relevant chunks
top_k = 5

top_indices = np.argsort(scores)[::-1][:top_k]

# Display search results
print("\nTOP SEARCH RESULTS")
print("=" * 50)

for rank, index in enumerate(top_indices, start=1):
    record = chunk_records[index]

    print(f"\nResult {rank}")
    print("Manual:", record["manual"])
    print("Page:", record["page"])
    print("Chunk ID:", record["chunk_id"])
    print("Similarity score:", round(float(scores[index]), 4))
    print("Text:")
    print(record["text"])
    print("-" * 50)
