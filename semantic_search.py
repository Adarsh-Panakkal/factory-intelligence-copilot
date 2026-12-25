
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

# Number of normal search results
top_k = 5

# Get the top normal search results
top_indices = np.argsort(scores)[::-1][:top_k]

# Detect Cause-Remedy questions
query_lower = query.lower()

cause_remedy_keywords = [
    "cause",
    "causes",
    "remedy",
    "remedies",
    "possible cause",
    "possible causes",
    "troubleshooting"
]

is_cause_remedy_query = any(
    keyword in query_lower
    for keyword in cause_remedy_keywords
)

# Prepare final results
final_indices = list(top_indices)

# Add structured Cause-Remedy chunks for relevant questions
if is_cause_remedy_query:

    structured_indices = [
        index
        for index, record in enumerate(chunk_records)
        if "_cause_remedy_" in record["chunk_id"]
    ]

    # Add structured chunks that are not already in results
    for index in structured_indices:
        if index not in final_indices:
            final_indices.append(index)

# Display search results
print("\nTOP SEARCH RESULTS")
print("=" * 50)

for rank, index in enumerate(final_indices, start=1):
    record = chunk_records[index]

    print(f"\nResult {rank}")
    print("Manual:", record["manual"])
    print("Page:", record["page"])
    print("Chunk ID:", record["chunk_id"])
    print("Similarity score:", round(float(scores[index]), 4))

    if "_cause_remedy_" in record["chunk_id"]:
        print("Type: Structured Cause-Remedy Chunk")
    else:
        print("Type: Normal Text Chunk")

    print("Text:")
    print(record["text"])
    print("-" * 50)
