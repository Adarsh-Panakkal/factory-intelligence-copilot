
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

# Load the chunk data
with open(chunks_path, "r", encoding="utf-8") as file:
    chunk_records = json.load(file)

# Extract text from every chunk
texts = [record["text"] for record in chunk_records]

print("Total chunks:", len(texts))

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings for all chunks
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Save embeddings to a file
np.save(embeddings_path, embeddings)

# Display results
print("\nEmbedding generation completed!")

print("Total chunks:", len(texts))
print("Embedding shape:", embeddings.shape)

print("Saved to:", embeddings_path)
