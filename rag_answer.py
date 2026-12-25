
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Define project paths
project_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot"
)

chunks_path = project_path / "chunks.json"
embeddings_path = project_path / "embeddings.npy"

# Load the manual chunks
with open(chunks_path, "r", encoding="utf-8") as file:
    chunk_records = json.load(file)

# Load the saved embeddings
embeddings = np.load(embeddings_path)

# Load the embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Load the answer-generation model
model_name = "google/flan-t5-small"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name
)

# Get the user's question
query = input("Ask a question about the machine: ")

# Convert the question into an embedding
query_embedding = embedding_model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Calculate similarity scores
scores = np.dot(embeddings, query_embedding)

# Retrieve the top 3 relevant chunks
top_k = 3

top_indices = np.argsort(scores)[::-1][:top_k]

# Build the context from retrieved chunks
context = ""

for index in top_indices:
    record = chunk_records[index]

    context += (
        f"\nManual: {record['manual']}"
        f"\nPage: {record['page']}"
        f"\nText: {record['text']}\n"
    )
# Display the retrieved context for debugging
print("\nRETRIEVED CONTEXT:")
print(context)
# Create the prompt for the AI


prompt = f"""
You are a technical assistant for machine service manuals.

Answer the user's question using ONLY the context below.

Instructions:
1. Identify the causes related to the warning lamp.
2. Identify the remedies only if they are clearly provided.
3. Do not confuse the engine oil pressure warning lamp with the air cleaner warning lamp.
4. Do not invent missing information.
5. If the cause or remedy table is incomplete, clearly say that the extracted manual text is incomplete.
6. Give a clear answer using bullet points.

Manual Context:
{context}

Question:
{query}

Answer:
"""



# Convert the prompt into tokens
inputs = tokenizer(
    prompt,
    return_tensors="pt",
    truncation=True,
    max_length=512
)

# Generate the answer
outputs = model.generate(
    **inputs,
    max_new_tokens=120
)

# Convert tokens into readable text
answer = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

# Display the AI answer
print("\nAI ANSWER:")
print(answer)

# Display the sources
print("\nSOURCES:")

for rank, index in enumerate(top_indices, start=1):
    record = chunk_records[index]

    print(
        f"{rank}. {record['manual']} "
        f"- Page {record['page']} "
        f"(Score: {scores[index]:.4f})"
    )
