import json
from pathlib import Path

chunks_path = Path("chunks.json")

with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

structured_chunks = [
    chunk for chunk in chunks
    if "_cause_remedy_" in chunk["chunk_id"]
]

print("=" * 50)
print("STRUCTURED CHUNK INSPECTION")
print("=" * 50)

print(f"Total structured chunks: {len(structured_chunks)}")

for chunk in structured_chunks[:10]:
    print(f"\nManual: {chunk['manual']}")
    print(f"Page: {chunk['page']}")
    print(f"Chunk ID: {chunk['chunk_id']}")
    print(f"Text:\n{chunk['text']}")
    print("-" * 50)