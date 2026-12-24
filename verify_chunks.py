
import json
from pathlib import Path

# Locate the saved chunks file
chunks_path = Path("chunks.json")

# Check whether the file exists
if not chunks_path.exists():
    print("Error: chunks.json not found.")

else:
    # Open and read the JSON file
    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    # Count chunks
    print("Total chunks:", len(chunks))

    # Check unique chunk IDs
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    unique_ids = set(chunk_ids)

    print("Unique chunk IDs:", len(unique_ids))

    # Check for duplicate IDs
    if len(chunk_ids) == len(unique_ids):
        print("All chunk IDs are unique.")
    else:
        print("Warning: Duplicate chunk IDs found.")

    # Display the first chunk
    if chunks:
        print("\nFIRST CHUNK")
        print("=" * 50)

        first_chunk = chunks[0]

        print("Manual:", first_chunk["manual"])
        print("Page:", first_chunk["page"])
        print("Chunk ID:", first_chunk["chunk_id"])
        print("Text:")
        print(first_chunk["text"])
