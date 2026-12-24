
import pymupdf
import json
from pathlib import Path

# Folder containing all PDF manuals
data_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot\data\manuals"
)

# Location where we will save the chunks
output_path = Path("chunks.json")


def chunk_text(text, chunk_size=500, overlap=100):
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start = end - overlap

    return chunks


def process_manuals(data_path):
    if not data_path.exists():
        print(f"Folder not found: {data_path}")
        return

    pdf_files = list(data_path.glob("*.pdf"))

    if not pdf_files:
        print("No PDF manuals found.")
        return

    all_chunks = []

    for pdf_file in pdf_files:
        print(f"\nProcessing manual: {pdf_file.name}")

        document = pymupdf.open(pdf_file)

        try:
            for page_index, page in enumerate(document):
                page_num = page_index + 1

                text = page.get_text()

                if not text.strip():
                    continue

                chunks = chunk_text(text)

                for chunk_index, chunk in enumerate(chunks, start=1):
                    chunk_record = {
                        "manual": pdf_file.name,
                        "page": page_num,
                        "chunk_id": (
                            f"{pdf_file.stem}_page_{page_num}_chunk_{chunk_index}"
                        ),
                        "text": chunk
                    }

                    all_chunks.append(chunk_record)

        finally:
            document.close()

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 50)
    print("CHUNKING SUMMARY")
    print("=" * 50)

    print(f"Total PDF manuals: {len(pdf_files)}")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Saved to: {output_path.resolve()}")


if __name__ == "__main__":
    process_manuals(data_path)
