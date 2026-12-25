import pymupdf
from pathlib import Path

from chunk_manual import extract_cause_remedy_pairs

pdf_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot\data\manuals\Hyundai.pdf"
)

document = pymupdf.open(pdf_path)

# PDF page 371 is at index 370 because Python starts counting from 0
page = document[370]

pairs = extract_cause_remedy_pairs(page)

print("=" * 50)
print("CAUSE AND REMEDY PAIRS")
print("=" * 50)

for pair in pairs:
    print(f"\nCause: {pair['cause']}")
    print(f"Remedy: {pair['remedy']}")

document.close()