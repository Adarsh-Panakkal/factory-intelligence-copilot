
import pymupdf
from pathlib import Path

pdf_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot\data\manuals\Hyundai.pdf"
)

document = pymupdf.open(pdf_path)

page = document[370]

blocks = page.get_text("blocks")



# Store cause and remedy text blocks
cause_blocks = []
remedy_blocks = []


for block in blocks:
    x0, y0, x1, y1 = block[:4]
    text = block[4].strip()

    # Normalize text for header detection
    normalized_text = " ".join(text.split())

    # Skip the table header
    if normalized_text == "Cause Remedy":
        continue

    # Cause column
    if 410 <= x0 <= 480 and text:
        cause_blocks.append((y0, text))

    # Remedy column
    elif 480 < x0 <= 550 and text:
        remedy_blocks.append((y0, text))


# Sort both columns from top to bottom
cause_blocks.sort(key=lambda item: item[0])
remedy_blocks.sort(key=lambda item: item[0])

print("\nCAUSE AND REMEDY PAIRS")
print("=" * 50)

for cause, remedy in zip(cause_blocks, remedy_blocks):
    print(f"\nCause: {cause[1]}")
    print(f"Remedy: {remedy[1]}")

document.close()


