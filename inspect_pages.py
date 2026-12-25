
import pymupdf
from pathlib import Path

pdf_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot\data\manuals\Hyundai.pdf"
)

pdf = pymupdf.open(pdf_path)

pages_to_check = [341, 371]

for page_number in pages_to_check:

    page = pdf[page_number - 1]

    print("\n" + "=" * 60)
    print(f"PDF PAGE: {page_number}")
    print("=" * 60)

    text = page.get_text("text")

    print(text)

    print("\nNUMBER OF IMAGES:", len(page.get_images()))

pdf.close()
