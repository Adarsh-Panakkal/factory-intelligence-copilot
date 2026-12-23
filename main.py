
import pymupdf
from pathlib import Path
# Define the PDF file path
data_path = Path(r"C:\DATASCIENCE\factory-intelligence-copilot\data\manuals\Doosan.pdf")

def extract_text_from_pdf(data_path):
    """Extract text from every page of a PDF manual."""

    if not data_path.exists():
        print(f"Error: PDF file not found at {data_path}")
        return

    document = pymupdf.open(data_path)
    print(f"PDF loaded successfully!")
    print(f"Total pages: {len(document)}")

    for page_number, page in enumerate(document, start=1):
        text = page.get_text()

        print(f"\n--- Page {page_number} ---")
        print(text)

    document.close()


if __name__ == "__main__":
    extract_text_from_pdf(data_path)
