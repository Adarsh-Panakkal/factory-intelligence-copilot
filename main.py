

import pymupdf
from pathlib import Path

# Define the PDF file path
data_path = Path(r"C:\DATASCIENCE\factory-intelligence-copilot\data\manuals\Doosan.pdf")


def extract_text_from_pdf(data_path):
    """Search for a specific word in a PDF manual."""

    if not data_path.exists():
        print(f"Error: PDF file not found at {data_path}")
        return

    document = pymupdf.open(data_path)

    print("PDF loaded successfully!")
    print(f"Total pages: {len(document)}")

    search_word = input("Enter a word to search in the manual: ")

    for page_num, page in enumerate(document, start=1):
        text = page.get_text()

        if search_word.lower() in text.lower():
            position = text.lower().find(search_word.lower())

            start = max(0, position - 150)
            end = position + len(search_word) + 150

            snippet = text[start:end]

            print(f"\nFound '{search_word}' on page {page_num}")
            print("Relevant text:")
            print(snippet)

    document.close()


if __name__ == "__main__":
    extract_text_from_pdf(data_path)


