import pymupdf
from pathlib import Path

pdf_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot\data\manuals\Hyundai.pdf"
)

document = pymupdf.open(pdf_path)

# Page 371 in the PDF (index starts at 0)
page = document[370]

text = page.get_text("text", sort=True)

print(text)

document.close()