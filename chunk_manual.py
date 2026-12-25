
import pymupdf
import json
import re

from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

data_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot\data\manuals"
)

output_path = data_path.parent.parent / "chunks.json"


# ============================================================
# 2. EXTRACT CAUSE-REMEDY PAIRS
# ============================================================

def extract_cause_remedy_pairs(page):

    blocks = page.get_text("blocks")

    cause_blocks = []
    remedy_blocks = []

    for block in blocks:

        x0, y0, x1, y1 = block[:4]
        text = block[4].strip()

        normalized_text = " ".join(text.split())

        if normalized_text == "Cause Remedy":
            continue

        # Cause column
        if 410 <= x0 <= 480 and text:
            cause_blocks.append((y0, text))

        # Remedy column
        elif 480 < x0 <= 550 and text:
            remedy_blocks.append((y0, text))

    cause_blocks.sort(key=lambda item: item[0])
    remedy_blocks.sort(key=lambda item: item[0])

    pairs = []

    for cause, remedy in zip(cause_blocks, remedy_blocks):

        pairs.append({
            "cause": cause[1],
            "remedy": remedy[1]
        })

    return pairs


# ============================================================
# 3. NORMAL TEXT CHUNKING
# ============================================================

def chunk_text(text, chunk_size=500, overlap=100):

    if overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start = end - overlap

    return chunks


# ============================================================
# 4. DETECT DIAGNOSTIC PROCEDURE PAGES
# ============================================================

def is_diagnostic_procedure(text):

    text_lower = text.lower()

    # Check for troubleshooting section headings
    has_warning_heading = bool(
        re.search(
            r"when .* warning lamp lights up",
            text_lower
        )
    )

    # Check for diagnostic flowchart indicators
    diagnostic_indicators = [
        "starting switch",
        "check resistance",
        "disconnect",
        "does display",
        "does the",
        "controller",
        "engine : start",
        "max",
        "min",
        "yes",
        "no"
    ]

    indicator_count = sum(
        indicator in text_lower
        for indicator in diagnostic_indicators
    )

    return (
        has_warning_heading
        and indicator_count >= 3
    )


# ============================================================
# 5. EXTRACT DIAGNOSTIC PROCEDURE
# ============================================================

def extract_diagnostic_procedure(page):

    # Preserve the complete page text.
    # Do not split the flowchart into small pieces here.

    text = page.get_text(
        "text",
        sort=True
    )

    if not text.strip():
        return None

    if is_diagnostic_procedure(text):

        return text.strip()

    return None


# ============================================================
# 6. PROCESS ALL PDF MANUALS
# ============================================================

def process_manuals(data_path):

    if not data_path.exists():

        print(f"Folder not found: {data_path}")
        return

    pdf_files = sorted(
        data_path.glob("*.pdf")
    )

    if not pdf_files:

        print("No PDF manuals found.")
        return

    all_chunks = []

    procedure_count = 0
    cause_remedy_count = 0

    for pdf_file in pdf_files:

        print(
            f"\nProcessing manual: {pdf_file.name}"
        )

        document = pymupdf.open(pdf_file)

        try:

            for page_index, page in enumerate(document):

                page_num = page_index + 1

                text = page.get_text(
                    "text",
                    sort=True
                )

                if not text.strip():
                    continue

                # ------------------------------------------------
                # A. EXTRACT DIAGNOSTIC PROCEDURE
                # ------------------------------------------------

                procedure = extract_diagnostic_procedure(
                    page
                )

                if procedure:

                    procedure_record = {

                        "manual": pdf_file.name,

                        "page": page_num,

                        "chunk_id": (
                            f"{pdf_file.stem}_page_{page_num}"
                            f"_procedure_1"
                        ),

                        "chunk_type": "diagnostic_procedure",

                        "text": (
                            f"DIAGNOSTIC PROCEDURE\n"
                            f"Manual: {pdf_file.name}\n"
                            f"Page: {page_num}\n\n"
                            f"{procedure}"
                        )
                    }

                    all_chunks.append(
                        procedure_record
                    )

                    procedure_count += 1

                # ------------------------------------------------
                # B. EXTRACT CAUSE-REMEDY PAIRS
                # ------------------------------------------------

                # Keep the existing tested extractor restriction.
                if (
                    pdf_file.name == "Hyundai.pdf"
                    and page_num == 371
                ):

                    pairs = extract_cause_remedy_pairs(
                        page
                    )

                else:

                    pairs = []

                for pair_index, pair in enumerate(
                    pairs,
                    start=1
                ):

                    pair_text = (
                        f"Cause: {pair['cause']}\n"
                        f"Remedy: {pair['remedy']}"
                    )

                    pair_record = {

                        "manual": pdf_file.name,

                        "page": page_num,

                        "chunk_id": (
                            f"{pdf_file.stem}_page_{page_num}"
                            f"_cause_remedy_{pair_index}"
                        ),

                        "chunk_type": "cause_remedy",

                        "text": pair_text
                    }

                    all_chunks.append(
                        pair_record
                    )

                    cause_remedy_count += 1

                # ------------------------------------------------
                # C. NORMAL TEXT CHUNKING
                # ------------------------------------------------

                chunks = chunk_text(text)

                for chunk_index, chunk in enumerate(
                    chunks,
                    start=1
                ):

                    chunk_record = {

                        "manual": pdf_file.name,

                        "page": page_num,

                        "chunk_id": (
                            f"{pdf_file.stem}_page_{page_num}"
                            f"_chunk_{chunk_index}"
                        ),

                        "chunk_type": "normal",

                        "text": chunk
                    }

                    all_chunks.append(
                        chunk_record
                    )

        finally:

            document.close()

    # ========================================================
    # 7. SAVE ALL CHUNKS
    # ========================================================

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    # ========================================================
    # 8. DISPLAY SUMMARY
    # ========================================================

    print("\n" + "=" * 55)
    print("CHUNKING SUMMARY")
    print("=" * 55)

    print(
        f"Total PDF manuals: {len(pdf_files)}"
    )

    print(
        f"Total chunks: {len(all_chunks)}"
    )

    print(
        f"Diagnostic procedure chunks: {procedure_count}"
    )

    print(
        f"Cause-remedy chunks: {cause_remedy_count}"
    )

    print(
        f"Saved to: {output_path}"
    )


# ============================================================
# 9. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    process_manuals(data_path)
