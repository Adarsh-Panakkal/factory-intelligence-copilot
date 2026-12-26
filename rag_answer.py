
import json
import re
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_path = Path(
    r"C:\DATASCIENCE\factory-intelligence-copilot"
)

chunks_path = project_path / "chunks.json"
embeddings_path = project_path / "embeddings.npy"


# ============================================================
# 2. LOAD DATA
# ============================================================

with open(chunks_path, "r", encoding="utf-8") as file:
    chunk_records = json.load(file)

embeddings = np.load(embeddings_path)

if len(chunk_records) != len(embeddings):
    raise ValueError(
        f"Mismatch: {len(chunk_records)} chunks but "
        f"{len(embeddings)} embeddings."
    )

print(f"Loaded {len(chunk_records)} chunks.")
print(f"Embedding shape: {embeddings.shape}")


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# 4. SELECT MACHINE MANUAL
# ============================================================

manual_names = sorted({
    record["manual"]
    for record in chunk_records
})

print("\nAVAILABLE MACHINE MANUALS")

for number, manual in enumerate(manual_names, start=1):
    print(f"{number}. {manual}")

while True:
    try:
        selection = int(
            input("\nSelect manual number: ")
        )

        if 1 <= selection <= len(manual_names):
            selected_manual = manual_names[selection - 1]
            break

        print("Invalid selection. Try again.")

    except ValueError:
        print("Please enter a number.")

print(f"\nSelected manual: {selected_manual}")


# ============================================================
# 5. GET USER QUESTION
# ============================================================

query = input(
    "\nAsk a question about the machine: "
).strip()

if not query:
    raise ValueError("Question cannot be empty.")

query_lower = query.lower()

query_normalized = re.sub(
    r"\s+",
    " ",
    query_lower
).strip()


# ============================================================
# 6. DETECT QUESTION TYPE
# ============================================================

cause_remedy_keywords = [
    "cause",
    "causes",
    "possible cause",
    "possible causes",
    "remedy",
    "remedies",
    "possible remedy",
    "possible remedies",
    "why does",
    "why is",
    "why are"
]

precaution_keywords = [
    "precaution",
    "precautions",
    "safety",
    "before disconnecting",
    "before removing",
    "before replacing"
]

procedure_keywords = [
    "how should i check",
    "how do i check",
    "how to check",
    "how can i check",
    "how should i test",
    "how to test",
    "check the circuit",
    "test the circuit",
    "diagnostic procedure",
    "troubleshoot",
    "troubleshooting",
    "diagnose",
    "diagnostic steps",
    "testing procedure",
    "inspection procedure",
    "inspection steps",
    "how to inspect"
]

is_cause_remedy_query = any(
    keyword in query_normalized
    for keyword in cause_remedy_keywords
)

is_precaution_query = any(
    keyword in query_normalized
    for keyword in precaution_keywords
)

is_procedure_query = any(
    keyword in query_normalized
    for keyword in procedure_keywords
)

if is_procedure_query:
    question_type = "Diagnostic procedure"

elif is_cause_remedy_query:
    question_type = "Cause and remedy"

elif is_precaution_query:
    question_type = "Precautions"

else:
    question_type = "General"

print(f"\nQuestion type: {question_type}")


# ============================================================
# 7. DETECT MACHINE SYSTEM
# ============================================================

system_keywords = [
    "engine oil pressure warning lamp",
    "engine oil pressure warning light",
    "engine oil pressure",
    "hydraulic oil temperature",
    "hydraulic oil pressure",
    "fuel level",
    "fuel pressure",
    "air cleaner",
    "coolant temperature",
    "engine temperature",
    "battery charging",
    "transmission oil temperature",
    "brake pressure",
    "engine speed",
    "water temperature",
    "oil temperature",
    "oil pressure"
]

detected_system = None

for system in sorted(
    system_keywords,
    key=len,
    reverse=True
):
    system_normalized = re.sub(
        r"\s+",
        " ",
        system.lower()
    ).strip()

    if system_normalized in query_normalized:
        detected_system = system_normalized
        break

if detected_system:
    print(
        f"Detected machine system: {detected_system}"
    )
else:
    print(
        "Machine system could not be identified."
    )


# ============================================================
# 8. FILTER CHUNKS BY SELECTED MANUAL
# ============================================================

manual_indices = [
    index
    for index, record in enumerate(chunk_records)
    if record["manual"] == selected_manual
]

if not manual_indices:
    raise ValueError(
        "No chunks found for the selected manual."
    )

manual_embeddings = embeddings[manual_indices]


# ============================================================
# 9. CREATE QUESTION EMBEDDING
# ============================================================

query_embedding = embedding_model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)


# ============================================================
# 10. SEMANTIC SEARCH
# ============================================================

manual_scores = np.dot(
    manual_embeddings,
    query_embedding
)

top_k = min(10, len(manual_indices))

ranked_positions = np.argsort(
    manual_scores
)[::-1][:top_k]

top_indices = [
    manual_indices[position]
    for position in ranked_positions
]

scores = {
    manual_indices[position]: float(manual_scores[position])
    for position in range(len(manual_indices))
}


# ============================================================
# 11. PREPARE CONTEXT RECORDS
# ============================================================

context_records = []

added_chunk_ids = set()


def add_record(index):
    """Add a chunk only once."""

    record = chunk_records[index]

    chunk_id = record.get(
        "chunk_id",
        f"chunk_{index}"
    )

    if chunk_id not in added_chunk_ids:
        context_records.append(
            (index, record)
        )

        added_chunk_ids.add(chunk_id)


# Add semantic search results.

for index in top_indices:
    add_record(index)


# ============================================================
# 12. PRIORITIZE RELEVANT DIAGNOSTIC PROCEDURES
# ============================================================

if is_procedure_query:

    procedure_candidates = []

    for index in manual_indices:

        record = chunk_records[index]

        if record.get("chunk_type") != "diagnostic_procedure":
            continue

        procedure_text = re.sub(
            r"\s+",
            " ",
            record.get("text", "").lower()
        ).strip()

        if detected_system:

            system_to_match = detected_system

            if "warning lamp" in system_to_match:
                system_to_match = system_to_match.replace(
                    " warning lamp",
                    ""
                )

            if "warning light" in system_to_match:
                system_to_match = system_to_match.replace(
                    " warning light",
                    ""
                )

            if (
                detected_system not in procedure_text
                and system_to_match not in procedure_text
            ):
                continue

        procedure_candidates.append(index)

    procedure_candidates.sort(
        key=lambda index: scores[index],
        reverse=True
    )

    for index in procedure_candidates[:3]:
        add_record(index)

    if detected_system:
        print(
            f"\nSearching procedures for: {detected_system}"
        )

    if not procedure_candidates:
        print(
            "\nNo matching diagnostic procedure was found."
        )


# ============================================================
# 13. INCLUDE RELEVANT CAUSE-REMEDY RECORDS
# ============================================================

if is_cause_remedy_query or is_procedure_query:

    relevant_pages = {
        record["page"]
        for index, record in context_records
        if record.get("page") is not None
    }

    cause_remedy_candidates = []

    for index in manual_indices:

        record = chunk_records[index]

        chunk_id = record.get("chunk_id", "")

        is_cause_remedy_chunk = (
            "_cause_remedy_" in chunk_id
            or record.get("chunk_type") == "cause_remedy"
        )

        if not is_cause_remedy_chunk:
            continue

        if record.get("page") not in relevant_pages:
            continue

        cause_remedy_candidates.append(index)

    cause_remedy_candidates.sort(
        key=lambda index: scores[index],
        reverse=True
    )

    for index in cause_remedy_candidates[:10]:
        add_record(index)

    print(
        "\nRelevant cause-remedy records:",
        len(cause_remedy_candidates)
    )

    if is_cause_remedy_query and not is_procedure_query:

        context_records = [
            (index, record)
            for index, record in context_records
            if (
                "_cause_remedy_" in record.get("chunk_id", "")
                or record.get("chunk_type") == "cause_remedy"
            )
        ]


# ============================================================
# 14. DISPLAY RETRIEVED CONTEXT
# ============================================================

print("\n" + "=" * 55)
print("RETRIEVED CONTEXT")
print("=" * 55)

context = ""

for index, record in context_records:

    record_text = record.get("text", "")

    context += (
        f"\nManual: {record['manual']}"
        f"\nPage: {record['page']}"
        f"\nChunk type: {record.get('chunk_type', 'normal')}"
        f"\nText: {record_text}\n"
    )

    print(
        f"\nManual: {record['manual']}"
        f"\nPage: {record['page']}"
        f"\nChunk type: {record.get('chunk_type', 'normal')}"
        f"\nScore: {scores.get(index, 0):.4f}"
        f"\nText: {record_text}"
    )


# ============================================================
# 15. EXTRACT STRUCTURED CAUSE-REMEDY PAIRS
# ============================================================

structured_pairs = []

if is_cause_remedy_query or is_procedure_query:

    for index, record in context_records:

        chunk_id = record.get("chunk_id", "")

        is_cause_remedy_chunk = (
            "_cause_remedy_" in chunk_id
            or record.get("chunk_type") == "cause_remedy"
        )

        if not is_cause_remedy_chunk:
            continue

        record_text = record.get("text", "")

        match = re.search(
            r"Cause:\s*(.*?)\s*Remedy:\s*(.*)",
            record_text,
            re.IGNORECASE | re.DOTALL
        )

        if match:

            cause = " ".join(
                match.group(1).split()
            )

            remedy = " ".join(
                match.group(2).split()
            )

            if not cause or not remedy:
                continue

            pair = {
                "cause": cause,
                "remedy": remedy,
                "manual": record["manual"],
                "page": record["page"]
            }

            if pair not in structured_pairs:
                structured_pairs.append(pair)


# ============================================================
# 16. GENERATE ANSWER
# ============================================================

answer = ""

answer_sources = []


# ------------------------------------------------------------
# CASE A: DIAGNOSTIC PROCEDURE
# ------------------------------------------------------------

if is_procedure_query:

    procedure_records = [
        record
        for index, record in context_records
        if record.get("chunk_type") == "diagnostic_procedure"
    ]

    if procedure_records:

        answer = (
            "Diagnostic procedure information "
            "from the selected manual:\n"
        )

        for number, record in enumerate(
            procedure_records,
            start=1
        ):

            answer += (
                f"\nPROCEDURE {number} "
                f"(Page {record['page']}):\n"
            )

            answer += record.get(
                "text",
                ""
            ).strip()

            answer += "\n"

            answer_sources.append(
                (record["manual"], record["page"])
            )

        answer += (
            "\nIMPORTANT: PDF text extraction may flatten "
            "the original flowchart. Verify YES/NO branch "
            "relationships against the original manual page "
            "before following the diagnostic sequence."
        )

    else:

        answer = (
            "A matching diagnostic procedure chunk "
            "was not found in the selected manual. "
            "The retrieved information is insufficient "
            "to confirm the complete diagnostic procedure."
        )

    if structured_pairs:

        answer += "\n\nRELATED CAUSES AND REMEDIES:\n"

        for number, pair in enumerate(
            structured_pairs,
            start=1
        ):

            answer += (
                f"\n{number}. Cause: {pair['cause']}"
                f"\n   Remedy: {pair['remedy']}\n"
            )

            answer_sources.append(
                (pair["manual"], pair["page"])
            )


# ------------------------------------------------------------
# CASE B: CAUSE AND REMEDY
# ------------------------------------------------------------

elif is_cause_remedy_query:

    if structured_pairs:

        answer = (
            "Possible causes and remedies according "
            "to the selected machine manual:\n"
        )

        for number, pair in enumerate(
            structured_pairs,
            start=1
        ):

            answer += (
                f"\n{number}. Cause: {pair['cause']}"
                f"\n   Remedy: {pair['remedy']}\n"
            )

            answer_sources.append(
                (pair["manual"], pair["page"])
            )

    else:

        answer = (
            "No structured cause-remedy pairs were found "
            "in the retrieved context. "
            "Please refer to the retrieved manual pages."
        )


# ------------------------------------------------------------
# CASE C: PRECAUTIONS
# ------------------------------------------------------------

elif is_precaution_query:

    instructions = []

    for index, record in context_records:

        for line in record.get(
            "text",
            ""
        ).splitlines():

            line = line.strip()

            if line.startswith("·"):

                instruction = line.lstrip("·").strip()

                if (
                    instruction
                    and instruction not in instructions
                ):

                    instructions.append(instruction)

                    answer_sources.append(
                        (record["manual"], record["page"])
                    )

    if instructions:

        answer = (
            "Precautions mentioned in the manual:\n"
        )

        for number, instruction in enumerate(
            instructions,
            start=1
        ):

            answer += (
                f"\n{number}. {instruction}"
            )

        answer += (
            "\n\nThese are precautions, not a complete "
            "diagnostic procedure."
        )

    else:

        answer = (
            "No relevant precaution instructions "
            "were found in the retrieved context."
        )


# ------------------------------------------------------------
# CASE D: GENERAL QUESTIONS — EXACT SECTION
# ------------------------------------------------------------

else:

    relevant_sections = []

    if detected_system:

        system_heading = detected_system.upper()

        for index, record in context_records:

            text_content = record.get("text", "")

            normalized_text = re.sub(
                r"\s+",
                " ",
                text_content
            ).strip()

            normalized_upper = normalized_text.upper()

            # Match a numbered heading, for example:
            # 8) ENGINE OIL PRESSURE WARNING LAMP

            heading_pattern = (
                r"\b\d+\)\s*"
                + re.escape(system_heading)
                + r"\b"
            )

            heading_match = re.search(
                heading_pattern,
                normalized_upper
            )

            if not heading_match:
                continue

            section_start = heading_match.start()

            # Stop at ANY following numbered uppercase heading.
            # This also catches partial headings such as:
            # 9) AIR CLEANER WARNING LAM

            next_heading_pattern = (
                r"\s+\d+\)\s*[A-Z][A-Z0-9 /().-]{2,}"
            )

            next_heading_match = re.search(
                next_heading_pattern,
                normalized_upper[heading_match.end():]
            )

            if next_heading_match:

                section_end = (
                    heading_match.end()
                    + next_heading_match.start()
                )

            else:

                section_end = len(normalized_text)

            section_text = normalized_text[
                section_start:section_end
            ].strip()

            # Additional safeguard: remove a next heading
            # if it remains attached to the end of a statement.

            section_text = re.sub(
                r"\s+\d+\)\s*[A-Z][A-Z0-9 /().-]{2,}.*$",
                "",
                section_text
            ).strip()

            if section_text:

                relevant_sections.append({
                    "text": section_text,
                    "manual": record["manual"],
                    "page": record["page"],
                    "score": scores.get(index, 0.0)
                })

    # Rank matching sections by semantic score.

    relevant_sections.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    if relevant_sections:

        answer = (
            "According to the selected machine manual:\n\n"
        )

        selected_section = relevant_sections[0]

        section_text = selected_section["text"]

        # Remove the numbered heading from the answer.

        section_text = re.sub(
            r"^\d+\)\s*",
            "",
            section_text
        ).strip()

        # Extract numbered statements: (1), (2), etc.

        statement_matches = list(
            re.finditer(
                r"\(\d+\)",
                section_text
            )
        )

        if statement_matches:

            for number, match in enumerate(
                statement_matches
            ):

                statement_start = match.end()

                if number + 1 < len(statement_matches):

                    statement_end = (
                        statement_matches[number + 1].start()
                    )

                else:

                    statement_end = len(section_text)

                statement = section_text[
                    statement_start:statement_end
                ].strip()

                # Final safeguard against heading leakage.

                statement = re.sub(
                    r"\s+\d+\)\s*[A-Z][A-Z0-9 /().-]{2,}.*$",
                    "",
                    statement
                ).strip()

                if statement:

                    answer += (
                        f"{number + 1}. {statement}\n"
                    )

        else:

            answer += section_text

        answer += (
            "\nNote: This information is extracted "
            "from the selected manual. Refer to the "
            "original PDF page for technical details."
        )

        answer_sources.append(
            (
                selected_section["manual"],
                selected_section["page"]
            )
        )

    else:

        answer = (
            "An exact section for the detected machine "
            "system was not found in the retrieved context. "
            "Please refer to the retrieved manual pages "
            "or ask a more specific question."
        )


# ============================================================
# 17. DISPLAY FINAL ANSWER
# ============================================================

print("\n" + "=" * 55)
print("FINAL ANSWER")
print("=" * 55)

print(answer)


# ============================================================
# 18. DISPLAY SOURCES
# ============================================================

print("\n" + "=" * 55)
print("SOURCES")
print("=" * 55)

unique_sources = []

for manual, page in answer_sources:

    source = (manual, page)

    if source not in unique_sources:

        unique_sources.append(source)

        print(
            f"- {manual} | Page {page}"
        )


# ============================================================
# 19. COMPLETION
# ============================================================

print("\nQuestion processing completed.")
