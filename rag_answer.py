
import json
import re
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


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
# 3. LOAD MODELS
# ============================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

model_name = "google/flan-t5-small"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name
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


# ============================================================
# 6. DETECT QUESTION TYPE
# ============================================================

cause_remedy_keywords = [
    "cause", "causes",
    "possible cause", "possible causes",
    "remedy", "remedies",
    "possible remedy", "possible remedies"
]

precaution_keywords = [
    "precaution", "precautions",
    "safety", "before disconnecting"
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
    "testing procedure"
]

is_cause_remedy_query = any(
    keyword in query_lower
    for keyword in cause_remedy_keywords
)

is_precaution_query = any(
    keyword in query_lower
    for keyword in precaution_keywords
)

is_procedure_query = any(
    keyword in query_lower
    for keyword in procedure_keywords
)

# A question may ask for both causes and a diagnostic procedure.
# In that case, prioritize the procedure retrieval.
if is_procedure_query:
    print("\nQuestion type: Diagnostic procedure")
elif is_cause_remedy_query:
    print("\nQuestion type: Cause and remedy")
elif is_precaution_query:
    print("\nQuestion type: Precautions")
else:
    print("\nQuestion type: General")


# ============================================================
# 7. FILTER CHUNKS BY SELECTED MANUAL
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
# 8. CREATE QUESTION EMBEDDING
# ============================================================

query_embedding = embedding_model.encode(
    query,
    convert_to_numpy=True,
    normalize_embeddings=True
)


# ============================================================
# 9. SEMANTIC SEARCH
# ============================================================

manual_scores = np.dot(
    manual_embeddings,
    query_embedding
)

top_k = min(5, len(manual_indices))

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
# 10. PREPARE CONTEXT RECORDS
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
        context_records.append((index, record))
        added_chunk_ids.add(chunk_id)


# Add the normal semantic search results first.
for index in top_indices:
    add_record(index)



# ============================================================
# 11. PRIORITIZE RELEVANT DIAGNOSTIC PROCEDURES
# ============================================================

if is_procedure_query:

    # Identify the machine system being discussed.
    system_keywords = [
        "engine oil pressure",
        "hydraulic oil temperature",
        "fuel level",
        "air cleaner",
        "coolant temperature",
        "engine temperature"
    ]

    detected_system = None

    for system in system_keywords:
        if system in query_lower:
            detected_system = system
            break

    procedure_candidates = []

    for index in manual_indices:

        record = chunk_records[index]

        if record.get("chunk_type") != "diagnostic_procedure":
            continue

        procedure_text = record.get("text", "").lower()

        # Require the exact system phrase in the procedure.
        if detected_system and detected_system in procedure_text:

            procedure_candidates.append(index)

    # Rank matching procedures by semantic similarity.
    procedure_candidates.sort(
        key=lambda index: scores[index],
        reverse=True
    )

    for index in procedure_candidates[:3]:
        add_record(index)

    if detected_system:
        print(f"\nDetected machine system: {detected_system}")
    else:
        print("\nMachine system could not be identified.")
2


# ============================================================
# 12. INCLUDE STRUCTURED CAUSE-REMEDY RECORDS
# ============================================================

if is_cause_remedy_query or is_procedure_query:

    relevant_pages = {
        record["page"]
        for index, record in context_records
        if record.get("page") is not None
    }

    for index, record in enumerate(chunk_records):

        is_selected_manual = (
            record["manual"] == selected_manual
        )

        is_cause_remedy_chunk = (
            "_cause_remedy_" in record.get("chunk_id", "")
            or record.get("chunk_type") == "cause_remedy"
        )

        same_relevant_page = (
            record.get("page") in relevant_pages
        )

        if (
            is_selected_manual
            and is_cause_remedy_chunk
            and same_relevant_page
        ):
            add_record(index)


# ============================================================
# 13. DISPLAY RETRIEVED CONTEXT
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
# 14. EXTRACT STRUCTURED CAUSE-REMEDY PAIRS
# ============================================================

structured_pairs = []

if is_cause_remedy_query or is_procedure_query:

    for index, record in context_records:

        chunk_id = record.get("chunk_id", "")

        if (
            "_cause_remedy_" not in chunk_id
            and record.get("chunk_type") != "cause_remedy"
        ):
            continue

        match = re.search(
            r"Cause:\s*(.*?)\s*Remedy:\s*(.*)",
            record.get("text", ""),
            re.IGNORECASE | re.DOTALL
        )

        if match:

            structured_pairs.append({
                "cause": " ".join(match.group(1).split()),
                "remedy": " ".join(match.group(2).split()),
                "manual": record["manual"],
                "page": record["page"]
            })


# ============================================================
# 15. GENERATE ANSWER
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
            "The selected manual contains the following "
            "diagnostic procedure information:\n"
        )

        for number, record in enumerate(
            procedure_records,
            start=1
        ):

            answer += (
                f"\nPROCEDURE {number} "
                f"(Page {record['page']}):\n"
            )

            answer += record.get("text", "").strip()

            answer += "\n"

            answer_sources.append(
                (record["manual"], record["page"])
            )

        answer += (
            "\nIMPORTANT: The extracted PDF text may flatten "
            "the original flowchart. Therefore, YES/NO branch "
            "relationships must be checked against the original "
            "manual page before following the diagnostic sequence."
        )

    else:

        answer = (
            "A matching diagnostic procedure chunk was not found "
            "in the selected manual. The retrieved text may contain "
            "related information, but it is not sufficient to "
            "confirm the complete diagnostic procedure."
        )

        for index, record in context_records:
            answer_sources.append(
                (record["manual"], record["page"])
            )

    # Add cause-remedy information if it was retrieved.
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
            "in the retrieved context."
        )


# ------------------------------------------------------------
# CASE C: PRECAUTIONS
# ------------------------------------------------------------

elif is_precaution_query:

    instructions = []

    for index, record in context_records:

        for line in record.get("text", "").splitlines():

            line = line.strip()

            if line.startswith("·"):

                instruction = line.lstrip("·").strip()

                if instruction and instruction not in instructions:

                    instructions.append(instruction)

                    answer_sources.append(
                        (record["manual"], record["page"])
                    )

    if instructions:

        answer = "Precautions mentioned in the manual:\n"

        for number, instruction in enumerate(
            instructions,
            start=1
        ):

            answer += f"\n{number}. {instruction}"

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
# CASE D: GENERAL QUESTIONS
# ------------------------------------------------------------

else:

    if not context_records:

        answer = (
            "No relevant information was found "
            "in the selected manual."
        )

    else:

        prompt = f"""
You are a machine service manual assistant.

Answer the question using only the selected manual context.

Rules:
- Do not invent information.
- Do not use knowledge from other manuals.
- Do not confuse different sensors or warning lamps.
- Explain only information supported by the context.
- If the context is insufficient, say so clearly.

Selected manual:
{selected_manual}

Manual context:
{context}

Question:
{query}

Answer:
"""

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            num_beams=4,
            early_stopping=True
        )

        answer = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        ).strip()

        if not answer:
            answer = (
                "The language model did not generate an answer. "
                "Please refer to the retrieved manual context below."
            )

        for index, record in context_records:

            answer_sources.append(
                (record["manual"], record["page"])
            )


# ============================================================
# 16. DISPLAY FINAL ANSWER
# ============================================================

print("\n" + "=" * 55)
print("FINAL ANSWER")
print("=" * 55)

print(answer)


# ============================================================
# 17. DISPLAY SOURCES
# ============================================================

print("\nSOURCES")

unique_sources = []

for manual, page in answer_sources:

    source = (manual, page)

    if source not in unique_sources:

        unique_sources.append(source)

        print(f"- {manual} | Page {page}")


# ============================================================
# 18. COMPLETION
# ============================================================

print("\nQuestion processing completed.")
