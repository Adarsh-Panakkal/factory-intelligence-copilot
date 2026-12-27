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

embedding_model_name = "all-MiniLM-L6-v2"


# ============================================================
# 2. LOAD DATA
# ============================================================

if not chunks_path.exists():
    raise FileNotFoundError(f"Missing file: {chunks_path}")

if not embeddings_path.exists():
    raise FileNotFoundError(f"Missing file: {embeddings_path}")

with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

embeddings = np.load(embeddings_path)

if isinstance(chunks, dict):
    chunks = chunks.get("chunks", [])

if len(chunks) != embeddings.shape[0]:
    raise ValueError(
        f"Mismatch: {len(chunks)} chunks but "
        f"{embeddings.shape[0]} embeddings."
    )

print(f"Loaded {len(chunks)} chunks.")
print(f"Embedding shape: {embeddings.shape}")


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

model = SentenceTransformer(embedding_model_name)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def get_field(record, possible_names, default=""):
    """
    Retrieves a field using multiple possible field names.
    """

    for name in possible_names:
        if name in record and record[name] is not None:
            return record[name]

    return default


def get_chunk_text(chunk):
    return str(
        get_field(
            chunk,
            ["text", "content", "chunk_text", "page_content"],
            ""
        )
    )


def get_chunk_page(chunk):
    return get_field(
        chunk,
        ["page", "page_number", "page_num", "pdf_page"],
        "Unknown"
    )


def get_chunk_type(chunk):
    return str(
        get_field(
            chunk,
            ["chunk_type", "type"],
            "normal"
        )
    ).lower()


def get_chunk_id(chunk):
    return str(
        get_field(
            chunk,
            ["chunk_id", "id"],
            ""
        )
    )


def get_manual_name(chunk):
    return str(
        get_field(
            chunk,
            [
                "manual_name",
                "manual",
                "machine",
                "machine_name",
                "source",
                "filename",
                "file_name"
            ],
            ""
        )
    ).lower()


def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_embeddings(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    return vectors / norms


# ============================================================
# 5. NORMALIZE STORED EMBEDDINGS
# ============================================================

embeddings = normalize_embeddings(
    embeddings.astype(np.float32)
)


# ============================================================
# 6. SELECT MACHINE MANUAL
# ============================================================

manual_options = [
    "Doosan",
    "Hyundai",
    "Volvo",
    "cargadora"
]

print("\nAVAILABLE MACHINE MANUALS")

for index, manual in enumerate(manual_options, start=1):
    print(f"{index}. {manual}")

while True:
    try:
        manual_choice = int(
            input("\nSelect machine manual (1-4): ")
        )

        if 1 <= manual_choice <= len(manual_options):
            selected_manual = manual_options[manual_choice - 1]
            break

        print("Invalid choice. Select 1-4.")

    except ValueError:
        print("Enter a valid number.")


# ============================================================
# 7. FILTER CHUNKS FOR SELECTED MANUAL
# ============================================================

selected_chunks = []

for index, chunk in enumerate(chunks):

    manual_name = get_manual_name(chunk)

    if selected_manual.lower() in manual_name:
        selected_chunks.append(
            {
                "index": index,
                "chunk": chunk
            }
        )


if not selected_chunks:

    print(
        "\nCould not identify chunks using the manual name field."
    )

    print(
        "Please check the manual identification field "
        "inside chunks.json."
    )

    raise SystemExit


print(
    f"\nSelected manual: {selected_manual}"
)

print(
    f"Chunks in selected manual: {len(selected_chunks)}"
)


# ============================================================
# 8. QUESTION INPUT
# ============================================================

query = input(
    "\nAsk a question about the machine: "
).strip()

if not query:
    print("Question cannot be empty.")
    raise SystemExit


# ============================================================
# 9. QUESTION TYPE DETECTION
# ============================================================

query_lower = normalize_text(query)

cause_remedy_keywords = [
    "cause",
    "causes",
    "reason",
    "reasons",
    "why",
    "remedy",
    "remedies",
    "solution",
    "solutions",
    "fix",
    "fault",
    "failure",
    "problem",
    "problems",
    "troubleshoot"
]

procedure_keywords = [
    "how to",
    "procedure",
    "steps",
    "replace",
    "remove",
    "install",
    "adjust",
    "check",
    "inspect",
    "test",
    "maintenance"
]

precaution_keywords = [
    "precaution",
    "precautions",
    "safety",
    "warning",
    "caution",
    "danger",
    "safe"
]


def contains_keyword(text, keywords):
    return any(keyword in text for keyword in keywords)


if contains_keyword(query_lower, precaution_keywords):

    question_type = "Precaution"

elif contains_keyword(query_lower, procedure_keywords):

    question_type = "Procedure"

elif contains_keyword(query_lower, cause_remedy_keywords):

    question_type = "Cause and remedy"

else:

    question_type = "General question"


print(f"\nQuestion type: {question_type}")


# ============================================================
# 10. QUERY EXPANSION
# ============================================================

system_expansions = {

    "engine overheating": [
        "engine overheating",
        "engine cooling system",
        "coolant temperature",
        "engine temperature",
        "water temperature",
        "radiator",
        "cooling fan",
        "cooling fan motor",
        "thermostat",
        "coolant level",
        "expansion tank",
        "radiator blockage",
        "coolant circulation",
        "engine coolant",
        "cooling efficiency",
        "charge air cooler",
        "CAC",
        "engine cooling"
    ],

    "engine oil pressure": [
        "engine oil pressure",
        "low oil pressure",
        "oil pressure warning lamp",
        "lubrication system",
        "engine oil pump",
        "oil filter",
        "oil level",
        "oil pressure sensor"
    ],

    "hydraulic system": [
        "hydraulic system",
        "hydraulic pressure",
        "hydraulic pump",
        "hydraulic oil",
        "hydraulic valve",
        "hydraulic cylinder",
        "hydraulic leakage"
    ],

    "fuel system": [
        "fuel system",
        "fuel filter",
        "fuel pump",
        "fuel injection",
        "fuel pressure",
        "fuel leakage",
        "engine fuel"
    ],

    "engine starting": [
        "engine starting",
        "starting failure",
        "starter motor",
        "battery",
        "cranking",
        "engine start"
    ],

    "transmission": [
        "transmission",
        "gearbox",
        "gear shifting",
        "transmission oil",
        "drive system"
    ]
}


def detect_system(question):

    normalized_question = normalize_text(question)

    for system, keywords in system_expansions.items():

        system_words = normalize_text(system).split()

        if all(word in normalized_question for word in system_words):
            return system

        if any(
            normalize_text(keyword) in normalized_question
            for keyword in keywords
        ):
            return system

    return None


detected_system = detect_system(query)

print(
    f"Detected machine system: "
    f"{detected_system if detected_system else 'General'}"
)


# ============================================================
# 11. CREATE EXPANDED QUERY
# ============================================================

expanded_query = query

if detected_system:

    related_terms = system_expansions.get(
        detected_system,
        []
    )

    expanded_query = (
        query
        + " "
        + " ".join(related_terms)
    )


# ============================================================
# 12. EMBED QUERY
# ============================================================

query_embedding = model.encode(
    expanded_query,
    convert_to_numpy=True
).astype(np.float32)

query_embedding = query_embedding / (
    np.linalg.norm(query_embedding) + 1e-10
)


# ============================================================
# 13. SEMANTIC SEARCH
# ============================================================

semantic_results = []

for item in selected_chunks:

    original_index = item["index"]
    chunk = item["chunk"]

    semantic_score = float(
        np.dot(
            embeddings[original_index],
            query_embedding
        )
    )

    semantic_results.append(
        {
            "index": original_index,
            "chunk": chunk,
            "semantic_score": semantic_score
        }
    )


# ============================================================
# 14. KEYWORD RELEVANCE SCORING
# ============================================================

def calculate_keyword_score(text, question, system):

    normalized_text = normalize_text(text)
    normalized_question = normalize_text(question)

    score = 0.0

    question_words = set(
        normalized_question.split()
    )

    text_words = set(
        normalized_text.split()
    )

    common_words = question_words.intersection(
        text_words
    )

    score += len(common_words) * 0.015

    if system:

        related_terms = system_expansions.get(
            system,
            []
        )

        for term in related_terms:

            normalized_term = normalize_text(term)

            if normalized_term and normalized_term in normalized_text:

                score += 0.04

    if "cooling system" in normalized_text:
        score += 0.08

    if "radiator" in normalized_text:
        score += 0.06

    if "coolant" in normalized_text:
        score += 0.06

    if "engine temperature" in normalized_text:
        score += 0.06

    if "thermostat" in normalized_text:
        score += 0.06

    if "cooling fan" in normalized_text:
        score += 0.06

    return score


# ============================================================
# 15. COMBINED RANKING
# ============================================================

for result in semantic_results:

    chunk_text = get_chunk_text(
        result["chunk"]
    )

    keyword_score = calculate_keyword_score(
        chunk_text,
        query,
        detected_system
    )

    result["keyword_score"] = keyword_score

    result["final_score"] = (
        result["semantic_score"] * 0.75
        + keyword_score * 0.25
    )


semantic_results.sort(
    key=lambda result: result["final_score"],
    reverse=True
)


# ============================================================
# 16. RETRIEVE RELEVANT NORMAL CHUNKS
# ============================================================

top_chunks = []

for result in semantic_results:

    if len(top_chunks) >= 10:
        break

    chunk_text = get_chunk_text(
        result["chunk"]
    )

    if not chunk_text.strip():
        continue

    if result["final_score"] < 0.15:
        continue

    top_chunks.append(result)


# ============================================================
# 17. RETRIEVE STRUCTURED CAUSE-REMEDY RECORDS
# ============================================================

cause_remedy_results = []

for item in selected_chunks:

    chunk = item["chunk"]

    chunk_type = get_chunk_type(chunk)

    chunk_id = get_chunk_id(chunk)

    is_cause_remedy = (
        "cause_remedy" in chunk_type
        or "_cause_remedy_" in chunk_id
    )

    if not is_cause_remedy:
        continue

    original_index = item["index"]

    semantic_score = float(
        np.dot(
            embeddings[original_index],
            query_embedding
        )
    )

    keyword_score = calculate_keyword_score(
        get_chunk_text(chunk),
        query,
        detected_system
    )

    final_score = (
        semantic_score * 0.75
        + keyword_score * 0.25
    )

    cause_remedy_results.append(
        {
            "index": original_index,
            "chunk": chunk,
            "semantic_score": semantic_score,
            "keyword_score": keyword_score,
            "final_score": final_score
        }
    )


cause_remedy_results.sort(
    key=lambda result: result["final_score"],
    reverse=True
)


# ============================================================
# 18. EXTRACT CAUSE AND REMEDY PAIRS
# ============================================================

def extract_cause_remedy(text):

    pairs = []

    pattern = re.compile(
        r"Cause:\s*(.*?)\s*Remedy:\s*(.*?)(?="
        r"\s*Cause:|$)",
        re.IGNORECASE | re.DOTALL
    )

    matches = pattern.findall(text)

    for cause, remedy in matches:

        cause = cause.strip()
        remedy = remedy.strip()

        if cause and remedy:

            pairs.append(
                {
                    "cause": cause,
                    "remedy": remedy
                }
            )

    return pairs


# ============================================================
# 19. PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FACTORY INTELLIGENCE COPILOT")
print("=" * 70)

print(f"\nMachine manual: {selected_manual}")

print(f"Question: {query}")

print(f"Question type: {question_type}")

print(f"Detected system: {detected_system}")

print("\n" + "-" * 70)

print("RELEVANT MANUAL INFORMATION")

print("-" * 70)


if top_chunks:

    for index, result in enumerate(
        top_chunks,
        start=1
    ):

        chunk = result["chunk"]

        print(
            f"\n[{index}] Page: {get_chunk_page(chunk)}"
        )

        print(
            f"Relevance score: "
            f"{result['final_score']:.4f}"
        )

        print(
            f"Chunk type: {get_chunk_type(chunk)}"
        )

        print(
            get_chunk_text(chunk)
        )

else:

    print(
        "No sufficiently relevant information "
        "was found in the selected manual."
    )


# ============================================================
# 20. PRINT STRUCTURED CAUSE-REMEDY INFORMATION
# ============================================================

print("\n" + "-" * 70)

print("STRUCTURED CAUSE AND REMEDY RECORDS")

print("-" * 70)

print(
    f"Total cause-remedy records in manual: "
    f"{len(cause_remedy_results)}"
)


structured_pairs = []

for result in cause_remedy_results[:10]:

    chunk = result["chunk"]

    text = get_chunk_text(chunk)

    pairs = extract_cause_remedy(text)

    for pair in pairs:

        structured_pairs.append(
            {
                "cause": pair["cause"],
                "remedy": pair["remedy"],
                "page": get_chunk_page(chunk),
                "score": result["final_score"]
            }
        )


if structured_pairs:

    for index, pair in enumerate(
        structured_pairs,
        start=1
    ):

        print(f"\n[{index}]")

        print(
            f"Cause: {pair['cause']}"
        )

        print(
            f"Remedy: {pair['remedy']}"
        )

        print(
            f"Page: {pair['page']}"
        )

else:

    print(
        "No structured cause-remedy pairs "
        "were extracted."
    )

    print(
        "Use the relevant manual information above "
        "as reference. Do not assume it contains "
        "a confirmed cause or remedy."
    )


# ============================================================
# 21. SOURCE REFERENCES
# ============================================================

print("\n" + "-" * 70)

print("SOURCES")

print("-" * 70)


sources = set()

for result in top_chunks:

    chunk = result["chunk"]

    page = get_chunk_page(chunk)

    sources.add(
        f"{selected_manual} manual - Page {page}"
    )


for source in sorted(sources):

    print(f"- {source}")


print("\n" + "=" * 70)

print("SEARCH COMPLETED")

print("=" * 70)