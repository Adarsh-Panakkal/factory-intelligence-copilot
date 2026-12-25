# Factory Intelligence Copilot

**An AI-powered assistant for searching industrial machine manuals and supporting maintenance troubleshooting.**

Factory Intelligence Copilot is a Retrieval-Augmented Generation (RAG) project that helps users ask natural-language questions about heavy machinery and retrieve relevant information from PDF service manuals. The goal is to make technical documentation easier to search and understand by returning manual-based context with source references.

> **Project status:** In development. Semantic retrieval is implemented; answer generation and PDF table extraction are being improved.

## Project Goals

- Make large machine service manuals easier to search.
- Retrieve relevant manual passages using semantic similarity.
- Generate answers grounded in the retrieved documentation.
- Display source manual names and page numbers to support verification.
- Build a foundation for a user-friendly industrial maintenance assistant.

## How It Works

1. **Load PDF manuals** from the project's manuals directory.
2. **Extract text** from the PDF pages.
3. **Chunk the text** into smaller passages with manual, page, and chunk metadata.
4. **Generate embeddings** for each chunk using Sentence Transformers.
5. **Retrieve relevant passages** by comparing the question embedding with stored chunk embeddings.
6. **Generate an answer** using the retrieved context and a text-to-text generation model.
7. **Show source references** so users can consult the original manual.

```mermaid
flowchart TD
    A[PDF Service Manuals] --> B[Text Extraction]
    B --> C[Chunking and Metadata]
    C --> D[Sentence Transformer Embeddings]
    D --> E[Vector Similarity Search]
    F[User Question] --> G[Question Embedding]
    G --> E
    E --> H[Retrieved Manual Context]
    H --> I[Flan-T5 Answer Generation]
    I --> J[Answer and Source References]
```

## Technology Stack

- **Python**
- **PyMuPDF** — PDF text extraction
- **Sentence Transformers** — semantic embeddings (`all-MiniLM-L6-v2`)
- **NumPy** — similarity calculations and embedding storage
- **Hugging Face Transformers** — answer generation (`google/flan-t5-small`)
- **PyTorch** — model execution
- **PyCharm** — development environment
- **Git and GitHub** — version control

## Current Features

- Batch text extraction from PDF machine manuals
- Text chunking with overlap
- Chunk metadata containing manual name and page number
- Embedding generation and storage
- Semantic search across the manual collection
- RAG prototype that retrieves context and generates a response
- Console output showing retrieved passages and source references

## Project Structure

```text
factory-intelligence-copilot/
├── data/
│   └── manuals/             # PDF manuals (keep only files you are permitted to use)
├── main.py                  # PDF keyword-search prototype
├── read_results.py          # Reads saved search results
├── chunk_manual.py          # Extracts and chunks manual text
├── verify_chunks.py         # Checks generated chunks
├── create_embeddings.py     # Creates and saves embeddings
├── semantic_search.py       # Semantic retrieval
├── generate_answer.py       # Answer-generation experiment
├── rag_answer.py            # RAG question-answering prototype
├── chunks.json              # Generated chunk data (local artifact)
├── embeddings.npy           # Generated embedding vectors (local artifact)
└── README.md
```

*The tree reflects the current project setup and may change as development continues.*

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/factory-intelligence-copilot.git
cd factory-intelligence-copilot
```

Replace `<your-username>` with your GitHub username.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

If a `requirements.txt` file is available:

```bash
pip install -r requirements.txt
```

If it has not been created yet, install the main packages:

```bash
pip install pymupdf numpy sentence-transformers transformers torch
```

### 4. Add PDF manuals

Place machine service manuals you are legally permitted to use in:

```text
data/manuals/
```

### 5. Run the pipeline

Run the scripts in this order when preparing the manual corpus:

```bash
python chunk_manual.py
python verify_chunks.py
python create_embeddings.py
python semantic_search.py
```

To test the RAG prototype:

```bash
python rag_answer.py
```

The first run may download model files from Hugging Face and require an internet connection.

## Example

**Question:**

> When the engine oil pressure warning lamp lights up while the engine is running, what are the possible causes and remedies?

The application retrieves relevant passages from the machine manual and attempts to generate an answer from that context. Source manual and page information are displayed to help verify the response.

**Note:** Answer quality depends on the quality of PDF text extraction, especially for tables. Technical answers must always be checked against the original service manual.

## Roadmap

- [x] Extract text from PDF manuals
- [x] Split extracted text into overlapping chunks
- [x] Store manual/page metadata
- [x] Generate embeddings
- [x] Implement semantic search
- [x] Create an initial RAG prototype
- [ ] Improve extraction of tables, causes, and remedies
- [ ] Improve retrieval relevance and answer quality
- [ ] Add stronger source-grounding and answer validation
- [ ] Build a Streamlit user interface
- [ ] Add manual/machine selection
- [ ] Add automated tests and robust error handling
- [ ] Prepare deployment
- [ ] Add project screenshots and demo

## Limitations

- PDF layouts and tables may not extract cleanly into plain text.
- The language model may generate incomplete or incorrect answers.
- Retrieval results can include passages that are similar in wording but not directly relevant.
- The current prototype is not a substitute for trained maintenance personnel or the official service documentation.

## Responsible Use and Documentation Rights

This project is intended for learning, research, and demonstration. Service manuals may be protected by copyright or subject to license restrictions. Use manuals only when you have permission or a lawful basis to use them.

Do not publish copyrighted manuals, extracted manual content, or datasets in this repository unless you have the necessary rights. The software repository can be shared separately from the manuals used locally.

## Future Vision

The long-term vision is to develop a practical industrial knowledge assistant that can help technicians and maintenance teams find relevant procedures in authorized machine documentation, with clear references and verifiable answers.

## Author

**Adarsh Panakkal**

Aspiring AI Engineer | Data Science

---

If you find this project interesting, feel free to explore the repository and follow its development.
