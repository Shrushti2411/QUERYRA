# QUERYRA — Your Knowledge. Connected.

QUERYRA is a full-stack Retrieval-Augmented Generation (RAG) document intelligence platform built from scratch in Python and vanilla HTML/CSS/JavaScript—without LangChain or React—so every layer of ingestion, adaptive chunking, embedding, vector search, grounded LLM generation, and citation tracking is explicit and inspectable.

---

## Architecture Overview

```text
Ingestion & Indexing Pipeline:
  PDF Upload (FastAPI UploadFile)
    -> PyMuPDF Page-by-Page Text Extraction
    -> Universal Adaptive Chunking (Structure-Aware + Recursive + Table Units)
    -> SentenceTransformer ("passage: " prefix, 384-d L2-normalized)
    -> ChromaDB Persistent Vector Store + Document Registry

Question-Answering Pipeline:
  User Question (Vanilla JS Frontend)
    -> SentenceTransformer ("query: " prefix, 384-d L2-normalized)
    -> ChromaDB Cosine Similarity Search (with optional document_ids filter)
    -> Similarity Threshold Filtering
    -> Controlled RAG Prompt -> Groq LLM
    -> Grounded Answer + Page-Level Citations
```

---

## Technology Stack

- **Backend:** Python 3.13, FastAPI, Uvicorn, Pydantic, `python-dotenv`
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (served directly by FastAPI at `/`)
- **PDF Extraction:** PyMuPDF (`pymupdf`) + `python-multipart`
- **Chunking:** Custom structure-aware adaptive chunker (`backend/app/chunking/`)
- **Embeddings & Similarity:** `sentence-transformers` (`intfloat/multilingual-e5-small`), NumPy
- **Vector Database:** ChromaDB (`chromadb.PersistentClient` with cosine HNSW space)
- **LLM Inference:** Groq Python SDK (`groq`)

---

## Embedding Model & Vector Database Details

- **Embedding Model:** `intfloat/multilingual-e5-small`
  - **Dimension:** `384`
  - **Max Sequence Length:** `512` tokens
  - **Asymmetric Prefixes:** `"passage: "` for document chunks, `"query: "` for user questions
  - **Normalization:** L2-normalized (`||v||_2 == 1.0`), validated against `max_seq_length` before encoding to prevent silent truncation
  - **Chunking Reconciliation:** Chunking defaults (`target=400`, `max=500`, `overlap=50`) are reconciled against the real HuggingFace tokenizer and reserved prefix/special-token overhead
- **Vector Store:** `ChromaDB` (`./chroma_db` by default)
- Persists embeddings, chunk text, `document_id`, `chunk_id`, `page_numbers`, `section_title`, and `heading_path` across server restarts
  - Uses SHA-256 file hashing to prevent duplicate document indexing and supports scoped querying (`document_ids`) and document deletion
- Stores original PDFs under `chroma_db/original_pdfs/` using opaque document-ID-derived filenames
- Stores conversation messages and selected document IDs in `chroma_db/conversations_registry.json`

---

## Project Structure

```text
QUERYRA/
├── backend/
│   ├── __init__.py
│   └── app/
│       ├── __init__.py
│       ├── main.py                  # FastAPI app, CORS, /health, static UI mount
│       ├── config.py                # Typed environment-backed settings
│       ├── ingestion/               # PyMuPDF validation/extraction + /api/documents/*
│       ├── chunking/                # Normalizer, analyzer, splitters, AdaptiveChunker
│       ├── embeddings/              # E5 model cache, validation, NumPy similarity
│       ├── retrieval/               # ChromaVectorStore, RetrieverService, /api/retrieval/*
│       └── generation/              # Prompt builder, GroqRAGGenerator, /api/chat/query
├── frontend/
│   ├── index.html                   # Chat-first workspace & document library UI
│   ├── style.css                    # Obsidian Signal dark theme & responsive layout
│   └── script.js                    # API integration, uploads, threads & citations
├── tests/
│   ├── __init__.py
│   ├── test_chunking.py
│   ├── test_embeddings.py
│   ├── test_vector_store_and_retrieval.py
│   └── test_generation_and_e2e.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Local Startup (Windows PowerShell)

1. **Activate the virtual environment:**
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and add your real Groq API key (`GROQ_API_KEY=...`). Never commit `.env` to Git.

4. **Start the backend (which also serves the frontend at `/`):**
   ```powershell
   python -m uvicorn backend.app.main:app --reload --reload-dir backend
   ```

5. **Open QUERYRA:**
   - **Web App UI:** `http://127.0.0.1:8000/`
   - **Swagger API Docs:** `http://127.0.0.1:8000/docs`
   - *(Optional standalone frontend preview)*: Open `frontend/index.html` directly in your browser while Uvicorn is running (CORS is enabled).

---

## API Documentation

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Check server health, Groq configuration status, and indexed document count |
| `POST` | `/api/documents/upload` | Upload PDF, extract text, chunk adaptively, embed, and store in ChromaDB (`?index=false` for extraction only) |
| `GET` | `/api/documents` | List indexed documents (`filename`, `uploaded_at`, `total_pages`, `chunk_count`, `status`) |
| `GET` | `/api/documents/{document_id}/file` | Open the persisted original PDF when available |
| `DELETE` | `/api/documents/{document_id}` | Delete a document and all of its vectors from ChromaDB |
| `POST` | `/api/retrieval/search` | Embed a question and return top-k ranked chunks from ChromaDB (no LLM call) |
| `POST` | `/api/chat/query` | Run Retrieval -> Controlled Prompt -> Groq LLM -> Grounded Answer + Citations |
| `GET` | `/api/conversations` | List persisted conversations, messages, and document associations |
| `GET` | `/api/conversations/{conversation_id}` | Load one persisted conversation |
| `PUT` | `/api/conversations/{conversation_id}` | Create or update conversation messages and selected document IDs |

---

## Testing

Run the full unit and end-to-end test suite:
```powershell
python -m unittest discover -s tests -v
```

---

## Known Limitations

- **Scanned / Image-Only PDFs:** PyMuPDF extracts embedded text layers without OCR; scanned image PDFs have no extractable text and are rejected at upload (`422`).
- **Complex PDF Layouts:** Borderless single-space tables, merged table cells, and complex multi-column layouts cannot always be reconstructed perfectly from plain-text extraction.
- **Groq API Key Required for Live Answers:** Retrieval and document indexing work completely locally, while `/api/chat/query` requires a valid `GROQ_API_KEY` in `.env` when relevant chunks are found.
- **Legacy Original PDFs:** PDFs indexed before original-file persistence was added cannot be reconstructed from ChromaDB; their extracted text, embeddings, metadata, and retrieval remain available. Re-uploading identical bytes reuses the existing indexed document and can restore its original file.
