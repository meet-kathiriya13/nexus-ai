# NEXUS AI — RAG Document Intelligence (Phase 7)

This document describes the Retrieval-Augmented Generation (RAG) document ingestion, vector indexing, semantic retrieval, citation, and agent integration architecture in NEXUS AI.

---

## 1. Architecture Overview

| Component | Module | Responsibility |
| --- | --- | --- |
| **Document ORM & Migration** | `backend/app/models/document.py`, `backend/alembic/versions/0002_create_documents_table.py` | Stores owner-scoped document metadata, SHA-256 deduplication hash, processing status (`processing`, `ready`, `failed`), page count, and chunk count in PostgreSQL. |
| **Validator & Extractor** | `backend/app/rag/extractor.py` | Sanitizes filenames, checks extension/MIME/content magic bytes, enforces size and page limits, rejects encrypted/malformed/empty files, and extracts text from PDF (`pypdf`), DOCX (`python-docx`), and TXT. |
| **Normalizer & Chunker** | `backend/app/rag/chunker.py` | Normalizes whitespace and splits pages along natural boundaries with configurable size (`RAG_CHUNK_SIZE`) and overlap (`RAG_CHUNK_OVERLAP`), preserving `document_id`, `user_id`, `filename`, `page_number`, and `chunk_index`. |
| **Gemini Embeddings** | `backend/app/rag/embeddings.py` | Generates `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` embeddings via `google-genai` using `models/gemini-embedding-001` with bounded retries and timeout handling. |
| **ChromaDB Vector Store** | `backend/app/rag/vector_store.py` | Persists vectors locally via `chromadb.PersistentClient` using strict per-user collections and `user_id` metadata filters (`cosine` similarity). |
| **RAG Service** | `backend/app/services/rag_service.py` | Coordinates ingestion, deduplication, failure rollback/cleanup, user-scoped search, prompt-injection-resistant context assembly, and grounded citations. |
| **Agent Tool** | `backend/app/tools/rag_tools.py` | Exposes `search_user_documents` in the shared `ToolRegistry`, reading user identity exclusively from `agent_user_id_ctx` (`ContextVar`). |
| **API Endpoints** | `backend/app/api/v1/endpoints/rag.py` | Authenticated `/api/v1/documents/*` endpoints. |

---

## 2. Document Ingestion Lifecycle

1. **Upload & Bounded Read:** `POST /api/v1/documents/upload` reads at most `MAX_UPLOAD_SIZE_MB` + 1 byte to fail fast on oversized payloads.
2. **Validation & Extraction:** `extract_document_content()` sanitizes the filename, checks extension + MIME + magic bytes (`%PDF-`, DOCX ZIP structure, non-binary TXT), rejects encrypted PDFs and empty documents, and enforces `RAG_MAX_PDF_PAGES` and `RAG_MAX_EXTRACTED_CHARS`.
3. **Deduplication:** Computes SHA-256 of the raw file; if an identical `ready` document already exists for that user and `reprocess=false`, returns the existing record without re-embedding.
4. **Chunking & Embedding:** Splits text into overlapping chunks and embeds batches via `GeminiEmbeddingService` (`models/gemini-embedding-001`).
5. **Vector Persistence & Failure Cleanup:** Upserts vectors to `ChromaVectorStore` and marks `Document.status = "ready"`. If embedding or vector storage fails, partial vectors are deleted and `status` is recorded as `"failed"`.

---

## 3. API Endpoints (All JWT-Protected)

| Method & Path | Purpose |
| --- | --- |
| `POST /api/v1/documents/upload` | Upload and index a `.pdf`, `.txt`, or `.docx` file (`multipart/form-data`, optional `?reprocess=true`). |
| `GET /api/v1/documents` | List all documents owned by the authenticated user. |
| `GET /api/v1/documents/{document_id}/status` | Retrieve processing status, page count, and chunk count (owner-checked). |
| `DELETE /api/v1/documents/{document_id}` | Delete document metadata and associated ChromaDB vectors (owner-checked). |
| `POST /api/v1/documents/search` | Run semantic search and optionally generate a grounded answer with citations (`filename`, `page_number`, `chunk_index`, `score`, `excerpt`). |

---

## 4. Security Controls

- **Ownership & Isolation:** Every DB query filters by `current_user.id`; ChromaDB uses **both** per-user collections and `where={"user_id": ...}` filters. `search_user_documents` reads `user_id` strictly from `agent_user_id_ctx` (never from LLM arguments).
- **Path & Filename Safety:** Filenames are stripped of directory segments and unsafe characters; server filesystem paths are never exposed in responses.
- **Prompt Injection Defense:** Retrieved text is enclosed in `<document_excerpt>` tags with explicit system instructions treating document content as untrusted data only. Citations are built programmatically from ChromaDB metadata—never invented by the LLM.
- **No Secret/Content Leakage:** Logs record document IDs, counts, and file types, never document contents or `GEMINI_API_KEY`.

---

## 5. Storage & Embedding Configuration

Configure in `backend/.env`:

```env
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
CHROMA_PERSIST_DIRECTORY=./data/chroma
CHROMA_COLLECTION_NAME=nexus_knowledge_base
MAX_UPLOAD_SIZE_MB=20
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200
RAG_MAX_PDF_PAGES=100
RAG_MAX_EXTRACTED_CHARS=500000
RAG_DEFAULT_TOP_K=5
RAG_MAX_TOP_K=15
RAG_DEFAULT_MIN_SCORE=0.25
```

---

## 6. Example Questions

Via `POST /api/v1/documents/search` or `POST /api/v1/agent/run`:
- *"What is our enterprise SLA response time according to the uploaded policy PDF?"*
- *"Summarize the Q4 hiring plan from my uploaded DOCX report with page/source references."*
- *"Do my uploaded documents mention any discount approval thresholds?"*

---

## 7. Known Limitations

- **Scanned/Image-only PDFs:** PDFs without embedded text (requiring OCR) are rejected with `"No extractable text found in the uploaded PDF."` rather than silently indexed empty.
- **Local ChromaDB Storage:** `PersistentClient` stores vectors on local disk (`CHROMA_PERSIST_DIRECTORY`), suited for single-node deployments; multi-replica deployments would require Chroma client/server mode or a managed vector DB.
- **External API Dependency:** Live embedding and grounded generation require a valid `GEMINI_API_KEY`.

