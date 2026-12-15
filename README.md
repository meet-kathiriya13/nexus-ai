# NEXUS AI

**Enterprise Autonomous AI Agent Platform for Natural-Language Business Intelligence, Grounded RAG Document Intelligence, MCP Tooling, and Human-in-the-Loop Governance.**

![Python](https://img.shields.io/badge/Python-3.11%20%283.10%2B%20local%29-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.135.0-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16.5.1-000000?logo=nextdotjs&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-7.4.2-DC382D?logo=redis&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2.25-1C3C3C)

---

## Project Overview

NEXUS AI is a full-stack, security-hardened AI operations platform built with **FastAPI**, **LangChain / LangGraph**, **Google Gemini 2.5 Flash**, **PostgreSQL 17**, **Redis 7.4.2**, **ChromaDB**, **MCP (Model Context Protocol)**, and **Next.js 16**.

It allows authenticated users to run stateful multi-step AI workflows that query structured PostgreSQL business tables through read-only SQL guards, search private uploaded documents with grounded citations, invoke internal or allowlisted MCP tools, persist long-term user memories, and pause sensitive actions behind an auditable Human-in-the-Loop (HITL) approval gate.

---

## Key Features

- **Autonomous AI Agent Platform:** Stateful LangGraph workflow (`AgentService`) with bounded reasoning loops (`AGENT_MAX_ITERATIONS`), per-turn tool-call caps (`_MAX_TOOL_CALLS_PER_TURN = 5`), safe AST arithmetic (`calculator`), IANA timezone lookup (`current_datetime`), and PostgreSQL checkpoint persistence (`ThreadSafePostgresSaver`).
- **LangChain & LangGraph Orchestration:** Custom `StateGraph(AgentState)` compiled with conditional routing across model reasoning, bounded tool execution, maximum-iteration termination, and `interrupt()` / `Command(resume=...)` HITL resumption.
- **Google Gemini 2.5 Flash & Embeddings:** `ChatGoogleGenerativeAI` (`gemini-2.5-flash`) for direct chat and tool-calling agents, plus `models/gemini-embedding-001` for RAG vector indexing and semantic retrieval, bounded by global RPM quotas.
- **MCP Integrations (`mcp==1.30.0`):** Embedded `FastMCP` server (`nexus-business-mcp`) exposing `6` tools, `2` resources, and `2` prompts over `in_memory` transport, paired with an SSRF-hardened external `MCPClientManager` (allowlisted `stdio` / `streamable_http` with DNS/IP pinning) adapted into LangChain `StructuredTool`s.
- **RAG Document Intelligence:** Authenticated upload and validation for `.pdf`, `.txt`, and `.docx` files with streaming ZIP-bomb and PDF page/character bounds, recursive chunking, Gemini embeddings, per-user ChromaDB collection + metadata isolation, and filename/page citations.
- **Natural-Language to SQL / BI Analytics:** Synthetic demo schema (`customers`, `products`, `orders`, `order_items`), SQLGlot AST read-only validation, allowlisted schemas/tables, blocked system catalogs and side-effect functions, transaction-level `READ ONLY` enforcement, row caps, statement timeouts, and a dedicated least-privilege PostgreSQL `nexus_readonly` role in staging/production.
- **Human-in-the-Loop (HITL) Approvals:** Tools marked `requires_approval=True` pause graph execution in PostgreSQL checkpoints, create SHA-256 action-fingerprinted `approval_requests` + `approval_audit_events`, and atomically claim single-use execution upon user approval or record rejection without side effects. Includes an opt-in simulation tool (`DEMO_APPROVAL_TOOL_ENABLED=false` by default).
- **Persistent Conversations & Long-Term Memory:** User-owned PostgreSQL `conversations` and `conversation_messages` alongside `user_memories` for durable preference/fact recall and user-initiated deletion.
- **Authentication & JWT Revocation:** Argon2id password hashing (`argon2-cffi`), HS256/HS384/HS512 JWTs with `jti` claims, and Redis-backed SHA-256 `jti` token revocation on `POST /api/v1/auth/logout` (failing closed with HTTP `503` in staging/production when Redis is unavailable).
- **Redis Distributed Rate Limiting & Concurrency Leases:** Atomic Redis Lua ZSET sliding-window rate limits, distributed `SET NX PX` per-account login serialization locks, SSE/agent/upload concurrency leases with active heartbeats, and `RATE_LIMIT_FAIL_MODE=closed` enforcement.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Backend API** | Python `3.11.18` (Docker) / `3.10+` compatible, FastAPI `0.135.0`, Starlette `1.3.1`, Uvicorn `0.34.0`, Pydantic `2.14.4` / `pydantic-settings` `2.7.1` |
| **AI & Agent Engine** | LangChain `1.4.10`, LangGraph `1.2.25`, `langgraph-checkpoint-postgres` `3.2.1`, `google-genai` `1.75.0`, `langchain-google-genai` `4.3.7` |
| **MCP & Tools** | `mcp` Python SDK `1.30.0`, `sse-starlette` `3.0.3`, `httpx` `0.28.1` |
| **BI & RAG** | SQLGlot `26.33.0`, ChromaDB `1.0.21` (embedded `PersistentClient`), `pypdf` `6.21.4`, `python-docx` `1.2.0` |
| **Database & Cache** | PostgreSQL `17` (`postgres:17-alpine`), SQLAlchemy `2.0.36`, psycopg `3.2.4` / `psycopg-pool` `3.3.3`, Alembic `1.14.0`, Redis `7.4.2` (`redis:7.4.2-alpine`, `redis` Python `8.1.0`) |
| **Auth & Security** | `PyJWT` `2.15.1`, `argon2-cffi` `23.1.0`, TrustedHost, CORS, streaming JSON body cap (`413`), HTTP security headers |
| **Frontend Dashboard** | Next.js `16.5.1` (App Router, standalone output), React `18.3.1`, TypeScript `5.7.2`, Tailwind CSS `3.4.17`, `lucide-react` |
| **Testing & Tooling** | Pytest `9.0.3`, `pytest-asyncio` `1.3.0`, Vitest `4.1.12`, React Testing Library, ESLint `9.39.5` |
| **Containers & Edge** | Docker & Docker Compose v2, optional Caddy v2 (`caddy:2-alpine`) / Nginx TLS reverse-proxy templates |

---

## Architecture Overview

1. **Client & Edge Routing:** In local development, the Next.js frontend (`:3000`) calls FastAPI (`:8000`) directly over HTTP. Using the optional [docker-compose.prod.yml](docker-compose.prod.yml) overlay, Caddy terminates TLS (`:80` / `:443`) and proxies same-origin `/api/*` and `/health` to internal `backend:8000` and `/*` to internal `frontend:3000`, keeping `backend`, `frontend`, `postgres`, and `redis` off public ports.
2. **Two Distinct Conversation Paths:**
   - **Agent Execution (`POST /api/v1/agent/run`):** Uses `AgentService` + LangGraph + PostgreSQL (`conversations`, `conversation_messages`, LangGraph `checkpoints`, `user_memories`, `approval_requests`).
   - **Direct Chat / SSE Stream (`POST /api/v1/chat`, `POST /api/v1/chat/stream`):** Uses `ChatService` + `GeminiService` with a bounded, process-local in-memory `ConversationContextStore`. Direct SSE streaming is **not** a persistent LangGraph agent stream and does not execute tools or persist turns to PostgreSQL.
3. **Single-Worker Constraint:** Because ChromaDB runs embedded via `PersistentClient` on `/app/data/chroma` (`nexus_chroma` volume) and `ConversationContextStore` is process-local, the backend must remain at `UVICORN_WORKERS=1`.

### Mermaid Architecture Diagram

```mermaid
flowchart LR
    User["Browser / Client"] -->|"HTTPS 443 optional prod Caddy / HTTP 3000 dev"| FE["Next.js 16 Frontend"]
    User -->|"HTTPS 443 /api/* prod / HTTP 8000 dev"| API["FastAPI ASGI Stack (UVICORN_WORKERS=1)"]
    FE -->|"REST JSON & SSE"| API

    subgraph Security["ASGI Security & Auth Pipeline"]
        MW["SecurityHeaders -> TrustedHost -> CORS -> MaxJsonBody"] --> JWT["JWT (PyJWT) + Redis jti Revocation"]
        JWT --> RL["Redis Lua Sliding Window & Concurrency Leases"]
    end

    API --> Security
    Security --> Chat["ChatService (/chat, /chat/stream) + Process-Local ContextStore"]
    Security --> Agent["AgentService (/agent/run) + LangGraph StateGraph"]

    Agent --> Tools["ToolRegistry + Built-in Tools + HITL ApprovalService"]
    Agent --> BI["BI Analytics (SQLGlot AST + Read-Only PG)"]
    Agent --> RAG["RAG Service (PDF/DOCX/TXT + Gemini Embeddings)"]
    Agent --> MCP["MCPClientManager (FastMCP in_memory + SSRF-Pinned HTTP)"]

    Chat --> Gemini["Google Gemini 2.5 Flash"]
    Agent --> Gemini

    Agent --> PG[("PostgreSQL 17 (Internal Network)")]
    BI --> PG
    Tools --> PG
    RAG --> Chroma[("ChromaDB PersistentClient (/app/data/chroma)")]
    RL --> Redis[("Redis 7.4.2 (Internal Network)")]
```

---

## Project Structure

### Backend (`backend/`)

```text
backend/
├── alembic/
│   └── versions/                  # Revisions 0001 (users) -> 0004 (bi_demo_tables)
├── app/
│   ├── agents/                    # LangGraph state, graph builder, LLM factory, Postgres/SQLAlchemy checkpointers
│   ├── api/
│   │   ├── deps.py                # Auth, rate-limit, DB session, and service dependency injection
│   │   └── v1/
│   │       ├── router.py          # Aggregates all v1 domain routers under /api/v1
│   │       └── endpoints/         # auth, ai, agent, conversations, approvals, memory, rag, mcp, system
│   ├── core/                      # config, security, token_revocation, rate_limit, rate_limit_redis, middleware, exceptions, logging
│   ├── database/                  # SQLAlchemy base/sessions, BI read-only role provisioning (bi_role.py)
│   ├── mcp/                       # FastMCP internal server, SSRF-guarded client_manager, policy, LangChain adapter
│   ├── models/                    # ORM models: user, document, conversation, memory, approval, analytics
│   ├── rag/                       # extractor (PDF/DOCX/TXT guards), chunker, Gemini embeddings, ChromaVectorStore
│   ├── schemas/                   # Pydantic v2 DTOs across all domains
│   ├── services/                  # Business logic: agent, chat, conversation, approval, memory, BI/SQL, RAG, auth, gemini
│   ├── tools/                     # ToolRegistry, AST calculator, datetime, demo HITL tool, BI tools, RAG tools
│   └── main.py                    # FastAPI app factory, lifespan startup/shutdown, middleware registration
├── tests/                         # 19 automated pytest modules (278 tests)
├── tests_live/                    # Opt-in live Postgres & Redis verification tests
├── Dockerfile                     # Multi-stage python:3.11-slim build (non-root appuser UID 10001)
├── pytest.ini
└── requirements.txt
```

### Frontend (`frontend/`)

```text
frontend/
├── src/
│   ├── app/
│   │   ├── layout.tsx & page.tsx  # Root layout, theme/auth providers, redirect logic
│   │   ├── login/ & register/     # Authentication pages
│   │   └── dashboard/
│   │       ├── layout.tsx         # ProtectedRoute + AppShell
│   │       ├── page.tsx           # AI Agent workspace, conversation sidebar, tool trace, optional direct SSE toggle
│   │       ├── analytics/page.tsx # Read-only Business BI query & table view
│   │       ├── approvals/page.tsx # Pending/approved/rejected HITL queue & audit trail
│   │       ├── documents/page.tsx # Document upload, status, semantic search with citations, deletion
│   │       ├── mcp/page.tsx       # MCP server health, tools, resources, and prompts explorer
│   │       └── memory/page.tsx    # Long-term user memory viewer, editor, and deletion
│   ├── components/                # AppShell, AuthContext, ProtectedRoute, ThemeContext, StatusBanner
│   ├── lib/                       # api-client.ts (REST + SSE), types.ts
│   └── __tests__/                 # Vitest + React Testing Library suites (4 files, 13 tests)
├── Dockerfile                     # Multi-stage node:22-alpine (digest-pinned, non-root nextjs UID 10001)
├── eslint.config.mjs              # ESLint 9 flat config
└── vitest.config.ts
```

---

## Database Architecture

PostgreSQL `17` runs on the internal Compose network (`nexus_pgdata` volume) with Alembic managing schema revisions (`0001` through `0004`):

- **Application Tables:** `users`, `documents`, `conversations`, `conversation_messages`, `user_memories`, `approval_requests`, `approval_audit_events`.
- **LangGraph Checkpointing:** `ThreadSafePostgresSaver.setup()` initializes and maintains `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, and `checkpoint_migrations` for durable workflow state and HITL `interrupt()` resumption. *(Alembic `0003` also creates `agent_checkpoints` and `agent_checkpoint_writes` used by the SQLite test fallback `SQLAlchemyCheckpointSaver`.)*
- **Business Intelligence Schema (`0004_create_bi_demo_tables`):** Seeded synthetic analytics tables (`customers`, `products`, `orders`, `order_items`). In staging/production, BI queries run over `BI_READONLY_DATABASE_URL` via role `nexus_readonly` (`NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, `default_transaction_read_only = on`, `statement_timeout = 10000ms`), granted `SELECT` exclusively on those four analytics tables.
- **Connection Pool Budget:** Defaults to `15` primary + `7` BI read-only + `5` checkpointer = `27` worst-case connections per worker.

---

## API Endpoint Overview

Root endpoints ([main.py](backend/app/main.py)): `GET /` (service metadata) and `GET /health` (liveness). All versioned routes sit under `API_V1_PREFIX` (`/api/v1`):

| Domain | Endpoints | Auth & Protection |
| --- | --- | --- |
| **System** | `GET /api/v1/`, `GET /api/v1/health`, `GET /api/v1/ready` | Public liveness & DB/Redis dependency readiness (`200` / `503`) |
| **Authentication** | `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `GET /api/v1/auth/me`, `POST /api/v1/auth/logout` | IP + account login/register rate limits, distributed account auth lock, Redis `jti` revocation |
| **Direct AI Chat** | `GET /api/v1/ai/health`, `POST /api/v1/chat`, `POST /api/v1/chat/stream` | Bearer JWT, user RPM/daily quotas, global Gemini RPM quota, SSE concurrency leases |
| **Agent** | `GET /api/v1/agent/tools`, `POST /api/v1/agent/run` | Bearer JWT, user RPM/daily + concurrency lease, global Gemini quota, LangGraph bounds |
| **Conversations** | `GET /api/v1/conversations`, `POST /api/v1/conversations`, `GET /api/v1/conversations/{conversation_id}`, `DELETE /api/v1/conversations/{conversation_id}` | Bearer JWT + strict owner isolation + checkpoint thread deletion |
| **HITL Approvals** | `GET /api/v1/approvals`, `GET /api/v1/approvals/{approval_id}`, `POST /api/v1/approvals/{approval_id}/approve`, `POST /api/v1/approvals/{approval_id}/reject` | Bearer JWT + owner check + SHA-256 fingerprint & atomic claim + checkpoint resume |
| **Long-Term Memory** | `GET /api/v1/memory`, `POST /api/v1/memory`, `DELETE /api/v1/memory/{memory_id}` | Bearer JWT + strict user scoping |
| **Documents (RAG)** | `POST /api/v1/documents/upload`, `GET /api/v1/documents`, `GET /api/v1/documents/{document_id}/status`, `DELETE /api/v1/documents/{document_id}`, `POST /api/v1/documents/search` | Bearer JWT, upload/concurrency rate limits, file/ZIP/PDF safety checks, vector cleanup |
| **MCP Integrations** | `GET /api/v1/mcp/servers`, `GET /api/v1/mcp/tools`, `GET /api/v1/mcp/resources`, `GET /api/v1/mcp/prompts`, `GET /api/v1/mcp/servers/{server_id}/health` | Bearer JWT, MCP rate limit, allowlist/approval/SSRF policy enforcement |

---

## Authentication & Security Architecture

- **Password & Token Security:** Passwords hashed with **Argon2id**. Access tokens require `sub`, `exp`, `iat`, `type`, and `jti` claims signed via HS256/HS384/HS512 using a `>= 32`-character secret (`JWT_SECRET_KEY`). `POST /api/v1/auth/logout` stores a domain-separated SHA-256 hash of `jti` in Redis until token expiry.
- **Fail-Closed Production Invariants (`config.py`):** In `staging` and `production`, startup rejects `DEBUG=true`, placeholder or short secrets, wildcard `ALLOWED_HOSTS` or `BACKEND_CORS_ORIGINS`, `RATE_LIMIT_FAIL_MODE != closed`, `RATE_LIMIT_ENABLED=false`, `UVICORN_WORKERS > 1` with `memory` limiter, non-distinct `BI_READONLY_DATABASE_URL`, and `MCP_ALLOW_LOCALHOST_HTTP_IN_DEV=true`.
- **Edge & Payload Hardening:** Security response headers, sanitized HTTP `422` validation responses (raw submitted inputs stripped), streaming `MAX_JSON_BODY_BYTES` enforcement (`413`), and proxy-aware client IP extraction restricted to `RATE_LIMIT_TRUSTED_PROXIES`.
- **SSRF & SQL/Upload Defenses:** External MCP `streamable_http` enforces domain/port allowlists, blocks non-global IPs, disables HTTP redirects and proxy `trust_env`, and pins validated IPs at connection time via custom HTTPX/httpcore transport. BI queries enforce SQLGlot AST allowlists/blocklists (`_HARD_BLOCKED_TABLES`), read-only transactions, row limits, and timeouts.

---

## RAG Workflow

1. **Upload & Content Validation:** `POST /api/v1/documents/upload` verifies extension, MIME type, magic bytes/structure, and size (`MAX_UPLOAD_SIZE_MB = 20`). DOCX uploads undergo streaming ZIP checks (max `500` entries, `50 MB` total uncompressed, `20 MB` per entry, `100:1` compression ratio, path/symlink/encryption rejection); PDFs enforce page and streaming character caps (`RAG_MAX_PDF_PAGES = 100`, `RAG_MAX_EXTRACTED_CHARS = 500000`).
2. **Chunking & Embeddings:** Normalized page text is chunked (`RAG_CHUNK_SIZE = 1000`, `RAG_CHUNK_OVERLAP = 200`) and embedded via `models/gemini-embedding-001`.
3. **User-Isolated Vector Persistence:** Embeddings are stored in ChromaDB (`PersistentClient`) using deterministic per-user collections (`<prefix>_u_<user_id>`) plus `user_id` metadata filters.
4. **Grounded Retrieval:** Both `POST /api/v1/documents/search` and the agent's `search_user_documents` tool (`ContextVar`-bound to the verified JWT `user_id`) return passages with document filenames and page metadata, and `DELETE /api/v1/documents/{document_id}` removes both PostgreSQL metadata and ChromaDB vectors.

---

## Agent Execution & Approval Workflow

```mermaid
flowchart TD
    Start(["POST /api/v1/agent/run"]) --> Agent["agent_node (Gemini 2.5 Flash + Bound Tools)"]
    Agent --> Router{"route_after_agent"}
    Router -->|"No tool calls / error"| EndNode(["END + Persist Messages"])
    Router -->|"iteration_count >= max_iterations"| MaxIter["max_iterations_node"] --> EndNode
    Router -->|"Safe tools within turn cap"| Tools["tools_node (ToolRegistry.execute)"] --> Agent
    Router -->|"Tool requires_approval=True"| Gate["approval_gate_node (LangGraph interrupt + DB Batch)"]
    Gate -.->|"Paused in PostgreSQL checkpoints"| Pending(["HTTP 200 status=approval_required"])
    Pending -->|"POST /api/v1/approvals/{id}/approve or /reject"| Resume["ApprovalService atomic claim + Command(resume)"] --> Agent
```

1. **Tool Governance:** `AgentService` clones the default `ToolRegistry`, merges eligible MCP tools as `StructuredTool`s, sets user-isolation context (`agent_user_id_ctx`), and invokes the compiled graph under `make_thread_id(user_id, conversation_id)`.
2. **Persistent HITL Interrupt:** Sensitive tools create `approval_requests` bound to a canonical SHA-256 fingerprint (`user_id`, `conversation_id`, `tool_name`, `server_id`, `proposed_arguments`) and pause via LangGraph `interrupt()`.
3. **Atomic Resolution:** `POST /api/v1/approvals/{id}/approve` (or `/reject`) verifies owner, status, expiry, and fingerprint, claims execution once in PostgreSQL (`UPDATE ... WHERE status='pending'`), executes or rejects the tool, writes `approval_audit_events`, and resumes the checkpointed workflow via `Command(resume=...)`.

---

## Docker Local Development Setup

### Prerequisites
- Docker Engine + Docker Compose v2 (`docker compose version`)
- Free RAM/disk sufficient for local containers (steady-state Compose limits total `2176 MiB`)

### Steps
1. **Create root and backend environment files from templates** (never commit real `.env` files):
   ```powershell
   Copy-Item .env.example .env
   Copy-Item backend\.env.example backend\.env
   Copy-Item frontend\.env.example frontend\.env.local
   ```
2. **Populate required values in `.env` and `backend/.env`** (see [Environment Variable Setup](#environment-variable-setup)).
3. **Validate Compose configuration and start the stack:**
   ```powershell
   docker compose config --quiet
   docker compose up -d --build --wait
   ```
4. **Verify local services:**
   - Frontend Dashboard: `http://localhost:3000`
   - Backend Liveness: `http://localhost:8000/health` and `http://localhost:8000/api/v1/health`
   - Backend Dependency Readiness (PostgreSQL + Redis): `http://localhost:8000/api/v1/ready`
   - Internal-only stores: `postgres` (`5432`) and `redis` (`6379`) remain on the internal Compose network without host ports.

---

## Environment Variable Setup

Always start from the committed `.env.example` templates and never store real secrets in repository files:

- **Root [.env.example](.env.example):**
  - `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_PASSWORD_URL_ENCODED` (percent-encode reserved characters such as `@`, `:`, `/`, `#`, `%` for `DATABASE_URL`).
  - `BI_READONLY_USER`, `BI_READONLY_PASSWORD`, `BI_READONLY_PASSWORD_URL_ENCODED` *(required in staging/production; optional in dev)*.
  - `NEXT_PUBLIC_API_BASE_URL` (baked at `frontend` build time; default `http://localhost:8000/api/v1`).
  - `RATE_LIMIT_BACKEND=redis`, `RATE_LIMIT_REDIS_URL=redis://redis:6379/0`, `RATE_LIMIT_FAIL_MODE=closed`, `UVICORN_WORKERS=1`.
  - Production overlay variables (`NEXUS_DOMAIN`, `ACME_EMAIL`, `ENABLE_HSTS`, `RATE_LIMIT_TRUSTED_PROXIES`).
- **Backend [backend/.env.example](backend/.env.example):**
  - `APP_ENV`, `DEBUG`, `ALLOWED_HOSTS`, `BACKEND_CORS_ORIGINS`, `ENABLE_HSTS`, `MAX_JSON_BODY_BYTES`.
  - `JWT_SECRET_KEY` (`>= 32` random characters), `JWT_ALGORITHM=HS256`.
  - `GEMINI_API_KEY`, `GEMINI_MODEL=gemini-2.5-flash`, `GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001`.
  - `DATABASE_URL`, `BI_READONLY_DATABASE_URL`, pool limits, `DEMO_APPROVAL_TOOL_ENABLED=false`, and MCP allowlists.
- **Frontend [frontend/.env.example](frontend/.env.example):**
  - `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1` (non-secret public API URL only).

---

## Testing & Verification

### Running Tests Locally

**Backend:**
```powershell
cd backend
.\.venv\Scripts\python.exe -m compileall -q app tests
.\.venv\Scripts\python.exe -m pytest -q
```

**Frontend:**
```powershell
cd frontend
npm run typecheck
npm run lint
npm test
```

### Observed Verification Results (`2026-12-15`)

- **Backend Automated Suite (`backend/tests/`):** `278 passed, 9 warnings in 95.40s` under `Python 3.10.11`, `pytest-9.0.3`, `pytest-asyncio-1.3.0` (warnings are Starlette `HTTP_413`/`HTTP_422` and `anyio` deprecation notices); targeted security/config re-check (`test_production_config.py`, `test_edge_security.py`, `test_jwt_revocation.py`, `test_reliability_phase123.py`): `90 passed, 6 warnings in 14.07s`.
- **Frontend Checks (`frontend/`):** `tsc --noEmit` exit `0`, `eslint .` exit `0`, `vitest run` (`4` test files, `13` tests passed).
- **Live Opt-In Suites (`backend/tests_live/`):** `5` live integration tests (`test_bi_readonly_pg_live.py`, `test_rate_limit_redis_live.py`) exist for dedicated external PostgreSQL/Redis environments.
- **Local Docker Stack & DR Drill (`2026-12-15`):** `docker compose config --quiet` exited `0`; `postgres`, `redis`, `backend` (`/api/v1/ready` HTTP `200`), and `frontend` (`http://127.0.0.1:3000/` HTTP `200`) verified healthy; isolated PostgreSQL restore drill verified archive `nexus-pg-20261214T112820Z.dump` (`113` entries) restored cleanly into temporary database `nexus_ai_dr_20261215` (`18` tables, Alembic `0004_create_bi_demo_tables`).

---

## Production Deployment Status & Limitations

- **Locally Verified vs. Public Production:** End-to-end APIs, Docker Compose services, `/api/v1/ready`, JWT revocation, rate limiting, and PostgreSQL DR restores are verified **locally** on Docker Desktop. The platform is **not** deployed to a public production environment.
- **TLS Reverse Proxy Overlay:** [docker-compose.prod.yml](docker-compose.prod.yml) and [docker/proxy/Caddyfile](docker/proxy/Caddyfile) pass merged Compose configuration validation (`docker compose -f docker-compose.yml -f docker-compose.prod.yml config --quiet` with synthetic domain/email variables), remove public host ports from `backend` and `frontend`, and route via Caddy (`80`/`443`). However, live ACME TLS certificate issuance, public DNS resolution, and HSTS over live HTTPS require a public host/domain and remain unverified.
- **Architectural & Operational Limitations:**
  - Embedded ChromaDB and `ConversationContextStore` constrain the backend to `UVICORN_WORKERS=1`.
  - Direct SSE streaming (`/api/v1/chat/stream`) uses `ChatService` + non-persistent process-local context rather than LangGraph agent orchestration.
  - Internal Redis in `docker-compose.yml` relies on Docker network isolation without ACL password authentication; external/multi-host deployments should enable Redis ACL auth and `rediss://`.
  - Two transitive/runtime Python advisories (`chromadb==1.0.21` and `orjson==3.13.0`) currently have no upstream fixed PyPI release (`pip-audit` as of `2026-12-15`), and container OS CVEs were not scanned locally because `trivy` is not installed and `docker scout cves` requires Docker Hub login (offline SPDX 2.3 SBOMs were generated via `docker scout sbom`).

---

## Backup, Restore & Detailed Documentation

- **Deployment & Local Startup:** [docs/deployment.md](docs/deployment.md)
- **Production Deployment & DR Runbook:** [docs/production-runbook.md](docs/production-runbook.md)
- **PostgreSQL Backup & Restore Guide:** [docs/backup-and-restore.md](docs/backup-and-restore.md) (`scripts/backup-postgres.ps1`, `scripts/restore-postgres.ps1`)
- **Subsystem Architecture Docs:**
  - [docs/agent-architecture.md](docs/agent-architecture.md)
  - [docs/business-intelligence.md](docs/business-intelligence.md)
  - [docs/rag-document-intelligence.md](docs/rag-document-intelligence.md)
  - [docs/mcp-integration.md](docs/mcp-integration.md)
  - [docs/approval-and-memory.md](docs/approval-and-memory.md)

---

## Roadmap

- Synchronize `docs/agent-architecture.md` with Phase 9 `PostgresSaver` checkpoint `interrupt()` resumption and remove stale Phase 1 `.gitkeep` placeholders.
- Add GitHub Actions CI (`pytest`, `compileall`, `typecheck`, `lint`, `vitest`, `pip-audit`, `npm audit`, Trivy).
- Expand frontend Vitest coverage (`analytics`, `mcp`, `AppShell`, SSE chat) and add unified `requirements-dev.txt` / hash-pinned Python lockfiles.
- Optional future scaling: extract ChromaDB to a standalone HTTP vector server and add PgBouncer + multi-worker Uvicorn with LangGraph SSE event streaming.

---

## Maintainer & Repository Notes

NEXUS AI is maintained in this project workspace without committed personal contact handles or a repository `LICENSE` file yet. Before publishing publicly on GitHub, add your preferred `LICENSE`, author contact details, and initialize Git tracking cleanly while keeping `.env` and `backups/` excluded via [.gitignore](.gitignore).
