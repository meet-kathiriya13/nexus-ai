# NEXUS AI — Deployment & Local Startup Guide

## Prerequisites

- **Local Development (without Docker):**
  - Python `3.10+` (`3.11` recommended)
  - Node.js `20+` and npm
  - PostgreSQL `15+` (verified against PostgreSQL `17.11`)
- **Containerized Deployment (Docker):**
  - Docker Engine + Docker Compose v2

## 1. Environment Variables

Never commit `.env` files or embed credentials in Docker images.

### Root `.env` (for Docker Compose)
Copy `.env.example` to `.env` in the workspace root:
- `POSTGRES_USER`: PostgreSQL username used by Compose.
- `POSTGRES_PASSWORD`: Raw PostgreSQL password used to initialize the `postgres` container (required by `docker-compose.yml`).
- `POSTGRES_PASSWORD_URL_ENCODED`: URL-encoded form of `POSTGRES_PASSWORD` (required by `migrate` and `backend` `DATABASE_URL` when the password contains reserved characters like `@`, `:`, `/`, `#`, `%`, `$`, etc.).
- `POSTGRES_DB`: PostgreSQL database name (`nexus_ai`).
- `NEXT_PUBLIC_API_BASE_URL`: Public URL the browser uses to call the backend API (default `http://localhost:8000/api/v1`).

### Backend `.env`
Copy `backend/.env.example` to `backend/.env` and configure:
- `DATABASE_URL`: PostgreSQL connection string (`postgresql+psycopg://...`). URL-encode any reserved characters in the password (`@` -> `%40`). In Docker Compose, `docker-compose.yml` overrides this automatically using `POSTGRES_PASSWORD_URL_ENCODED` to connect internally to `postgres:5432`.
- `JWT_SECRET_KEY`: High-entropy random secret (`>= 32` characters).
- `GEMINI_API_KEY`: Google Gemini API key.
- `BACKEND_CORS_ORIGINS`: JSON array including your frontend origin (e.g., `["http://localhost:3000"]`).
- `BI_READONLY_DATABASE_URL` *(required in `staging` and `production`; optional dev-only fallback)*: Dedicated least-privilege read-only PostgreSQL role URL for BI analytics (`customers`, `products`, `orders`, `order_items`). Must use distinct credentials/role from `DATABASE_URL`. In `development`/`test`, if unset, BI falls back with a warning to `DATABASE_URL` + transaction-level `READ ONLY`. In Docker Compose, set `BI_READONLY_USER`, `BI_READONLY_PASSWORD`, and `BI_READONLY_PASSWORD_URL_ENCODED` in root `.env` so `migrate` provisions the role idempotently without modifying `nexus_pgdata` volumes (`python -m app.database.bi_role --if-configured`).

### Frontend `.env.local` (for local Node runs)
Copy `frontend/.env.example` to `frontend/.env.local` and set `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1`.

## 2. Database Migrations

Alembic revisions (`0001_create_users_table` -> `0002_create_documents_table` -> `0003_phase9_approval_memory`) manage all application schemas, plus `ThreadSafePostgresSaver.setup()` initializes LangGraph checkpoint tables automatically on backend startup.

- **Local PostgreSQL:**
  ```powershell
  cd backend
  .\.venv\Scripts\python.exe -m alembic upgrade head
  ```
- **Docker Compose:**
  The `migrate` service runs `alembic upgrade head` automatically after `postgres` passes its health check and before `backend` starts.

## 3. Running with Docker Compose

```powershell
# From workspace root
docker compose up -d --build
```

- PostgreSQL runs strictly on the internal Compose network (`expose: 5432`, no host port exposed).
- Redis runs strictly on the internal Compose network (`expose: 6379`, no host port exposed) using `redis:7.4.2-alpine` with persistent AOF/RDB snapshots.
- PostgreSQL data persists in named volume `nexus_pgdata`.
- ChromaDB vector storage persists in named volume `nexus_chroma` mounted at `/app/data/chroma`.
- Redis state persists in named volume `nexus_redisdata` mounted at `/data`.
- Backend health & readiness: `http://localhost:8000/api/v1/health` (liveness) and `http://localhost:8000/api/v1/ready` (readiness: verifies PostgreSQL `SELECT 1` and Redis `PING` when `RATE_LIMIT_BACKEND=redis`)
- Frontend dashboard: `http://localhost:3000`

### PostgreSQL Connection Pool Budget & Multi-Worker Constraints
Each backend ASGI worker creates up to three database connection pools:
- **Primary SQLAlchemy pool**: `DB_POOL_SIZE + DB_MAX_OVERFLOW` (`5 + 10 = 15` default)
- **Dedicated BI read-only pool**: `BI_DB_POOL_SIZE + BI_DB_MAX_OVERFLOW` (`3 + 4 = 7` default)
- **LangGraph PostgreSQL checkpointer pool**: `CHECKPOINT_DB_POOL_MAX_SIZE` (`5` default)

Worst-case connections per worker with defaults = `15 + 7 + 5 = 27`. Keep `UVICORN_WORKERS * max_pg_connections_per_worker < PostgreSQL max_connections` (PostgreSQL default `100` cannot safely exceed `3` workers without lowering pool sizes or introducing PgBouncer). Also keep `UVICORN_WORKERS=1` while ChromaDB runs via embedded `PersistentClient` on `/app/data/chroma`.

### Container Security, Resource Budgets & Log Rotation (Phase 12.5.2)
`docker-compose.yml` configures container hardening and conservative memory/CPU budgets suited to an 8 GB RAM development host (~3.77 GiB Docker VM):
- **Security hardening:** `no-new-privileges:true` on all services, `cap_drop: ALL` on `backend`, `frontend`, and `migrate` (minimal required chown/setuid caps only for official `postgres`/`redis` Alpine entrypoints), non-root `appuser` / `nextjs` (`UID 10001`), read-only root filesystems on `backend`, `frontend`, and `migrate` with bounded `noexec,nosuid` `tmpfs` mounts (`/tmp`, `/home/appuser/.cache`, `/app/.next/cache`), multi-stage `backend/Dockerfile` stripping compilers from runtime, and pinned base image digests (`python:3.11-slim`, `postgres:17-alpine`, `redis:7.4.2-alpine`).
- **8 GB Host Conservative Budgets:** `postgres` (`512m` / `1.0 CPU`), `redis` (`256m` / `0.5 CPU`, internal `maxmemory 128mb` + `noeviction`), `backend` (`1024m` / `1.5 CPU`), `frontend` (`384m` / `0.75 CPU`), transient `migrate` (`512m` / `1.0 CPU`). Total steady-state memory cap: `2176 MiB` (~2.1 GiB).
- **Production Scaling Recommendations:** On dedicated staging/production servers (16–32+ GB RAM), allocate `2–4 GiB` to `postgres` (with tuned `shared_buffers`/`work_mem`), `1–2 GiB` to standalone `chromadb` HTTP server, `2–4 GiB` to `backend` before scaling `UVICORN_WORKERS > 1`, `512m–1 GiB` to `redis` (with ACL auth & TLS), and place TLS reverse proxy/ingress (Nginx/Caddy/ALB) in front of internal `backend`/`frontend` ports.
- **Logging & Graceful Shutdown:** `json-file` log rotation (`max-size: 10m`, `max-file: 5`) across all containers; `stop_grace_period` (`30s` on `postgres`/`backend`, `15s` on `redis`/`frontend`); `backend` Docker healthcheck probes `/api/v1/ready` directly.

### Chat Context Store Limitation (`/chat` vs `/agent/run`)
`/api/v1/chat` and `/api/v1/chat/stream` use `ConversationContextStore`, an in-memory, process-local bounded LRU/TTL store (`CHAT_CONTEXT_MAX_CONVERSATIONS=1000`, `CHAT_CONTEXT_MAX_MESSAGES=20`, `CHAT_CONTEXT_TTL_SECONDS=3600`). It is not persisted across container restarts and is not shared across multiple worker processes; durable multi-turn agent workflows use `/api/v1/agent/run` backed by PostgreSQL and LangGraph checkpointing.

### PostgreSQL Backup & Restore
See [backup-and-restore.md](backup-and-restore.md) for custom-format (`-Fc`) PostgreSQL backups (`scripts/backup-postgres.ps1`), retention (`BACKUP_RETENTION_COUNT=7`), `pg_restore --list` verification, isolated test restores, and safe production recovery procedures (`scripts/restore-postgres.ps1`).

### Production TLS Overlay & Deployment Runbook
See [production-runbook.md](production-runbook.md) for staging/production environment validation, Caddy/Nginx TLS reverse-proxy architecture (`docker-compose.prod.yml`), zero-volume-loss deployment steps, rollback, and incident response procedures.

### Redis Health Verification
```powershell
docker compose ps
docker compose exec redis redis-cli ping
```
Expected response: `PONG`.

## 4. Rate Limiting Backends (`memory` vs `redis`)

- **`memory` (`InMemorySlidingWindowLimiter`)**: Process-local sliding window, concurrency leases, and account auth locks. Use **only** for single-worker local development (`UVICORN_WORKERS=1`).
- **`redis` (`RedisSlidingWindowLimiter`)**: Shared atomic ZSET sliding windows, distributed leases, and `SET NX PX` per-account authentication locks across workers. Mandatory when `UVICORN_WORKERS > 1` in `production` or `staging`.
- **Fail-Closed Enforcement**: In `production` and `staging`, `RATE_LIMIT_FAIL_MODE` is strictly enforced as `closed` (outages return HTTP `503 Service Unavailable` rather than silently falling back to process-local memory or permitting unthrottled requests).
- **Persistence & Backups**: Compose configures Redis with `--appendonly yes`, `--save 60 1`, `--maxmemory 128mb`, and `--maxmemory-policy noeviction` stored on `nexus_redisdata`. Because `noeviction` refuses silently dropping active locks/lockouts, monitor Redis memory usage and snapshot/back up `nexus_redisdata` if retaining active 15-minute failed-login lockouts across host maintenance.
- **Switching Back to `memory` Mode Locally**: In `backend/.env`, set `RATE_LIMIT_BACKEND=memory` and `UVICORN_WORKERS=1` to run `uvicorn` without a local Redis server.

## 5. Running Backend Tests

```powershell
cd backend
.\.venv\Scripts\python.exe -m compileall app tests
.\.venv\Scripts\python.exe -m pytest -q
```

To run the live Redis integration suite against a dedicated test Redis instance (do **not** point at a production database index):
```powershell
$env:NEXUS_TEST_REDIS_URL = "redis://127.0.0.1:16379/15"
.\.venv\Scripts\python.exe -m pytest tests_live/test_rate_limit_redis_live.py -q
```

## 6. Running Locally Without Docker

### Backend (Terminal 1)
```powershell
cd backend
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Frontend (Terminal 2)
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` in your browser.
