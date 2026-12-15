# NEXUS AI — Production Deployment & Disaster Recovery Runbook (Phase 12.5.4)

This runbook defines end-to-end procedures for preparing, validating, deploying, verifying, rolling back, and recovering NEXUS AI across **Local Development**, **Staging**, and **Production** environments.

---

## 1. Environment Distinction (`development` vs `staging` vs `production`)

| Control | Local Development (`APP_ENV=development`) | Staging (`APP_ENV=staging`) | Production (`APP_ENV=production`) |
|---|---|---|---|
| Compose files | `docker-compose.yml` | `docker-compose.yml` + `docker-compose.prod.yml` | `docker-compose.yml` + `docker-compose.prod.yml` |
| TLS termination | None (`http://localhost:3000`, `:8000`) | Required via reverse proxy (`https://<staging-domain>`) | Required via reverse proxy (`https://<prod-domain>`) |
| `DEBUG` | `false` (optional `true` locally only) | Must be `false` | Must be `false` |
| `/docs` & `/redoc` | Enabled | Disabled automatically (`None`) | Disabled automatically (`None`) |
| `ALLOWED_HOSTS` | Defaults to `localhost`, `127.0.0.1`, `backend` | Explicit domain list + `"127.0.0.1"` (no wildcards) | Explicit domain list + `"127.0.0.1"` (no wildcards) |
| `BACKEND_CORS_ORIGINS` | `["http://localhost:3000"]` | Explicit `https://` origin(s), no `*` | Explicit `https://` origin(s), no `*` |
| `ENABLE_HSTS` | `false` | `true` (only behind active HTTPS) | `true` (only behind active HTTPS) |
| `RATE_LIMIT_BACKEND` | `memory` or `redis` | `redis` (enforces distributed limits & JWT revocation) | `redis` (enforces distributed limits & JWT revocation) |
| `RATE_LIMIT_FAIL_MODE` | `closed` recommended | Must be `closed` (returns `503`) | Must be `closed` (returns `503`) |
| `BI_READONLY_DATABASE_URL` | Optional dev fallback | Required & distinct from `DATABASE_URL` | Required & distinct from `DATABASE_URL` |
| `DEMO_APPROVAL_TOOL_ENABLED` | `false` (opt-in `true` for HITL testing) | `false` | Must be `false` |
| `UVICORN_WORKERS` | `1` | `1` while ChromaDB runs embedded | `1` while ChromaDB runs embedded |

---

## 2. Infrastructure Prerequisites

1. **Compute & Storage (Recommended Staging/Production Minimums):**
   - **OS:** Linux host (Ubuntu 24.04 LTS / Debian 12+) with Docker Engine 26+ and Docker Compose v2.24+ (required for `!reset` port overrides in `docker-compose.prod.yml`).
   - **Memory / CPU:** 16 GB+ RAM and 4+ vCPUs recommended for multi-user load; for constrained 8 GB single-node evaluation hosts, base `docker-compose.yml` caps steady-state services at `2176 MiB` (+ `128m` for `reverse_proxy`).
   - **Disk:** Encrypted SSD storage (`LUKS`/cloud KMS volumes) with monitoring alerts at 75% utilization and dedicated offsite backup storage.
2. **Network & Firewall Rules:**
   - **Inbound public ports:** Allow TCP `80` (ACME challenge + immediate HTTPS redirect) and TCP `443` (HTTPS) to `reverse_proxy` only.
   - **Internal-only services:** Never expose `5432` (PostgreSQL), `6379` (Redis), `8000` (backend HTTP), or `3000` (frontend HTTP) on public interfaces. `docker-compose.prod.yml` resets `backend` and `frontend` host ports so only `reverse_proxy` binds `80`/`443`.
3. **DNS & TLS Certificate Prerequisites:**
   - Provision DNS `A` / `AAAA` records pointing your chosen domain to the reverse proxy's public IP before starting Caddy ACME issuance.
   - Never fabricate domains or commit TLS private keys/certificates to Git.
   - Option A (**Caddy ACME**): Set `NEXUS_DOMAIN` and `ACME_EMAIL` in root `.env`; Caddy stores certificates persistently in the `caddy_data` volume.
   - Option B (**Custom / Enterprise PKI Certificates**): Mount `fullchain.pem` and `privkey.pem` read-only into `reverse_proxy` (`/etc/caddy/certs/...`) and update the `tls` directive in `docker/proxy/Caddyfile`.
   - Option C (**External Nginx / Cloud ALB**): Use `docker/proxy/nginx.conf.example` as reference; ensure `proxy_buffering off` (required for SSE `/api/v1/chat` streaming), long read timeouts (`300s`), `Upgrade`/`Connection` WebSocket headers, `Host $host` preservation, and `X-Forwarded-For` / `X-Forwarded-Proto`.

---

## 3. Pre-Deployment Configuration Checklist

### Root `.env` (Docker Compose)
- [ ] `POSTGRES_USER`, `POSTGRES_PASSWORD` (high-entropy), and `POSTGRES_PASSWORD_URL_ENCODED` (all reserved URL characters percent-encoded).
- [ ] `BI_READONLY_USER=nexus_readonly`, `BI_READONLY_PASSWORD` (distinct from `POSTGRES_PASSWORD`), and `BI_READONLY_PASSWORD_URL_ENCODED`.
- [ ] `NEXUS_DOMAIN=<your-domain>` and `ACME_EMAIL=<ops-email>`.
- [ ] `NEXT_PUBLIC_API_BASE_URL=https://<your-domain>/api/v1` (must be set **before** building `frontend`, because Next.js bakes `NEXT_PUBLIC_*` at image build time).
- [ ] `ENABLE_HSTS=true` and `RATE_LIMIT_TRUSTED_PROXIES=["172.16.0.0/12"]` (or exact proxy subnet/IP; never `0.0.0.0/0`).
- [ ] `UVICORN_WORKERS=1`, `RATE_LIMIT_BACKEND=redis`, `RATE_LIMIT_FAIL_MODE=closed`, `DEMO_APPROVAL_TOOL_ENABLED=false`.

### `backend/.env` (FastAPI)
- [ ] `APP_ENV=production` (or `staging`) and `DEBUG=false`.
- [ ] `JWT_SECRET_KEY` generated cleanly (`python -c "import secrets; print(secrets.token_urlsafe(64))"`), `>= 32` characters, no placeholder strings, `JWT_ALGORITHM=HS256`.
- [ ] `ALLOWED_HOSTS=["<your-domain>","127.0.0.1"]` — `"127.0.0.1"` is required so the container's internal `HEALTHCHECK` (`http://127.0.0.1:8000/api/v1/ready`) passes `TrustedHostMiddleware`.
- [ ] `BACKEND_CORS_ORIGINS=["https://<your-domain>"]` (no `*` wildcards).
- [ ] `GEMINI_API_KEY` set to a valid production key.
- [ ] `RATE_LIMIT_BACKEND=redis` and `RATE_LIMIT_FAIL_MODE=closed` (required so distributed rate limiting AND Redis JWT revocation fail closed on outage instead of returning `503` unconditionally via `FailClosedTokenRevocationStore`).
- [ ] Connection pool budget stays within PostgreSQL `max_connections`: default `15` (primary) + `7` (BI read-only) + `5` (LangGraph checkpointer) = `27` worst-case connections per worker.

---

## 4. Database, BI Role, & Redis Setup

1. **PostgreSQL (`postgres:17-alpine`):**
   - `docker/postgres/01-init-bi-readonly.sh` initializes `BI_READONLY_USER` on fresh database bootstrap with `default_transaction_read_only = on`, `statement_timeout = 10000ms`, `NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, and zero default privileges.
   - `migrate` runs `python -m app.database.bi_role --if-configured` idempotently on every deploy to enforce `SELECT`-only grants strictly on `customers`, `products`, `orders`, and `order_items` (zero access to `users`, `approval_requests`, `conversations`, `documents`, `user_memories`, or checkpoint tables).
2. **Redis (`redis:7.4.2-alpine`):**
   - Configured with `--appendonly yes --save 60 1 --maxmemory 128mb --maxmemory-policy noeviction` so JWT revocations and account lockouts are never silently evicted.
   - For multi-host or managed Redis outside the internal Compose bridge, require Redis ACL authentication and TLS (`rediss://...`).

---

## 5. Deployment Procedure (Zero-Volume-Loss)

1. **Pre-Deployment Backup (Mandatory):**
   ```powershell
   .\scripts\backup-postgres.ps1
   ```
   Confirm `pg_restore --list` verification succeeded and copy the `.dump` file (plus snapshots of `nexus_chroma` and `nexus_redisdata` if applicable) to encrypted offsite storage.
2. **Validate Merged Production Compose Configuration:**
   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.prod.yml config --quiet
   ```
3. **Pull Base Images & Build Application Images (Matching `NEXT_PUBLIC_API_BASE_URL`):**
   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.prod.yml build backend frontend
   ```
4. **Apply Migrations & Provision BI Read-Only Role:**
   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d postgres redis
   docker compose -f docker-compose.yml -f docker-compose.prod.yml run --rm migrate
   ```
5. **Deploy Services & Wait for Health Checks:**
   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --wait
   ```
   Never run `docker compose down -v`.

---

## 6. Post-Deployment Verification & Security Checks

1. **Container & Port Exposure Audit:**
   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.prod.yml ps -a
   ```
   Confirm `postgres`, `redis`, `backend`, `frontend`, and `reverse_proxy` are healthy (`migrate` exited `0`) and **only** `reverse_proxy` binds host ports `80` and `443`.
2. **Readiness & Liveness (Internal / Edge):**
   - `GET https://<your-domain>/api/v1/ready` returns `HTTP 200` with `{"status":"ready","checks":{"database":{"status":"ready"},"redis":{"status":"ready"}}}`.
   - `GET https://<your-domain>/api/v1/health` and `GET https://<your-domain>/` return `HTTP 200`.
3. **Production Hardening Spot Checks:**
   - HTTP `http://<your-domain>/` redirects cleanly (`301`/`308`) to `https://<your-domain>/`.
   - HTTPS response headers include `Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Cache-Control: no-store` on `/api/v1/auth/*` and authenticated responses.
   - `GET https://<your-domain>/docs` and `/redoc` return `404` when `APP_ENV=production|staging`.
   - Requests with an unrecognized `Host` header are rejected (`400` / edge drop).
   - `POST /api/v1/auth/logout` revokes the token and subsequent `GET /api/v1/auth/me` with that token returns `401`.

---

## 7. Rollback & Disaster Recovery Procedures

### Application Rollback
1. Stop only application containers (`docker compose -f docker-compose.yml -f docker-compose.prod.yml stop backend frontend reverse_proxy`). Never delete volumes (`nexus_pgdata`, `nexus_chroma`, `nexus_redisdata`).
2. Check out the prior known-good Git commit / image tag (`git checkout <tag>` or retag previous `nexus-ai-backend` / `nexus-ai-frontend` digest).
3. If an Alembic migration must be reverted cleanly, verify compatibility and run `alembic downgrade <target_rev>` before starting older `backend` code—or restore the pre-deployment PostgreSQL backup using Section 7.2.
4. Start containers cleanly (`docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --wait`) and re-run Section 6 verification.

### Database Backup Restore
See [backup-and-restore.md](backup-and-restore.md) for full details:
1. Always validate the archive first (`.\scripts\backup-postgres.ps1 -VerifyOnlyPath <file>.dump`) and test restoring into an isolated database (`nexus_ai_restore_test`).
2. Quiesce `backend`, take a safety snapshot of current DB state, restore into `nexus_ai` using `.\scripts\restore-postgres.ps1 -BackupFile <file> -TargetDatabase nexus_ai -ConfirmTarget nexus_ai -AllowPrimaryRestore`.
3. Re-run `docker compose run --rm migrate` to reconcile `alembic_version` and `nexus_readonly` grants (single-database `pg_dump -Fc` does not include cluster-global `CREATE ROLE` definitions).
4. Restart `backend` and verify `/api/v1/ready`.

---

## 8. Incident Response Quick Reference
- **Suspected JWT Signing Key Compromise:** Rotate `JWT_SECRET_KEY` in `backend/.env` immediately (all active tokens become invalid on restart), inspect auth logs by `X-Request-ID`, and restart `backend`.
- **Individual Account Token Compromise:** Call `POST /api/v1/auth/logout` (revokes current `jti` until `exp`) or reset user credentials/disable account in DB and flush active sessions.
- **Redis Outage (`HTTP 503` on auth/rate-limited routes):** Expected fail-closed behavior (`RATE_LIMIT_FAIL_MODE=closed`). Check `docker compose logs redis`, `redis_data` disk free space, and `redis-cli ping`; do **not** flip `RATE_LIMIT_FAIL_MODE=open` in production.
- **PostgreSQL BI Exposure Concern:** Verify `BI_READONLY_DATABASE_URL` uses `nexus_readonly` and re-run `python -m app.database.bi_role --if-configured` + `test_bi_readonly_security.py`.
