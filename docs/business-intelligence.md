# NEXUS AI — Business Intelligence (BI) Architecture & Security (Phase 6)

This document explains how NEXUS AI safely answers natural-language business intelligence questions against PostgreSQL without exposing credentials or permitting destructive database operations.

---

## 1. Architecture Overview

| Component | Module | Responsibility |
| --- | --- | --- |
| **SQL AST Validator** | `backend/app/services/sql_validator.py` | Parses SQL into a PostgreSQL AST via `sqlglot`, allowing only single-statement `SELECT` / read-only `WITH` CTEs over allowlisted schemas and tables, blocking dangerous functions, and clamping `LIMIT`. |
| **Read-Only Analytics DB** | `backend/app/services/analytics_db_service.py` | Reuses the application SQLAlchemy `Engine` (or dedicated `BI_READONLY_DATABASE_URL` when configured), enforces `SET TRANSACTION READ ONLY`, `statement_timeout`, row limits, and schema discovery over permitted tables only. |
| **NL-to-SQL Orchestrator** | `backend/app/services/nl_to_sql_service.py` | Discovers only permitted schema metadata, prompts Gemini (`GeminiService`) to generate read-only PostgreSQL SQL, validates the generated SQL through `SQLValidator`, executes it read-only, and synthesizes a grounded answer. |
| **BI Agent Tools** | `backend/app/tools/bi_tools.py` | Registers `list_database_tables`, `inspect_table_schema`, `execute_readonly_sql`, and `ask_business_data` in the shared `ToolRegistry`. |

---

## 2. Multi-Layer SQL Safety Controls

NEXUS AI **never** relies solely on LLM prompt instructions for database safety:

1. **AST Statement Allowlist (`SQLValidator`):**
   - Permits only a single `SELECT`, `WITH ... SELECT`, or `UNION` of `SELECT` statements.
   - Rejects `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `CREATE`, `GRANT`, `REVOKE`, `COPY`, `INTO`, `LOCK`, `CALL`, and modifying CTEs (e.g., `WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d`).
2. **Multi-Statement Rejection:**
   - Tokenizes and parses SQL to reject embedded semicolons (`SELECT 1; DROP TABLE ...`).
3. **Table & Schema Allowlist + Hard-Blocked Tables:**
   - Blocks `pg_catalog`, `information_schema`, `pg_toast`, `pg_temp`, `pg_*`, `sqlite_*`, `users`, and `alembic_version` unconditionally.
   - Permits only tables explicitly configured in `BI_ALLOWED_TABLES` and schemas in `BI_ALLOWED_SCHEMAS`.
4. **Dangerous Function Blocking:**
   - Rejects `pg_sleep`, `pg_read_file`, `pg_ls_dir`, `pg_terminate_backend`, `dblink`, `lo_import`, `lo_export`, `set_config`, `current_setting`, and `pg_*` / `lo_*` functions.
5. **Database-Level Read-Only Transaction & Timeout:**
   - Every query runs inside `SET TRANSACTION READ ONLY` with `statement_timeout` set to `SQL_QUERY_TIMEOUT_SECONDS` and is always rolled back in `finally`.
   - Row count is strictly bounded by `SQL_QUERY_ROW_LIMIT` (default `100`).
6. **Least-Privilege Connection Support:**
   - `BI_READONLY_DATABASE_URL` is **mandatory in `staging` and `production`** and must point to a dedicated least-privilege PostgreSQL role (`nexus_readonly` with `LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT` and `GRANT SELECT` strictly on `customers`, `products`, `orders`, `order_items`).
   - Provision idempotently on existing databases via `python -m app.database.bi_role` (or `BI_READONLY_PASSWORD` in Docker Compose `migrate`).
   - In `development`/`test` only, if `BI_READONLY_DATABASE_URL` is omitted, `init_bi_database` logs a warning and falls back to `DATABASE_URL` while enforcing `SET TRANSACTION READ ONLY`. Production and staging never fall back to the primary read-write engine.

---

## 3. Registered BI Tools

| Tool Name | Purpose |
| --- | --- |
| `list_database_tables` | Lists permitted analytics tables and views from `BI_ALLOWED_TABLES`. |
| `inspect_table_schema` | Returns column names, SQL types, and nullability for a permitted table. |
| `execute_readonly_sql` | Validates and executes a read-only SQL `SELECT`/CTE query (with optional named parameters) and returns bounded JSON rows. |
| `ask_business_data` | End-to-end NL-to-SQL pipeline: discovers permitted schemas, generates SQL with Gemini, validates via `SQLValidator`, runs read-only, and explains the result. |

---

## 4. Example User Questions

Via `POST /api/v1/agent/run`:
- *"What business tables are available in the analytics database?"*
- *"Inspect the schema of the orders and customers tables."*
- *"What was our total revenue and order count by customer tier last quarter?"*
- *"Which top 5 products generated the highest revenue?"*

---

## 5. Configuring Permitted Analytics Tables

Configure the allowlist in `backend/.env` (JSON array or comma-separated):

```env
BI_ALLOWED_TABLES=["customers","products","orders","order_items"]
BI_ALLOWED_SCHEMAS=["public"]
SQL_QUERY_ROW_LIMIT=100
SQL_QUERY_TIMEOUT_SECONDS=10
# Optional dedicated read-only PostgreSQL role connection string:
# BI_READONLY_DATABASE_URL=postgresql+psycopg://nexus_readonly:PASSWORD@localhost:5432/nexus_ai
```

> **Note:** Sensitive internal tables (`users`, `alembic_version`, `pg_*`) remain blocked even if accidentally added to `BI_ALLOWED_TABLES`.

