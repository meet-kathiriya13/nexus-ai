# NEXUS AI — Model Context Protocol (MCP) Integration (Phase 8)

This document details the custom NEXUS AI MCP server, secure MCP client manager, transport model, trust boundaries, API surface, and LangGraph integration.

---

## 1. Architecture Overview

| Component | Module | Responsibility |
| --- | --- | --- |
| **NEXUS MCP Server** | `backend/app/mcp/server.py` | Official `FastMCP` server exposing 6 controlled tools, 2 safe resources, and 2 prompt templates by reusing existing BI, RAG, and utility services. |
| **Trust Policy & Validator** | `backend/app/mcp/policy.py` | Enforces `MCP_ALLOWED_SERVERS`, `MCP_APPROVED_EXTERNAL_SERVERS`, transport URL/command validation, secret non-forwarding, and `<external_mcp_result>` untrusted-data framing. |
| **MCP Client Manager** | `backend/app/mcp/client_manager.py` | Manages policy-checked MCP `ClientSession` lifecycles, tool/resource/prompt discovery, health checks, timeouts, and malformed-response protection. |
| **LangChain Tool Adapter** | `backend/app/mcp/langchain_adapter.py` | Converts MCP JSON Schema tool definitions into Pydantic-validated async LangChain `StructuredTool`s. |
| **MCP Management API** | `backend/app/api/v1/endpoints/mcp.py` | Authenticated endpoints for inspecting servers, tools, resources, prompts, and live server health. |

---

## 2. Transport Selection & Security Implications

- **In-Process Memory Transport (`in_memory` via `create_connected_server_and_client_session`):**
  - Used by the FastAPI backend to communicate with `nexus-business-mcp`.
  - **Why:** Full MCP JSON-RPC protocol semantics with sub-millisecond latency, zero extra open ports, no subprocess credential surface, and clean `ContextVar` propagation of the verified JWT user ID (`agent_user_id_ctx`) for user-scoped RAG searches.
- **Stdio Transport (`stdio`):**
  - Supported both by `python -m app.mcp.server` (running NEXUS AI as a standalone local MCP server) and for approved local external servers (e.g., `@modelcontextprotocol/server-github` when explicitly enabled and approved).
  - **Security:** Rejects shell metacharacters in `command`, passes an isolated `env` dictionary containing only allowlisted keys (`GITHUB_PERSONAL_ACCESS_TOKEN` for `"github"`), and never forwards `GEMINI_API_KEY`, `JWT_SECRET_KEY`, or database URLs.
- **Streamable HTTP Transport (`streamable_http`):**
  - Supported for approved external HTTP MCP servers.
  - **Security:** Enforces `https://` for remote hosts (permitting `http://` only for `localhost` / `127.0.0.1` / `::1`), blocks embedded URL credentials, and blocks link-local metadata IP ranges (`169.254.0.0/16`).

---

## 3. Exposed Tools, Resources, and Prompts (`nexus-business-mcp`)

**Tools:**
- `calculator` — Safe AST arithmetic evaluation.
- `current_datetime` — Standard library timezone-aware date/time lookup.
- `list_database_tables` — Allowlisted BI analytics table discovery.
- `inspect_table_schema` — Allowlisted BI column metadata inspection.
- `execute_readonly_sql` — Validated read-only `SELECT`/CTE SQL execution (`SQLValidator` + `SET TRANSACTION READ ONLY`).
- `search_user_documents` — User-isolated ChromaDB/Gemini RAG search (reads user ID strictly from `agent_user_id_ctx`, never from tool arguments).

**Resources:**
- `nexus://platform/info` — Non-sensitive service capabilities and safety limits.
- `nexus://analytics/schema` — Allowlisted BI table summaries only (excludes `users`, `alembic_version`, and user documents).

**Prompts:**
- `business_revenue_summary` — Structured BI analysis prompt template.
- `document_compliance_review` — Structured RAG compliance review prompt template.

---

## 4. Security & External Server Trust Model

1. **Explicit Allowlist + Approval Gate:** External servers must appear in **both** `MCP_ALLOWED_SERVERS` and `MCP_APPROVED_EXTERNAL_SERVERS` before discovery or tool execution is permitted.
2. **No Dynamic User-Added Servers:** Authenticated API endpoints are read/inspection only; end users cannot register or connect arbitrary external MCP URLs or commands at runtime.
3. **Credential Isolation:** User JWTs, `GEMINI_API_KEY`, and database URLs are never sent to external MCP servers.
4. **Untrusted Output Framing & Bounds:** All MCP outputs are truncated at `MCP_MAX_RESULT_CHARS`, and external MCP outputs are wrapped in `<external_mcp_result server="..." trusted="false">` delimiters.
5. **Preserved Local Tools:** All 7 local tools (`calculator`, `current_datetime`, 4 BI tools, `search_user_documents`) remain intact; approved external MCP tools are namespaced as `mcp__<server_id>__<tool_name>`.

---

## 5. Configuration Example (`backend/.env`)

```env
MCP_ENABLED=true
MCP_SERVER_NAME=nexus-business-mcp
MCP_INTERNAL_SERVER_ENABLED=true
MCP_TOOL_TIMEOUT_SECONDS=15
MCP_CONNECT_TIMEOUT_SECONDS=10
MCP_MAX_RESULT_CHARS=16000
MCP_ALLOWED_SERVERS=["nexus-business-mcp"]
MCP_APPROVED_EXTERNAL_SERVERS=[]
MCP_EXTERNAL_SERVERS_JSON=[]

# Optional GitHub MCP Server (requires explicit approval)
GITHUB_MCP_ENABLED=false
GITHUB_PERSONAL_ACCESS_TOKEN=
```

To enable and approve the external GitHub MCP server locally:
1. Set `GITHUB_MCP_ENABLED=true` and provide `GITHUB_PERSONAL_ACCESS_TOKEN`.
2. Add `"github"` to both `MCP_ALLOWED_SERVERS` and `MCP_APPROVED_EXTERNAL_SERVERS`.
3. Ensure Node.js (`npx`) is available for `@modelcontextprotocol/server-github`.

---

## 6. Authenticated MCP Endpoints

- `GET /api/v1/mcp/servers` — List configured MCP servers and their allowlist/approval states.
- `GET /api/v1/mcp/tools` — Discover permitted MCP tools (`?server_id=` optional).
- `GET /api/v1/mcp/resources` — Discover safe MCP resources (`?server_id=` optional).
- `GET /api/v1/mcp/prompts` — Discover MCP prompt templates (`?server_id=` optional).
- `GET /api/v1/mcp/servers/{server_id}/health` — Live health and capability count check.

---

## 7. Testing & Troubleshooting

- Automated tests in `backend/tests/test_mcp.py` verify the real `FastMCP` server over AnyIO memory transport and mocked external MCP servers without network calls.
- If an external server reports `"unapproved"` in `/api/v1/mcp/servers/{server_id}/health`, verify `server_id` is present in both `MCP_ALLOWED_SERVERS` and `MCP_APPROVED_EXTERNAL_SERVERS`.
- If a stdio external server reports `"unreachable"`, verify the target executable (e.g., `npx`) is installed on `PATH` and starts within `MCP_CONNECT_TIMEOUT_SECONDS`.

