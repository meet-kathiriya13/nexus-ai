# NEXUS AI — Phase 9: Human Approval & Persistent Memory Architecture

## Overview

Phase 9 adds durable PostgreSQL-backed conversation history, LangGraph checkpoint persistence (`langgraph-checkpoint-postgres`), Human-in-the-Loop (HITL) approval governance, and user-isolated durable long-term memory.

## 1. Persistent Conversation History

- **Tables:** `conversations` and `conversation_messages` (Alembic revision `0003_create_phase9_approval_and_memory`).
- **User Isolation:** Every query, message append, pagination slice, and deletion filters strictly by `user_id == current_user.id`. Cross-user lookups return `404 Not Found` so resource existence is never leaked.
- **Summaries:** Once `message_count >= CONVERSATION_SUMMARY_AFTER_MESSAGES`, `ConversationService` maintains a bounded `summary` field injected alongside recent context.
- **Deletion:** `DELETE /api/v1/conversations/{conversation_id}` deletes the conversation row (cascading messages and approval requests) and purges the corresponding LangGraph checkpoint thread.

## 2. LangGraph Persistent Checkpointing

- **Thread Scoping:** Every LangGraph thread uses deterministic user-and-conversation isolation:
  `user:{user_id}:conv:{conversation_id}`.
- **PostgreSQL Backend:** Uses `PostgresSaver` (`langgraph-checkpoint-postgres==3.2.1`) over `psycopg_pool.ConnectionPool` wrapped in `asyncio.to_thread` (`ThreadSafePostgresSaver`), ensuring compatibility across Linux and Windows (`ProactorEventLoop`). Tables are initialized idempotently via `saver.setup()`.
- **SQLite Test Backend:** Automated `pytest` suites run against isolated SQLite databases migrated via Alembic using `SQLAlchemyCheckpointSaver` backed by `agent_checkpoints` and `agent_checkpoint_writes`.
- **Pause & Resume:** When `approval_gate_node` encounters any tool marked `requires_approval=True` and a checkpointer is attached, it pauses via `langgraph.types.interrupt({"actions": ...})` and later resumes cleanly via `Command(resume={"decisions": ...})` across requests and server restarts.

## 3. Human-in-the-Loop Approval Governance

- **Tables:** `approval_requests` and `approval_audit_events`.
- **No Pre-Approval Execution:** Sensitive tools are intercepted in `approval_gate_node` before entering `tools_node`.
- **Action Fingerprinting:** Each `ApprovalRequest` stores a canonical SHA-256 `action_fingerprint` computed over `(user_id, conversation_id, tool_name, server_id, proposed_arguments)`. Before execution on approval, the fingerprint is recomputed and verified; any mismatch aborts execution with `409 Conflict` and logs a `tamper_detected` audit event.
- **Atomic State Transitions & Single Execution:**
  `ApprovalService.decide_approval` uses an atomic conditional SQL `UPDATE ... WHERE id = :id AND user_id = :uid AND approval_status = 'pending' AND execution_status = 'not_executed'` followed by `execution_status = 'executing' -> 'executed' | 'failed'`. Duplicate approvals, concurrent races, post-decision changes, and expired approvals (`expires_at <= now`) fail with `409 Conflict`.
- **Multi-Tool Turn Batches:** If a single LLM turn requests multiple sensitive actions, each creates an `ApprovalRequest` sharing a `turn_batch_id`. Decisions execute/reject individually, and the paused LangGraph checkpoint resumes automatically as soon as every item in the batch reaches a terminal state (`executed`, `failed`, or `skipped`).
- **Audit Events:** Every lifecycle transition records an immutable `ApprovalAuditEvent` (`requested`, `approved`, `rejected`, `expired`, `executed`, `execution_failed`, `tamper_detected`).

## 4. Long-Term User Memory

- **Table:** `user_memories`, strictly separate from Phase 7 RAG document chunks (ChromaDB) and `documents` metadata.
- **Allowed Categories:** `preference`, `project_context`, `workflow_preference`.
- **Secret & PII Screening:** `MemoryService` blocks API keys (`AIza...`, `sk-...`, `ghp_...`), JWTs, `Bearer` tokens, credentialed database URIs, password/secret assignments, SSNs, and payment card numbers before persistence.
- **Retention & Injection:** Enforces `LONG_TERM_MEMORY_MAX_ITEMS` per user and injects up to `LONG_TERM_MEMORY_RETRIEVAL_LIMIT` relevance-ranked memories belonging strictly to `current_user.id` into the agent system prompt.

## 5. Authenticated Endpoints (`/api/v1`)

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v1/conversations` | List user conversations (paginated) |
| `POST` | `/api/v1/conversations` | Create a persistent conversation |
| `GET` | `/api/v1/conversations/{id}` | Get conversation + paginated messages |
| `DELETE` | `/api/v1/conversations/{id}` | Delete conversation, messages, approvals & checkpoint thread |
| `GET` | `/api/v1/approvals` | List user approval requests (supports `status`, `conversation_id`) |
| `GET` | `/api/v1/approvals/{id}` | Get approval detail + immutable audit trail |
| `POST` | `/api/v1/approvals/{id}/approve` | Approve & execute action once; resume agent when batch is ready |
| `POST` | `/api/v1/approvals/{id}/reject` | Reject action & resume agent when batch is ready |
| `GET` | `/api/v1/memory` | List user's durable long-term memories |
| `POST` | `/api/v1/memory` | Store/update approved preference or project context |
| `DELETE` | `/api/v1/memory/{id}` | Delete a user-owned memory entry |
