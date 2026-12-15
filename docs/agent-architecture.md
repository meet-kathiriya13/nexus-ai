# NEXUS AI — LangChain & LangGraph Agent Architecture (Phase 5)

This document describes the modular autonomous agent engine introduced in Phase 5, how it integrates with FastAPI and Google Gemini 2.5 Flash, and how to safely add new tools in future phases.

---

## 1. Architecture Overview

The agent subsystem is split into cleanly separated layers so orchestration, tools, LLM configuration, and HTTP transport remain independent and testable:

| Module | Responsibility |
| --- | --- |
| `backend/app/agents/state.py` | `AgentState` TypedDict tracking `messages`, `user_id`, `conversation_id`, `iteration_count`, `max_iterations`, `tool_calls_log`, `pending_approval`, `status`, and sanitized error fields. |
| `backend/app/agents/llm.py` | `build_agent_llm()` constructs `ChatGoogleGenerativeAI` from `Settings` (`GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_TEMPERATURE`, `GEMINI_MAX_OUTPUT_TOKENS`, `GEMINI_TIMEOUT_SECONDS`) using `is_gemini_configured()` to fail fast if credentials are missing. |
| `backend/app/agents/graph.py` | `build_agent_graph()` compiles a LangGraph `StateGraph(AgentState)` with `agent`, `tools`, `approval_gate`, `max_iterations` nodes and conditional routing via `route_after_agent()`. |
| `backend/app/tools/registry.py` | `ToolRegistry` manages `BaseTool` registration, `ToolMetadata` (`category`, `requires_approval`, `timeout_seconds`), and bounded, exception-safe async execution. |
| `backend/app/tools/builtin.py` | Safe demonstration tools (`calculator` via strict AST evaluation, `current_datetime` via `datetime`/`zoneinfo`) and `create_default_tool_registry()`. |
| `backend/app/services/agent_service.py` | `AgentService` wires `Settings`, `ToolRegistry`, user-isolated `ConversationContextStore`, and the compiled LangGraph workflow, aggregating `TokenUsage` and audit traces. |
| `backend/app/api/v1/endpoints/agent.py` | JWT-protected endpoints `GET /api/v1/agent/tools` and `POST /api/v1/agent/run`. |

---

## 2. LangGraph Workflow

```mermaid
flowchart TD
    Start(["START"]) --> Agent["agent_node (Gemini + Bound Tools)"]
    Agent --> Router{"route_after_agent"}
    Router -->|"No tool_calls / error"| EndNode(["END"])
    Router -->|"Tool requires_approval=True"| Approval["approval_gate_node (HITL Pause)"]
    Router -->|"iteration_count >= max_iterations"| MaxIter["max_iterations_node"]
    Router -->|"Safe tool_calls within budget"| Tools["tools_node (ToolRegistry.execute)"]
    Tools --> Agent
    Approval --> EndNode
    MaxIter --> EndNode
```

### Execution & Safety Controls
- **No arbitrary code execution:** `calculator` parses arithmetic expressions with Python's `ast.parse(..., mode="eval")` and permits only whitelisted numeric literals and basic arithmetic AST nodes (bounded length, node count, exponent, and magnitude).
- **Per-turn and loop bounds:** `AGENT_MAX_ITERATIONS` bounds LLM reasoning loops; `_MAX_TOOL_CALLS_PER_TURN = 5` caps tool invocations per step.
- **Tool timeout & error containment:** `ToolRegistry.execute()` enforces `timeout_seconds` via `asyncio.wait_for` and converts invalid arguments, timeouts, or tool failures into structured `ToolMessage(status="error")` responses rather than crashing the workflow.
- **Human-in-the-Loop readiness:** Tools registered with `requires_approval=True` are intercepted by `route_after_agent` before execution and routed to `approval_gate_node`, returning `status="approval_required"` and `pending_approval` metadata for Phase 9 approval workflows.
- **User isolation:** `AgentService` scopes conversation history by `(user_id, conversation_id)` from the authenticated JWT user (`get_current_user`), preventing cross-user access even when identical `conversation_id` strings are supplied.

---

## 3. How to Add a New Tool

1. **Define a Pydantic input schema** in a dedicated module under `backend/app/tools/` (for example, `backend/app/tools/bi_tools.py`):
   ```python
   from langchain_core.tools import tool
   from pydantic import BaseModel, Field

   class MyToolInput(BaseModel):
       query: str = Field(min_length=1, max_length=500, description="Validated tool input.")

   @tool("my_tool", args_schema=MyToolInput)
   def my_tool(query: str) -> str:
       """Clear one-sentence description used by Gemini for tool selection."""
       return f"Processed: {query}"
   ```
2. **Register the tool in `ToolRegistry`** (in `create_default_tool_registry()` or a domain-specific registry builder):
   ```python
   registry.register(
       my_tool,
       category="business_intelligence",
       requires_approval=False,  # Set True for sensitive write/external actions
       timeout_seconds=10.0,
   )
   ```
3. **Add unit and graph tests** under `backend/tests/`:
   - Test valid inputs, invalid inputs, and boundary/security rejection directly against the tool function.
   - Test `ToolRegistry.execute()` error/timeout containment.
   - Test LangGraph routing and `POST /api/v1/agent/run` with a mocked LLM.

