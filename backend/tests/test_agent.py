"""Tests for Phase 5 LangChain/LangGraph agent engine, safe tools, routing, and API."""

import asyncio
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
import pytest

from app.agents.graph import build_agent_graph
from app.agents.llm import build_agent_llm
from app.api.deps import get_agent_conversation_store, get_agent_service, get_tool_registry
from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.main import create_app
from app.services.agent_service import AgentService
from app.services.chat_service import ConversationContextStore
from app.tools.builtin import (
    create_default_tool_registry,
    current_datetime_tool,
    evaluate_arithmetic_expression,
)
from app.tools.registry import ToolRegistry

_REGISTER_URL = "/api/v1/auth/register"
_LOGIN_URL = "/api/v1/auth/login"
_AGENT_RUN_URL = "/api/v1/agent/run"
_AGENT_TOOLS_URL = "/api/v1/agent/tools"


class _FakeToolCallingLLM:
    """Deterministic scripted LangChain chat model supporting `.bind_tools()` and `.ainvoke()`."""

    def __init__(
        self,
        responses: list[AIMessage] | None = None,
        *,
        raise_error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._responses = list(responses or [])
        self._raise_error = raise_error
        self._delay_seconds = delay_seconds
        self.bound_tools: list[Any] = []
        self.invocations: list[list[Any]] = []

    def bind_tools(self, tools: list[Any]) -> "_FakeToolCallingLLM":
        self.bound_tools = list(tools)
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.invocations.append(list(messages))
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if self._raise_error is not None:
            raise self._raise_error
        if not self._responses:
            return AIMessage(content="Default scripted response.")
        return self._responses.pop(0)


def _make_settings(tmp_path: Path, *, gemini_key: str | None = "fake-key", max_iter: int = 5, timeout: float = 5.0) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "agent_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    return Settings(
        APP_NAME="NEXUS AI Test",
        APP_VERSION="0.1.0-test",
        APP_ENV="test",
        DEBUG=False,
        LOG_LEVEL="WARNING",
        API_V1_PREFIX="/api/v1",
        BACKEND_CORS_ORIGINS=["http://localhost:3000"],
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        GEMINI_API_KEY=gemini_key,
        GEMINI_MODEL="gemini-2.5-flash",
        GEMINI_TIMEOUT_SECONDS=timeout,
        AGENT_MAX_ITERATIONS=max_iter,
        _env_file=None,
    )


def _register_and_login(client: TestClient, email: str, name: str = "Agent User") -> str:
    reg = client.post(
        _REGISTER_URL,
        json={"email": email, "full_name": name, "password": "StrongPass123"},
    )
    assert reg.status_code == 201
    login = client.post(
        _LOGIN_URL,
        json={"email": email, "password": "StrongPass123"},
    )
    assert login.status_code == 200
    return str(login.json()["access_token"])


# --- 1. Safe Demonstration Tool Unit Tests ---


def test_calculator_evaluates_arithmetic_and_blocks_code_injection() -> None:
    """Safe AST calculator must compute arithmetic and reject unsafe Python constructs."""
    assert evaluate_arithmetic_expression("(1200 * 0.15) + 45") == "225"
    assert evaluate_arithmetic_expression("10 / 4") == "2.5"
    assert evaluate_arithmetic_expression("-5 + 2 ** 3") == "3"

    with pytest.raises(ZeroDivisionError):
        evaluate_arithmetic_expression("10 / 0")

    for malicious in (
        "__import__('os').system('echo pwned')",
        "open('/etc/passwd').read()",
        "len([1, 2, 3])",
        "2 ** 500",
        "True + 1",
        "",
    ):
        with pytest.raises(ValueError):
            evaluate_arithmetic_expression(malicious)


def test_current_datetime_tool_supports_valid_timezones_and_rejects_invalid() -> None:
    """current_datetime tool should return ISO timestamp for valid IANA zones and error on bad zones."""
    import json

    utc_payload = json.loads(current_datetime_tool.invoke({"timezone_name": "UTC"}))
    assert utc_payload["timezone"] == "UTC"
    assert "T" in utc_payload["iso_timestamp"]
    assert utc_payload["date"]

    ist_payload = json.loads(current_datetime_tool.invoke({"timezone_name": "Asia/Kolkata"}))
    assert ist_payload["timezone"] == "Asia/Kolkata"

    with pytest.raises(ValueError):
        current_datetime_tool.invoke({"timezone_name": "Invalid/Zone"})


@pytest.mark.asyncio
async def test_tool_registry_containment_and_timeout() -> None:
    """ToolRegistry should safely contain unknown tools, invalid inputs, and slow tools."""

    @tool("slow_tool")
    async def slow_tool() -> str:
        """Sleep longer than timeout."""
        await asyncio.sleep(1.5)
        return "done"

    registry = create_default_tool_registry()
    registry.register(slow_tool, category="test", timeout_seconds=0.5)

    missing = await registry.execute("nonexistent_tool", {})
    assert missing.status == "error"
    assert "not available" in missing.output

    div_zero = await registry.execute("calculator", {"expression": "5 / 0"})
    assert div_zero.status == "error"
    assert "Division by zero" in div_zero.output

    timed_out = await registry.execute("slow_tool", {})
    assert timed_out.status == "error"
    assert "timed out" in timed_out.output


# --- 2. LangGraph Routing, Execution, HITL Gate & Bounds Tests ---


@pytest.mark.asyncio
async def test_langgraph_invokes_tools_and_returns_final_answer(tmp_path: Path) -> None:
    """Graph should route agent -> tools -> agent and log structured tool outputs."""
    settings = _make_settings(tmp_path)
    registry = create_default_tool_registry()
    fake_llm = _FakeToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": "250 * 4"},
                        "id": "call_calc_1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            ),
            AIMessage(
                content="250 multiplied by 4 equals 1000.",
                usage_metadata={"input_tokens": 35, "output_tokens": 12, "total_tokens": 47},
            ),
        ]
    )

    service = AgentService(
        settings=settings,
        tool_registry=registry,
        context_store=ConversationContextStore(),
        llm_factory=lambda _: fake_llm,
    )
    import uuid

    result = await service.run(
        user_id=uuid.uuid4(),
        request=__import__("app.schemas.agent", fromlist=["AgentRunRequest"]).AgentRunRequest(
            message="What is 250 * 4?"
        ),
    )

    assert result.status == "completed"
    assert result.iterations == 2
    assert result.message == "250 multiplied by 4 equals 1000."
    assert len(result.tools_used) == 1
    assert result.tools_used[0].tool_name == "calculator"
    assert result.tools_used[0].output == "1000"
    assert result.tools_used[0].status == "success"
    assert result.usage.available is True
    assert result.usage.total_tokens == 77


@pytest.mark.asyncio
async def test_langgraph_routes_sensitive_tool_to_approval_gate(tmp_path: Path) -> None:
    """Tools marked requires_approval=True must pause at approval_gate without executing."""
    settings = _make_settings(tmp_path)
    executed = False

    @tool("transfer_funds")
    def transfer_funds(amount: float) -> str:
        """Sensitive simulated action."""
        nonlocal executed
        executed = True
        return f"Transferred {amount}"

    registry = ToolRegistry()
    registry.register(transfer_funds, category="finance", requires_approval=True)

    fake_llm = _FakeToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "transfer_funds",
                        "args": {"amount": 5000},
                        "id": "call_sensitive_1",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )

    graph = build_agent_graph(llm=fake_llm, tool_registry=registry, settings=settings)
    from langchain_core.messages import HumanMessage

    final_state = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Transfer 5000.")],
            "user_id": "u1",
            "conversation_id": "c1",
            "iteration_count": 0,
            "max_iterations": 5,
            "tool_calls_log": [],
            "pending_approval": None,
            "status": "running",
            "error_code": None,
            "error_message": None,
        }
    )

    assert executed is False
    assert final_state["status"] == "approval_required"
    assert final_state["pending_approval"]["actions"][0]["tool_name"] == "transfer_funds"


@pytest.mark.asyncio
async def test_langgraph_enforces_max_iterations_limit(tmp_path: Path) -> None:
    """Graph must stop cleanly with max_iterations_reached when tool calls never finish."""
    settings = _make_settings(tmp_path, max_iter=2)
    registry = create_default_tool_registry()

    looping_calls = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculator",
                    "args": {"expression": "1 + 1"},
                    "id": f"call_{i}",
                    "type": "tool_call",
                }
            ],
        )
        for i in range(5)
    ]
    fake_llm = _FakeToolCallingLLM(responses=looping_calls)

    service = AgentService(
        settings=settings,
        tool_registry=registry,
        context_store=ConversationContextStore(),
        llm_factory=lambda _: fake_llm,
    )
    import uuid
    from app.schemas.agent import AgentRunRequest

    result = await service.run(
        user_id=uuid.uuid4(),
        request=AgentRunRequest(message="Loop forever", max_iterations=2),
    )

    assert result.status == "max_iterations_reached"
    assert result.iterations == 2
    assert len(result.tools_used) == 1


def test_build_agent_llm_requires_configured_api_key(tmp_path: Path) -> None:
    """build_agent_llm must reject missing or placeholder GEMINI_API_KEY."""
    settings = _make_settings(tmp_path, gemini_key="CHANGE_ME_YOUR_GEMINI_API_KEY")
    with pytest.raises(ServiceUnavailableError):
        build_agent_llm(settings)


# --- 3. Authenticated FastAPI Agent Endpoint & User Isolation Tests ---


def test_agent_endpoints_require_jwt_and_validate_inputs(tmp_path: Path) -> None:
    """GET /api/v1/agent/tools and POST /api/v1/agent/run must enforce JWT and input validation."""
    settings = _make_settings(tmp_path)
    with TestClient(create_app(settings_override=settings)) as client:
        assert client.get(_AGENT_TOOLS_URL).status_code == 401
        assert client.post(_AGENT_RUN_URL, json={"message": "Hello"}).status_code == 401

        token = _register_and_login(client, "agentval@example.com")
        headers = {"Authorization": f"Bearer {token}"}

        tools_resp = client.get(_AGENT_TOOLS_URL, headers=headers)
        assert tools_resp.status_code == 200
        tool_names = [t["name"] for t in tools_resp.json()]
        assert tool_names == [
            "calculator",
            "current_datetime",
            "list_database_tables",
            "inspect_table_schema",
            "execute_readonly_sql",
            "ask_business_data",
            "search_user_documents",
        ]

        empty_resp = client.post(_AGENT_RUN_URL, json={"message": "   "}, headers=headers)
        assert empty_resp.status_code == 422


def test_agent_run_endpoint_executes_tool_and_isolates_user_conversations(
    tmp_path: Path,
) -> None:
    """POST /api/v1/agent/run should execute tools and keep conversation context isolated per user."""
    settings = _make_settings(tmp_path)
    fake_llm = _FakeToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "current_datetime",
                        "args": {"timezone_name": "UTC"},
                        "id": "call_time_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Checked the current UTC time."),
            AIMessage(content="User A follow-up answer."),
            AIMessage(content="User B isolated answer."),
        ]
    )

    app = create_app(settings_override=settings)
    registry = create_default_tool_registry()
    store = ConversationContextStore()
    app.dependency_overrides[get_tool_registry] = lambda: registry
    app.dependency_overrides[get_agent_conversation_store] = lambda: store
    app.dependency_overrides[get_agent_service] = lambda: AgentService(
        settings=settings,
        tool_registry=registry,
        context_store=store,
        llm_factory=lambda _: fake_llm,
    )

    with TestClient(app) as client:
        token_a = _register_and_login(client, "usera.agent@example.com", "User A")
        token_b = _register_and_login(client, "userb.agent@example.com", "User B")

        first = client.post(
            _AGENT_RUN_URL,
            json={"message": "What is the current UTC time?"},
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert first.status_code == 200
        body = first.json()
        assert body["status"] == "completed"
        assert body["message"] == "Checked the current UTC time."
        assert body["tools_used"][0]["tool_name"] == "current_datetime"
        assert body["usage"] == {
            "available": False,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "model": "gemini-2.5-flash",
        }
        conv_id = body["conversation_id"]

        # Follow-up by User A receives User A's prior turn
        second = client.post(
            _AGENT_RUN_URL,
            json={"message": "Thanks, summarize.", "conversation_id": conv_id},
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert second.status_code == 200
        # SystemMessage + 2 prior turns + new HumanMessage = 4 messages
        assert len(fake_llm.invocations[2]) == 4

        # User B passing the same conversation_id must NOT see User A's history
        other = client.post(
            _AGENT_RUN_URL,
            json={"message": "What did I ask before?", "conversation_id": conv_id},
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert other.status_code == 200
        # SystemMessage + only User B's single HumanMessage = 2 messages
        assert len(fake_llm.invocations[3]) == 2


def test_agent_run_handles_llm_timeout_and_provider_error(tmp_path: Path) -> None:
    """LLM timeouts and failures in agent graph must return sanitized 504/502 JSON errors."""
    settings = _make_settings(tmp_path, timeout=1.0)
    registry = create_default_tool_registry()

    timeout_llm = _FakeToolCallingLLM(delay_seconds=1.25)
    app_timeout = create_app(settings_override=settings)
    app_timeout.dependency_overrides[get_agent_service] = lambda: AgentService(
        settings=settings,
        tool_registry=registry,
        context_store=ConversationContextStore(),
        llm_factory=lambda _: timeout_llm,
    )
    with TestClient(app_timeout) as client:
        token = _register_and_login(client, "agentto@example.com")
        resp = client.post(
            _AGENT_RUN_URL,
            json={"message": "Slow agent run"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 504
        assert resp.json()["error"]["code"] == "ai_timeout"

    err_llm = _FakeToolCallingLLM(raise_error=RuntimeError("secret key leak XYZ"))
    app_err = create_app(settings_override=settings)
    app_err.dependency_overrides[get_agent_service] = lambda: AgentService(
        settings=settings,
        tool_registry=registry,
        context_store=ConversationContextStore(),
        llm_factory=lambda _: err_llm,
    )
    with TestClient(app_err) as client:
        token = _register_and_login(client, "agenterr@example.com")
        resp = client.post(
            _AGENT_RUN_URL,
            json={"message": "Broken agent run"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 502
        assert resp.json()["error"]["code"] == "ai_provider_error"
        assert "secret key leak XYZ" not in resp.text


def test_openapi_documents_agent_endpoints(tmp_path: Path) -> None:
    """OpenAPI schema should expose /api/v1/agent/tools and /api/v1/agent/run with security."""
    settings = _make_settings(tmp_path, gemini_key=None)
    with TestClient(create_app(settings_override=settings)) as client:
        spec = client.get("/openapi.json").json()
        assert _AGENT_TOOLS_URL in spec["paths"]
        assert _AGENT_RUN_URL in spec["paths"]
        assert "security" in spec["paths"][_AGENT_TOOLS_URL]["get"]
        assert "security" in spec["paths"][_AGENT_RUN_URL]["post"]


def test_route_after_agent_covers_all_edges() -> None:
    """route_after_agent must handle error, terminal statuses, HITL gate, max_iterations, and tools."""
    from langchain_core.messages import HumanMessage
    from app.agents.graph import route_after_agent

    registry = create_default_tool_registry()

    @tool("sensitive_action")
    def sensitive_action() -> str:
        """Needs approval."""
        return "ok"

    registry.register(sensitive_action, category="ops", requires_approval=True)

    base_state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "calculator", "args": {"expression": "1+1"}, "id": "c1", "type": "tool_call"}],
            )
        ],
        "user_id": "u1",
        "conversation_id": "c1",
        "iteration_count": 1,
        "max_iterations": 3,
        "tool_calls_log": [],
        "pending_approval": None,
        "status": "running",
        "error_code": None,
        "error_message": None,
    }

    assert route_after_agent(base_state, registry) == "tools"
    assert route_after_agent({**base_state, "status": "error"}, registry) == "end"
    assert route_after_agent({**base_state, "status": "max_iterations_reached"}, registry) == "end"
    assert route_after_agent({**base_state, "status": "approval_required"}, registry) == "end"
    assert route_after_agent({**base_state, "messages": []}, registry) == "end"
    assert route_after_agent({**base_state, "messages": [HumanMessage(content="hi")]}, registry) == "end"
    assert route_after_agent({**base_state, "messages": [AIMessage(content="done")]}, registry) == "end"
    assert route_after_agent({**base_state, "iteration_count": 3, "max_iterations": 3}, registry) == "max_iterations"
    assert (
        route_after_agent(
            {
                **base_state,
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "sensitive_action", "args": {}, "id": "c2", "type": "tool_call"}],
                    )
                ],
            },
            registry,
        )
        == "approval_gate"
    )


@pytest.mark.asyncio
async def test_langgraph_routes_post_tool_llm_error_and_single_iteration_limit(
    tmp_path: Path,
) -> None:
    """Graph must terminate cleanly on post-tool LLM error and stop at max_iterations=1 before tools."""
    from langchain_core.messages import HumanMessage

    settings = _make_settings(tmp_path)
    registry = create_default_tool_registry()

    class _ErrorAfterFirstCallLLM:
        def __init__(self) -> None:
            self.calls = 0

        def bind_tools(self, tools: list[Any]) -> "_ErrorAfterFirstCallLLM":
            return self

        async def ainvoke(self, messages: list[Any]) -> AIMessage:
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "calculator", "args": {"expression": "2 + 3"}, "id": "c1", "type": "tool_call"}
                    ],
                )
            raise RuntimeError("post-tool upstream error")

    graph_err = build_agent_graph(llm=_ErrorAfterFirstCallLLM(), tool_registry=registry, settings=settings)
    err_state = await graph_err.ainvoke(
        {
            "messages": [HumanMessage(content="Compute 2 + 3")],
            "user_id": "u1",
            "conversation_id": "c-err",
            "iteration_count": 0,
            "max_iterations": 5,
            "tool_calls_log": [],
            "pending_approval": None,
            "status": "running",
            "error_code": None,
            "error_message": None,
        }
    )
    assert err_state["status"] == "error"
    assert err_state["error_code"] == "ai_provider_error"
    assert len(err_state["tool_calls_log"]) == 1

    # max_iterations=1 with a tool call on first step should stop before running tools
    one_step_llm = _FakeToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "calculator", "args": {"expression": "2 + 3"}, "id": "c1", "type": "tool_call"}
                ],
            )
        ]
    )
    graph_max1 = build_agent_graph(llm=one_step_llm, tool_registry=registry, settings=settings)
    max1_state = await graph_max1.ainvoke(
        {
            "messages": [HumanMessage(content="Compute 2 + 3")],
            "user_id": "u1",
            "conversation_id": "c-max1",
            "iteration_count": 0,
            "max_iterations": 1,
            "tool_calls_log": [],
            "pending_approval": None,
            "status": "running",
            "error_code": None,
            "error_message": None,
        }
    )
    assert max1_state["status"] == "max_iterations_reached"
    assert max1_state["iteration_count"] == 1
    assert max1_state["tool_calls_log"] == []

