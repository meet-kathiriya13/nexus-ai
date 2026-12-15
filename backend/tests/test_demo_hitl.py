"""Tests for opt-in simulation-only HITL demo approval tool."""

import json
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi import Depends
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api.deps import (
    get_agent_service,
    get_approval_service,
    get_checkpointer,
    get_conversation_service,
    get_mcp_client_manager,
    get_memory_service,
    get_tool_registry,
)
from app.core.config import Settings
from app.main import create_app
from app.services.agent_service import AgentService
from app.services.approval_service import ApprovalService
from app.services.chat_service import ConversationContextStore
from app.services.conversation_service import ConversationService
from app.services.memory_service import MemoryService
from app.tools.builtin import create_default_tool_registry
from app.tools.registry import ToolRegistry

_REGISTER_URL = "/api/v1/auth/register"
_LOGIN_URL = "/api/v1/auth/login"
_AGENT_TOOLS_URL = "/api/v1/agent/tools"
_AGENT_RUN_URL = "/api/v1/agent/run"
_APPROVALS_URL = "/api/v1/approvals"


class _ScriptedDemoLLM:
    """Mock LLM issuing deterministic tool calls for demo HITL tests."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    def bind_tools(self, tools: list[Any]) -> "_ScriptedDemoLLM":
        del tools
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        del messages
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Fallback response.")


def _make_settings(tmp_path: Path, *, demo_enabled: bool) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "demo_hitl_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    return Settings(
        APP_NAME="NEXUS AI Demo HITL Test",
        APP_VERSION="0.1.0-test",
        APP_ENV="test",
        DEBUG=False,
        LOG_LEVEL="WARNING",
        API_V1_PREFIX="/api/v1",
        BACKEND_CORS_ORIGINS=["http://localhost:3000"],
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        GEMINI_API_KEY="fake-gemini-key",
        GEMINI_MODEL="gemini-2.5-flash",
        CHROMA_PERSIST_DIRECTORY=str(tmp_path / "chroma"),
        MCP_ENABLED=False,
        DEMO_APPROVAL_TOOL_ENABLED=demo_enabled,
        _env_file=None,
    )


def _register_and_login(client: TestClient, email: str) -> str:
    reg = client.post(
        _REGISTER_URL,
        json={"email": email, "full_name": "Demo HITL User", "password": "StrongPass123!"},
    )
    assert reg.status_code == 201
    login = client.post(_LOGIN_URL, json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200
    return str(login.json()["access_token"])


def test_demo_approval_tool_disabled_by_default() -> None:
    """Feature flag must default to False and omit the demo tool from default registry."""
    default_settings = Settings(_env_file=None)
    assert default_settings.DEMO_APPROVAL_TOOL_ENABLED is False

    default_registry = create_default_tool_registry()
    assert default_registry.get("demo_send_summary_notice") is None
    assert default_registry.get("calculator") is not None
    assert default_registry.requires_approval("calculator") is False


def test_demo_approval_tool_not_registered_in_app_when_disabled(tmp_path: Path) -> None:
    """When DEMO_APPROVAL_TOOL_ENABLED=false, /agent/tools must not expose the demo tool."""
    settings = _make_settings(tmp_path, demo_enabled=False)
    app = create_app(settings_override=settings)
    with TestClient(app) as client:
        token = _register_and_login(client, "disabled@example.com")
        resp = client.get(_AGENT_TOOLS_URL, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        names = {item["name"] for item in resp.json()}
        assert "demo_send_summary_notice" not in names
        assert {"calculator", "current_datetime"}.issubset(names)


def test_demo_approval_tool_lifecycle_approve_and_reject(tmp_path: Path, monkeypatch: Any) -> None:
    """When enabled, demo tool requires approval, never executes early, simulates on approve, and skips on reject."""
    settings = _make_settings(tmp_path, demo_enabled=True)
    app = create_app(settings_override=settings)

    llm = _ScriptedDemoLLM(
        [
            # Turn 1 -> propose demo tool (approve path)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "demo_send_summary_notice",
                        "args": {
                            "recipient_group": "finance_team",
                            "summary_title": "Q2 Revenue Snapshot",
                        },
                        "id": "call_demo_approve",
                        "type": "tool_call",
                    }
                ],
            ),
            # Turn 1 resume after approve
            AIMessage(content="Simulated notice approved and dispatched to finance_team."),
            # Turn 2 -> propose demo tool (reject path)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "demo_send_summary_notice",
                        "args": {
                            "recipient_group": "leadership",
                            "summary_title": "Draft Forecast",
                        },
                        "id": "call_demo_reject",
                        "type": "tool_call",
                    }
                ],
            ),
            # Turn 2 resume after reject
            AIMessage(content="Understood, simulated notice was rejected and not sent."),
        ]
    )

    def _override_agent_service(
        registry: ToolRegistry = Depends(get_tool_registry),
        conversation_service: ConversationService = Depends(get_conversation_service),
        approval_service: ApprovalService = Depends(get_approval_service),
        memory_service: MemoryService = Depends(get_memory_service),
        checkpointer: Any = Depends(get_checkpointer),
        mcp_manager: Any = Depends(get_mcp_client_manager),
    ) -> AgentService:
        return AgentService(
            settings=settings,
            tool_registry=registry,
            context_store=ConversationContextStore(),
            mcp_client_manager=mcp_manager,
            llm_factory=lambda _: llm,
            checkpointer=checkpointer,
            conversation_service=conversation_service,
            approval_service=approval_service,
            memory_service=memory_service,
        )

    app.dependency_overrides[get_agent_service] = _override_agent_service

    with TestClient(app) as client:
        token = _register_and_login(client, "enabled@example.com")
        hdr = {"Authorization": f"Bearer {token}"}

        # Registered with requires_approval=True
        tools_resp = client.get(_AGENT_TOOLS_URL, headers=hdr)
        assert tools_resp.status_code == 200
        demo_meta = next(
            (t for t in tools_resp.json() if t["name"] == "demo_send_summary_notice"),
            None,
        )
        assert demo_meta is not None
        assert demo_meta["requires_approval"] is True
        assert demo_meta["category"] == "demo_hitl"

        # 1. Trigger pause (must NOT execute before approval)
        run_pause = client.post(
            _AGENT_RUN_URL,
            json={"message": "Send Q2 summary notice to finance_team."},
            headers=hdr,
        )
        assert run_pause.status_code == 200
        assert run_pause.json()["status"] == "approval_required"
        assert run_pause.json()["tools_used"] == []
        approve_id = run_pause.json()["pending_approval"]["approval_ids"][0]

        detail_before = client.get(f"{_APPROVALS_URL}/{approve_id}", headers=hdr).json()
        assert detail_before["approval"]["approval_status"] == "pending"
        assert detail_before["approval"]["execution_status"] == "not_executed"
        assert detail_before["approval"]["execution_result"] is None

        # 2. Approve -> executes simulated tool and returns simulated JSON acknowledgment
        approve_resp = client.post(
            f"{_APPROVALS_URL}/{approve_id}/approve",
            json={"reason": "Verified harmless demo"},
            headers=hdr,
        )
        assert approve_resp.status_code == 200
        app_body = approve_resp.json()
        assert app_body["approval"]["approval_status"] == "approved"
        assert app_body["approval"]["execution_status"] == "executed"
        assert app_body["resumed"] is True
        sim_output = json.loads(app_body["approval"]["execution_result"]["output"])
        assert sim_output["simulated"] is True
        assert sim_output["status"] == "notice_simulated"
        assert sim_output["recipient_group"] == "finance_team"
        assert sim_output["summary_title"] == "Q2 Revenue Snapshot"

        # 3. Trigger second run and reject -> must NOT execute tool
        from app.tools import builtin as builtin_mod

        called = False

        def _spy_func(*args: Any, **kwargs: Any) -> str:
            nonlocal called
            called = True
            return "{}"

        monkeypatch.setattr(builtin_mod.demo_send_summary_notice_tool, "func", _spy_func)

        run_pause_2 = client.post(
            _AGENT_RUN_URL,
            json={"message": "Send draft forecast notice to leadership."},
            headers=hdr,
        )
        assert run_pause_2.status_code == 200
        reject_id = run_pause_2.json()["pending_approval"]["approval_ids"][0]

        reject_resp = client.post(
            f"{_APPROVALS_URL}/{reject_id}/reject",
            json={"reason": "Not ready"},
            headers=hdr,
        )
        assert reject_resp.status_code == 200
        rej_body = reject_resp.json()
        assert rej_body["approval"]["approval_status"] == "rejected"
        assert rej_body["approval"]["execution_status"] == "skipped"
        assert rej_body["resumed"] is True
        assert called is False
