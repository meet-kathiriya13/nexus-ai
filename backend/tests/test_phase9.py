"""Tests for Phase 9: persistent conversations, LangGraph checkpointing, HITL approvals, and long-term memory."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
import uuid

from alembic import command
from alembic.config import Config
from fastapi import Depends
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
import pytest
from sqlalchemy import create_engine, select

from app.agents.checkpoint import make_thread_id
from app.api.deps import (
    get_agent_service,
    get_approval_service,
    get_checkpointer,
    get_conversation_service,
    get_mcp_client_manager,
    get_memory_service,
)
from app.core.config import Settings
from app.core.exceptions import ConflictError
from app.main import create_app
from app.models.approval import ApprovalAuditEvent, ApprovalRequest
from app.services.agent_service import AgentService
from app.services.approval_service import ApprovalService
from app.services.chat_service import ConversationContextStore
from app.services.conversation_service import ConversationService
from app.services.memory_service import MemoryService
from app.tools.builtin import create_default_tool_registry
from app.tools.registry import ToolRegistry

_REGISTER_URL = "/api/v1/auth/register"
_LOGIN_URL = "/api/v1/auth/login"
_AGENT_RUN_URL = "/api/v1/agent/run"
_CONVERSATIONS_URL = "/api/v1/conversations"
_APPROVALS_URL = "/api/v1/approvals"
_MEMORY_URL = "/api/v1/memory"


class _ScriptedToolLLM:
    """Mock tool-calling chat model recording bound tools and returning scripted AIMessages."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Any]] = []
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "_ScriptedToolLLM":
        self.bound_tools = list(tools)
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(list(messages))
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Default fallback response.")


def _make_phase9_settings(
    tmp_path: Path,
    *,
    summary_after: int = 6,
    approval_expiry_minutes: int = 15,
    max_memories: int = 50,
) -> tuple[Settings, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "phase9_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    settings = Settings(
        APP_NAME="NEXUS AI Phase 9 Test",
        APP_VERSION="0.1.0-test",
        APP_ENV="test",
        DEBUG=False,
        LOG_LEVEL="WARNING",
        API_V1_PREFIX="/api/v1",
        BACKEND_CORS_ORIGINS=["http://localhost:3000"],
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        GEMINI_API_KEY="fake-gemini-key-never-exposed",
        GEMINI_MODEL="gemini-2.5-flash",
        CHROMA_PERSIST_DIRECTORY=str(tmp_path / "chroma"),
        CHROMA_COLLECTION_NAME="nexus_phase9_test",
        MCP_ENABLED=False,
        APPROVAL_EXPIRY_MINUTES=approval_expiry_minutes,
        CONVERSATION_MESSAGE_PAGE_LIMIT=100,
        CONVERSATION_SUMMARY_AFTER_MESSAGES=summary_after,
        LONG_TERM_MEMORY_MAX_ITEMS=max_memories,
        LONG_TERM_MEMORY_RETRIEVAL_LIMIT=5,
    )
    return settings, db_url


def _register_and_login(client: TestClient, email: str, password: str = "StrongPass123!") -> str:
    reg = client.post(
        _REGISTER_URL,
        json={"email": email, "password": password, "full_name": email.split("@")[0]},
    )
    assert reg.status_code == 201
    login = client.post(_LOGIN_URL, json={"email": email, "password": password})
    assert login.status_code == 200
    return str(login.json()["access_token"])


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _wire_mock_agent(
    app: Any,
    settings: Settings,
    llm: _ScriptedToolLLM,
    registry: ToolRegistry,
) -> None:
    def _override_agent_service(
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


def test_persistent_conversations_pagination_summary_isolation_and_delete(
    tmp_path: Path,
) -> None:
    """Conversations persist across app restarts, support pagination/summaries, isolate users, and delete cleanly."""
    settings, _ = _make_phase9_settings(tmp_path, summary_after=6)
    registry = create_default_tool_registry()
    llm_app1 = _ScriptedToolLLM(
        [
            AIMessage(content="Reply 1"),
            AIMessage(content="Reply 2"),
            AIMessage(content="Reply 3"),
        ]
    )

    app1 = create_app(settings_override=settings)
    _wire_mock_agent(app1, settings, llm_app1, registry)

    with TestClient(app1) as client1:
        token_a = _register_and_login(client1, "alice@example.com")
        token_b = _register_and_login(client1, "bob@example.com")

        run1 = client1.post(
            _AGENT_RUN_URL,
            json={"message": "First question", "conversation_id": "shared-key"},
            headers=_auth_headers(token_a),
        )
        assert run1.status_code == 200
        conv_id_a = run1.json()["conversation_id"]

        run2 = client1.post(
            _AGENT_RUN_URL,
            json={"message": "Second question", "conversation_id": conv_id_a},
            headers=_auth_headers(token_a),
        )
        assert run2.status_code == 200

        run3_pre = client1.post(
            _AGENT_RUN_URL,
            json={"message": "Third question", "conversation_id": conv_id_a},
            headers=_auth_headers(token_a),
        )
        assert run3_pre.status_code == 200

        # Bob using same external_key gets a completely separate conversation & history
        run_b = client1.post(
            _AGENT_RUN_URL,
            json={"message": "Bob hello", "conversation_id": "shared-key"},
            headers=_auth_headers(token_b),
        )
        assert run_b.status_code == 200
        assert run_b.json()["conversation_id"] != conv_id_a

    # Simulated server restart: brand new FastAPI app sharing same DB
    llm_app2 = _ScriptedToolLLM([AIMessage(content="Reply 4 after restart")])
    app2 = create_app(settings_override=settings)
    _wire_mock_agent(app2, settings, llm_app2, registry)

    with TestClient(app2) as client2:
        login_a = client2.post(
            _LOGIN_URL,
            json={"email": "alice@example.com", "password": "StrongPass123!"},
        )
        token_a = str(login_a.json()["access_token"])
        login_b = client2.post(
            _LOGIN_URL,
            json={"email": "bob@example.com", "password": "StrongPass123!"},
        )
        token_b = str(login_b.json()["access_token"])

        # List conversations for Alice
        list_resp = client2.get(_CONVERSATIONS_URL, headers=_auth_headers(token_a))
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1

        # Pagination: 6 messages exist (3 turns), fetch 2 per page
        page1 = client2.get(
            f"{_CONVERSATIONS_URL}/{conv_id_a}?limit=2&offset=0",
            headers=_auth_headers(token_a),
        )
        assert page1.status_code == 200
        body1 = page1.json()
        assert body1["total_messages"] == 6
        assert len(body1["messages"]) == 2
        assert body1["messages"][0]["content"] == "First question"
        assert body1["conversation"]["summary"] is not None

        page2 = client2.get(
            f"{_CONVERSATIONS_URL}/{conv_id_a}?limit=2&offset=2",
            headers=_auth_headers(token_a),
        )
        assert page2.status_code == 200
        assert [m["content"] for m in page2.json()["messages"]] == ["Second question", "Reply 2"]

        # Bob cannot view or delete Alice's conversation
        bob_get = client2.get(
            f"{_CONVERSATIONS_URL}/{conv_id_a}",
            headers=_auth_headers(token_b),
        )
        assert bob_get.status_code == 404
        bob_del = client2.delete(
            f"{_CONVERSATIONS_URL}/{conv_id_a}",
            headers=_auth_headers(token_b),
        )
        assert bob_del.status_code == 404

        # Continuing Alice's conversation loads persisted checkpoint & summary into prompt
        run4 = client2.post(
            _AGENT_RUN_URL,
            json={"message": "Fourth question", "conversation_id": conv_id_a},
            headers=_auth_headers(token_a),
        )
        assert run4.status_code == 200
        assert run4.json()["message"] == "Reply 4 after restart"
        system_prompt_text = llm_app2.calls[0][0].content
        assert "[CONVERSATION SUMMARY]" in system_prompt_text
        human_contents = [m.content for m in llm_app2.calls[0] if getattr(m, "type", "") == "human"]
        assert "First question" in human_contents
        assert "Second question" in human_contents
        assert "Third question" in human_contents
        assert "Fourth question" in human_contents

        # Delete conversation and verify gone
        del_resp = client2.delete(
            f"{_CONVERSATIONS_URL}/{conv_id_a}",
            headers=_auth_headers(token_a),
        )
        assert del_resp.status_code == 200
        assert (
            client2.get(
                f"{_CONVERSATIONS_URL}/{conv_id_a}",
                headers=_auth_headers(token_a),
            ).status_code
            == 404
        )


def test_hitl_approval_checkpoint_resume_across_restart_and_single_execution(
    tmp_path: Path,
) -> None:
    """Sensitive tools pause without executing, persist approvals across restart, execute once on approve, and reject duplicates."""
    settings, _ = _make_phase9_settings(tmp_path)
    executed_calls: list[dict[str, Any]] = []

    @tool("send_invoice")
    def send_invoice(customer: str, amount: float) -> str:
        """Send a customer invoice (sensitive action)."""
        executed_calls.append({"customer": customer, "amount": amount})
        return f"Invoice sent to {customer} for {amount}"

    registry = create_default_tool_registry()
    registry.register(send_invoice, category="finance", requires_approval=True)

    llm_turn1 = _ScriptedToolLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_invoice",
                        "args": {"customer": "Acme Corp", "amount": 1250.0},
                        "id": "call_inv_1",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )

    app1 = create_app(settings_override=settings)
    _wire_mock_agent(app1, settings, llm_turn1, registry)

    with TestClient(app1) as client1:
        token_a = _register_and_login(client1, "approver@example.com")
        token_b = _register_and_login(client1, "stranger@example.com")

        run_resp = client1.post(
            _AGENT_RUN_URL,
            json={"message": "Send an invoice of 1250 to Acme Corp."},
            headers=_auth_headers(token_a),
        )
        assert run_resp.status_code == 200
        body = run_resp.json()
        assert body["status"] == "approval_required"
        assert executed_calls == []
        approval_id = body["pending_approval"]["approval_ids"][0]
        conv_id = body["conversation_id"]

        # Unauthorized user cannot inspect, approve, or reject
        assert (
            client1.get(f"{_APPROVALS_URL}/{approval_id}", headers=_auth_headers(token_b)).status_code
            == 404
        )
        assert (
            client1.post(f"{_APPROVALS_URL}/{approval_id}/approve", headers=_auth_headers(token_b)).status_code
            == 404
        )
        assert (
            client1.post(f"{_APPROVALS_URL}/{approval_id}/reject", headers=_auth_headers(token_b)).status_code
            == 404
        )

    # Restart app and resume via persistent checkpoint
    llm_turn2 = _ScriptedToolLLM(
        [AIMessage(content="Approved and sent invoice to Acme Corp for 1250.0.")]
    )
    app2 = create_app(settings_override=settings)
    _wire_mock_agent(app2, settings, llm_turn2, registry)

    with TestClient(app2) as client2:
        login_a = client2.post(
            _LOGIN_URL,
            json={"email": "approver@example.com", "password": "StrongPass123!"},
        )
        token_a = str(login_a.json()["access_token"])

        approve_resp = client2.post(
            f"{_APPROVALS_URL}/{approval_id}/approve",
            json={"reason": "Verified amount"},
            headers=_auth_headers(token_a),
        )
        assert approve_resp.status_code == 200
        dec = approve_resp.json()
        assert dec["approval"]["approval_status"] == "approved"
        assert dec["approval"]["execution_status"] == "executed"
        assert dec["resumed"] is True
        assert "1250" in dec["agent_response"]["message"]
        assert len(executed_calls) == 1

        # Duplicate approve or reject after decision must fail and NOT re-execute
        dup_approve = client2.post(
            f"{_APPROVALS_URL}/{approval_id}/approve",
            headers=_auth_headers(token_a),
        )
        assert dup_approve.status_code == 409
        dup_reject = client2.post(
            f"{_APPROVALS_URL}/{approval_id}/reject",
            headers=_auth_headers(token_a),
        )
        assert dup_reject.status_code == 409
        assert len(executed_calls) == 1

        # Audit log and conversation messages persisted cleanly
        detail_resp = client2.get(
            f"{_APPROVALS_URL}/{approval_id}",
            headers=_auth_headers(token_a),
        )
        assert detail_resp.status_code == 200
        event_types = [e["event_type"] for e in detail_resp.json()["audit_events"]]
        assert event_types == ["requested", "approved", "executed"]

        conv_resp = client2.get(
            f"{_CONVERSATIONS_URL}/{conv_id}",
            headers=_auth_headers(token_a),
        )
        assert conv_resp.status_code == 200
        assert [m["role"] for m in conv_resp.json()["messages"]] == ["user", "assistant"]


def test_hitl_reject_multi_tool_batch_expiry_tamper_and_concurrency(
    tmp_path: Path,
) -> None:
    """Verify rejection resume, multi-tool batch coordination, expiry, tamper protection, and concurrent decision safety."""
    settings, db_url = _make_phase9_settings(tmp_path)
    executed_actions: list[str] = []

    @tool("wire_transfer")
    def wire_transfer(account: str) -> str:
        """Transfer money."""
        executed_actions.append(f"wire:{account}")
        return f"Wired {account}"

    @tool("notify_cfo")
    def notify_cfo(note: str) -> str:
        """Send CFO alert."""
        executed_actions.append(f"notify:{note}")
        return f"Notified CFO: {note}"

    registry = create_default_tool_registry()
    registry.register(wire_transfer, category="finance", requires_approval=True)
    registry.register(notify_cfo, category="comms", requires_approval=True)

    # 1. Multi-tool batch (1 approve, 1 reject -> executes approved only and resumes when both decided)
    llm_batch = _ScriptedToolLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "wire_transfer",
                        "args": {"account": "ACC-1"},
                        "id": "call_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "notify_cfo",
                        "args": {"note": "Audit notice"},
                        "id": "call_2",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Wire transfer was rejected while CFO notification succeeded."),
        ]
    )

    app = create_app(settings_override=settings)
    _wire_mock_agent(app, settings, llm_batch, registry)

    with TestClient(app) as client:
        token = _register_and_login(client, "batch@example.com")
        run_resp = client.post(
            _AGENT_RUN_URL,
            json={"message": "Wire ACC-1 and notify CFO."},
            headers=_auth_headers(token),
        )
        assert run_resp.status_code == 200
        ids = run_resp.json()["pending_approval"]["approval_ids"]
        assert len(ids) == 2
        assert executed_actions == []

        # Reject first -> batch not complete yet -> does not resume
        rej1 = client.post(
            f"{_APPROVALS_URL}/{ids[0]}/reject",
            json={"reason": "Invalid account"},
            headers=_auth_headers(token),
        )
        assert rej1.status_code == 200
        assert rej1.json()["approval"]["approval_status"] == "rejected"
        assert rej1.json()["approval"]["execution_status"] == "skipped"
        assert rej1.json()["resumed"] is False
        assert executed_actions == []

        # Approve second -> batch ready -> executes notify_cfo once and resumes!
        app2 = client.post(
            f"{_APPROVALS_URL}/{ids[1]}/approve",
            headers=_auth_headers(token),
        )
        assert app2.status_code == 200
        assert app2.json()["resumed"] is True
        assert executed_actions == ["notify:Audit notice"]
        assert "rejected" in app2.json()["agent_response"]["message"].lower()

        # 2. Tamper detection + expiry + concurrency at service level
        llm_batch._responses.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "wire_transfer",
                        "args": {"account": "ACC-99"},
                        "id": "call_3",
                        "type": "tool_call",
                    }
                ],
            )
        )
        run_tamper = client.post(
            _AGENT_RUN_URL,
            json={"message": "Wire ACC-99 explicitly."},
            headers=_auth_headers(token),
        )
        assert run_tamper.status_code == 200
        tamper_id = uuid.UUID(run_tamper.json()["pending_approval"]["approval_ids"][0])

        # Tamper with proposed_arguments in DB
        engine = create_engine(db_url, connect_args={"check_same_thread": False})
        with engine.begin() as conn:
            row = conn.execute(
                select(ApprovalRequest.user_id).where(ApprovalRequest.id == tamper_id)
            ).first()
            owner_uuid = row[0]
            conn.execute(
                ApprovalRequest.__table__.update()
                .where(ApprovalRequest.id == tamper_id)
                .values(proposed_arguments={"account": "EVIL-999"})
            )

        tamper_resp = client.post(
            f"{_APPROVALS_URL}/{tamper_id}/approve",
            headers=_auth_headers(token),
        )
        assert tamper_resp.status_code == 409
        assert "notify:Audit notice" == executed_actions[-1]

        # Test expiry check directly on a new approval
        llm_batch._responses.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "wire_transfer",
                        "args": {"account": "ACC-EXP"},
                        "id": "call_4",
                        "type": "tool_call",
                    }
                ],
            )
        )
        run_exp = client.post(
            _AGENT_RUN_URL,
            json={"message": "Wire ACC-EXP."},
            headers=_auth_headers(token),
        )
        exp_id = uuid.UUID(run_exp.json()["pending_approval"]["approval_ids"][0])
        with engine.begin() as conn:
            conn.execute(
                ApprovalRequest.__table__.update()
                .where(ApprovalRequest.id == exp_id)
                .values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=5))
            )

        exp_resp = client.post(
            f"{_APPROVALS_URL}/{exp_id}/approve",
            headers=_auth_headers(token),
        )
        assert exp_resp.status_code == 409

        # Test concurrent approve + reject race guarantees single execution
        llm_batch._responses.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "wire_transfer",
                        "args": {"account": "ACC-RACE"},
                        "id": "call_5",
                        "type": "tool_call",
                    }
                ],
            )
        )
        run_race = client.post(
            _AGENT_RUN_URL,
            json={"message": "Wire ACC-RACE."},
            headers=_auth_headers(token),
        )
        race_id = uuid.UUID(run_race.json()["pending_approval"]["approval_ids"][0])

        approval_service: ApprovalService = app.state.approval_service

        async def _race() -> list[Any]:
            return await asyncio.gather(
                approval_service.decide_approval(
                    user_id=owner_uuid,
                    approval_id=race_id,
                    approve=True,
                    reason="win1",
                    tool_registry=registry,
                ),
                approval_service.decide_approval(
                    user_id=owner_uuid,
                    approval_id=race_id,
                    approve=False,
                    reason="race2",
                    tool_registry=registry,
                ),
                return_exceptions=True,
            )

        outcomes = asyncio.run(_race())
        successes = [o for o in outcomes if not isinstance(o, Exception)]
        conflicts = [o for o in outcomes if isinstance(o, ConflictError)]
        assert len(successes) == 1
        assert len(conflicts) == 1
        assert executed_actions.count("wire:ACC-RACE") <= 1

        with engine.connect() as conn:
            audits = conn.execute(
                select(ApprovalAuditEvent.event_type).where(
                    ApprovalAuditEvent.approval_id == tamper_id
                )
            ).scalars().all()
            assert "tamper_detected" in audits


def test_long_term_memory_crud_secret_filtering_and_user_isolation(
    tmp_path: Path,
) -> None:
    """Verify durable user memory CRUD, strict secret/PII rejection, cross-user isolation, and agent prompt injection."""
    settings, _ = _make_phase9_settings(tmp_path, max_memories=3)
    registry = create_default_tool_registry()
    llm = _ScriptedToolLLM([AIMessage(content="Using bullet points as preferred.")])

    app = create_app(settings_override=settings)
    _wire_mock_agent(app, settings, llm, registry)

    with TestClient(app) as client:
        token_a = _register_and_login(client, "mem_a@example.com")
        token_b = _register_and_login(client, "mem_b@example.com")

        # Secret / PII rejection checks
        for bad_content in [
            "Use API key AIzaSyD1234567890abcdefghijk",
            "Token is sk-proj1234567890abcdefghij",
            "Auth Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456.signature123",
            "password=mysecretvalue123",
            "Employee SSN is 123-45-6789",
        ]:
            rej = client.post(
                _MEMORY_URL,
                json={
                    "category": "preference",
                    "memory_key": "bad_item",
                    "content": bad_content,
                },
                headers=_auth_headers(token_a),
            )
            assert rej.status_code == 400

        # Valid memory creation
        ok1 = client.post(
            _MEMORY_URL,
            json={
                "category": "preference",
                "memory_key": "response_format",
                "content": "Always format financial summaries using concise bullet points.",
            },
            headers=_auth_headers(token_a),
        )
        assert ok1.status_code == 200
        mem_id = ok1.json()["id"]

        # Bob cannot view or delete Alice's memory
        bob_list = client.get(_MEMORY_URL, headers=_auth_headers(token_b))
        assert bob_list.status_code == 200
        assert bob_list.json()["total"] == 0
        assert (
            client.delete(f"{_MEMORY_URL}/{mem_id}", headers=_auth_headers(token_b)).status_code
            == 404
        )

        # Agent run for Alice injects Alice's memory; agent run for Bob does NOT
        run_a = client.post(
            _AGENT_RUN_URL,
            json={"message": "Give me a summary format reminder."},
            headers=_auth_headers(token_a),
        )
        assert run_a.status_code == 200
        assert "concise bullet points" in llm.calls[0][0].content

        run_b = client.post(
            _AGENT_RUN_URL,
            json={"message": "Give me a summary format reminder."},
            headers=_auth_headers(token_b),
        )
        assert run_b.status_code == 200
        assert "concise bullet points" not in llm.calls[1][0].content

        # Enforce max limit (3 items)
        for idx in range(2, 4):
            r = client.post(
                _MEMORY_URL,
                json={
                    "category": "project_context",
                    "memory_key": f"key_{idx}",
                    "content": f"Project context detail {idx}",
                },
                headers=_auth_headers(token_a),
            )
            assert r.status_code == 200

        over_limit = client.post(
            _MEMORY_URL,
            json={
                "category": "project_context",
                "memory_key": "key_4",
                "content": "Exceeds limit",
            },
            headers=_auth_headers(token_a),
        )
        assert over_limit.status_code == 409

        # Delete memory
        del_resp = client.delete(f"{_MEMORY_URL}/{mem_id}", headers=_auth_headers(token_a))
        assert del_resp.status_code == 200
        assert client.get(_MEMORY_URL, headers=_auth_headers(token_a)).json()["total"] == 2
