"""Tests for Phase 12.3 backend reliability: thread offloading, /ready checks, and pool safety."""

import asyncio
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from pydantic import ValidationError
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

from app.agents.checkpoint import create_checkpointer
from app.core.config import Settings
from app.core.rate_limit_redis import RedisSlidingWindowLimiter
from app.database.session import create_db_engine
from app.main import create_app
from app.schemas.agent import AgentRunRequest
from app.services.agent_service import AgentService
from app.services.approval_service import ApprovalService
from app.services.chat_service import ConversationContextStore
from app.services.conversation_service import ConversationService
from app.services.memory_service import MemoryService
from app.tools.registry import ToolRegistry


def _sqlite_settings(tmp_path: Path, **overrides: object) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "phase123_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    kwargs: dict[str, object] = {
        "APP_NAME": "NEXUS AI Phase 12.3 Test",
        "APP_VERSION": "0.1.0-test",
        "APP_ENV": "test",
        "DEBUG": False,
        "LOG_LEVEL": "WARNING",
        "DATABASE_URL": db_url,
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-chars",
        "GEMINI_API_KEY": "synthetic-unit-test-gemini-key",
        "READINESS_CHECK_TIMEOUT_SECONDS": 1.0,
        "_env_file": None,
    }
    kwargs.update(overrides)
    return Settings(**kwargs)  # type: ignore[arg-type]


def _register_login_headers(client: TestClient, email: str) -> dict[str, str]:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Phase 12.3 User", "password": "StrongPass123"},
    )
    assert reg.status_code == 201
    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPass123"},
    )
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


# --- 1. Non-Blocking Database Execution Verification ---


def test_crud_routes_run_sync_db_work_off_event_loop_thread(tmp_path: Path) -> None:
    """Sync conversation, memory, and approval CRUD endpoints must execute in AnyIO worker threads."""
    settings = _sqlite_settings(tmp_path)
    app = create_app(settings_override=settings)

    with TestClient(app, raise_server_exceptions=False) as client:
        headers = _register_login_headers(client, "offload@example.com")

        # Measure event loop thread ID inside async middleware or a probe route
        loop_thread_ids: set[int] = set()

        @app.get("/_test/loop-tid")
        async def _get_loop_tid() -> dict[str, int]:
            tid = threading.get_ident()
            loop_thread_ids.add(tid)
            return {"tid": tid}

        assert client.get("/_test/loop-tid").status_code == 200
        loop_tid = next(iter(loop_thread_ids))

        observed_worker_tids: list[tuple[str, int]] = []
        orig_conv_list = app.state.conversation_service.list_conversations
        orig_mem_list = app.state.memory_service.list_memories
        orig_appr_list = app.state.approval_service.list_approvals

        def _wrap_conv_list(*args: Any, **kwargs: Any) -> Any:
            observed_worker_tids.append(("conversations.list", threading.get_ident()))
            return orig_conv_list(*args, **kwargs)

        def _wrap_mem_list(*args: Any, **kwargs: Any) -> Any:
            observed_worker_tids.append(("memory.list", threading.get_ident()))
            return orig_mem_list(*args, **kwargs)

        def _wrap_appr_list(*args: Any, **kwargs: Any) -> Any:
            observed_worker_tids.append(("approvals.list", threading.get_ident()))
            return orig_appr_list(*args, **kwargs)

        app.state.conversation_service.list_conversations = _wrap_conv_list
        app.state.memory_service.list_memories = _wrap_mem_list
        app.state.approval_service.list_approvals = _wrap_appr_list

        assert client.get("/api/v1/conversations", headers=headers).status_code == 200
        assert client.get("/api/v1/memory", headers=headers).status_code == 200
        assert client.get("/api/v1/approvals", headers=headers).status_code == 200

        assert len(observed_worker_tids) == 3
        for op_name, worker_tid in observed_worker_tids:
            assert worker_tid != loop_tid, f"{op_name} ran synchronously on the event loop thread!"


@pytest.mark.asyncio
async def test_agent_and_approval_services_offload_sync_db_calls_to_threads(tmp_path: Path) -> None:
    """AgentService and ApprovalService async flows must offload sync SQLAlchemy work via asyncio.to_thread."""
    settings = _sqlite_settings(tmp_path)
    engine = create_db_engine(settings.DATABASE_URL.get_secret_value(), settings)  # type: ignore[union-attr]
    from app.database.session import create_session_factory

    session_factory = create_session_factory(engine)
    checkpointer, close_ckpt = create_checkpointer(settings, session_factory)
    try:
        conv_svc = ConversationService(session_factory=session_factory, settings=settings, checkpointer=checkpointer)
        appr_svc = ApprovalService(session_factory=session_factory, settings=settings)
        mem_svc = MemoryService(session_factory=session_factory, settings=settings)

        exec_count = 0
        registry = ToolRegistry()

        @tool("phase123_sensitive_tool")
        def sensitive_tool(note: str) -> str:
            """Simulate sensitive action requiring HITL approval."""
            nonlocal exec_count
            exec_count += 1
            return f"done:{note}"

        registry.register(sensitive_tool, category="demo", requires_approval=True)

        class _FakeLLM:
            def __init__(self) -> None:
                self._step = 0

            def bind_tools(self, _tools: Any) -> "_FakeLLM":
                return self

            async def ainvoke(self, _msgs: Any) -> AIMessage:
                self._step += 1
                if self._step == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[{"name": "phase123_sensitive_tool", "args": {"note": "hi"}, "id": "call_p123"}],
                    )
                return AIMessage(content="Action completed safely.")

        agent_svc = AgentService(
            settings=settings,
            tool_registry=registry,
            context_store=ConversationContextStore(),
            llm_factory=lambda _s: _FakeLLM(),
            checkpointer=checkpointer,
            conversation_service=conv_svc,
            approval_service=appr_svc,
            memory_service=mem_svc,
        )

        # Create real user row so FK constraints pass
        from app.core.security import hash_password
        from app.models.user import User

        user_id = uuid.uuid4()
        with session_factory() as s:
            s.add(
                User(
                    id=user_id,
                    email="async_agent@example.com",
                    hashed_password=hash_password("StrongPass123"),
                    full_name="Async Agent",
                    is_active=True,
                )
            )
            s.commit()

        event_loop_tid = threading.get_ident()
        db_call_tids: list[tuple[str, int]] = []

        orig_resolve = conv_svc.resolve_or_create_conversation
        orig_ret_mem = mem_svc.retrieve_relevant_memories
        orig_create_batch = appr_svc.create_pending_batch
        orig_claim = appr_svc._claim_decision_sync
        orig_finalize = appr_svc._record_execution_and_outcome_sync

        def _spy(name: str, fn: Any) -> Any:
            def _inner(*args: Any, **kwargs: Any) -> Any:
                db_call_tids.append((name, threading.get_ident()))
                return fn(*args, **kwargs)

            return _inner

        conv_svc.resolve_or_create_conversation = _spy("resolve_conv", orig_resolve)  # type: ignore[method-assign]
        mem_svc.retrieve_relevant_memories = _spy("retrieve_mem", orig_ret_mem)  # type: ignore[method-assign]
        appr_svc.create_pending_batch = _spy("create_batch", orig_create_batch)  # type: ignore[method-assign]
        appr_svc._claim_decision_sync = _spy("claim_decision", orig_claim)  # type: ignore[method-assign]
        appr_svc._record_execution_and_outcome_sync = _spy("record_outcome", orig_finalize)  # type: ignore[method-assign]

        run_resp = await agent_svc.run(
            user_id=user_id,
            request=AgentRunRequest(message="Trigger tool"),
        )
        assert run_resp.status == "approval_required"
        assert exec_count == 0
        approval_id = uuid.UUID(run_resp.pending_approval["approval_ids"][0])  # type: ignore[index]

        outcome = await appr_svc.decide_approval(
            user_id=user_id,
            approval_id=approval_id,
            approve=True,
            reason="Verified off-loop execution",
            tool_registry=registry,
        )
        assert exec_count == 1
        assert outcome.batch_ready_to_resume is True

        recorded_names = {n for n, _ in db_call_tids}
        assert {"resolve_conv", "retrieve_mem", "create_batch", "claim_decision", "record_outcome"}.issubset(
            recorded_names
        )
        for name, tid in db_call_tids:
            assert tid != event_loop_tid, f"{name} executed DB query on asyncio event loop!"
    finally:
        close_ckpt()
        engine.dispose()


# --- 2. /api/v1/ready Dependency Readiness Tests ---


def test_readiness_succeeds_with_db_and_memory_or_redis_backend(tmp_path: Path) -> None:
    """GET /api/v1/ready returns 200 for healthy DB+memory and healthy DB+Redis."""
    # A. Memory rate limiter -> database=ready, redis=skipped
    mem_settings = _sqlite_settings(tmp_path, RATE_LIMIT_BACKEND="memory")
    mem_app = create_app(settings_override=mem_settings)
    with TestClient(mem_app, raise_server_exceptions=False) as client:
        resp = client.get("/api/v1/ready")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ready"
        assert body["checks"]["database"]["status"] == "ready"
        assert body["checks"]["redis"]["status"] == "skipped"

    # B. Redis rate limiter with healthy fake ping -> database=ready, redis=ready
    redis_settings = _sqlite_settings(
        tmp_path / "r",
        RATE_LIMIT_BACKEND="redis",
        RATE_LIMIT_REDIS_URL="redis://:SecretRedisPw99@127.0.0.1:6379/0",
    )
    redis_app = create_app(settings_override=redis_settings)

    class _HealthyFakeRedis:
        def register_script(self, _script: str) -> Any:
            return lambda **_kwargs: None

        async def ping(self) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    with TestClient(redis_app, raise_server_exceptions=False) as client:
        redis_app.state.rate_limiter = RedisSlidingWindowLimiter(client=_HealthyFakeRedis())
        resp = client.get("/api/v1/ready")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ready"
        assert body["checks"]["database"]["status"] == "ready"
        assert body["checks"]["redis"]["status"] == "ready"


def test_readiness_returns_503_on_db_or_redis_failure_without_exposing_secrets(
    tmp_path: Path,
) -> None:
    """/api/v1/ready returns 503 with sanitized checks on DB/Redis outages while /health stays 200."""
    secret_db_pw = "SuperSecretPostgresPass!88"
    secret_redis_pw = "SuperSecretRedisPass!99"
    settings = _sqlite_settings(
        tmp_path,
        RATE_LIMIT_BACKEND="redis",
        RATE_LIMIT_REDIS_URL=f"redis://:{secret_redis_pw}@127.0.0.1:6379/0",
        READINESS_CHECK_TIMEOUT_SECONDS=0.5,
    )
    app = create_app(settings_override=settings)

    class _HealthyFakeRedis:
        def register_script(self, _script: str) -> Any:
            return lambda **_kwargs: None

        async def ping(self) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    class _DownFakeRedis:
        def register_script(self, _script: str) -> Any:
            return lambda **_kwargs: None

        async def ping(self) -> bool:
            raise ConnectionError(f"Connection refused redis://:{secret_redis_pw}@redis:6379")

        async def aclose(self) -> None:
            return None

    with TestClient(app, raise_server_exceptions=False) as client:
        orig_sf = app.state.session_factory

        # Case 1: Redis down -> 503, no secret leaked
        app.state.rate_limiter = RedisSlidingWindowLimiter(client=_DownFakeRedis())
        resp_redis_down = client.get("/api/v1/ready")
        assert resp_redis_down.status_code == 503
        assert resp_redis_down.json()["status"] == "not_ready"
        assert resp_redis_down.json()["checks"]["database"]["status"] == "ready"
        assert resp_redis_down.json()["checks"]["redis"]["status"] == "unavailable"
        assert secret_redis_pw not in resp_redis_down.text

        # Case 2: DB raises operational error with secret in exception -> 503, no secret leaked, /health stays 200
        app.state.rate_limiter = RedisSlidingWindowLimiter(client=_HealthyFakeRedis())

        def _failing_sf() -> Any:
            raise OperationalError(
                "SELECT 1",
                {},
                Exception(f"postgresql://nexus:{secret_db_pw}@postgres:5432/nexus_ai failed"),
            )

        app.state.session_factory = _failing_sf
        resp_db_down = client.get("/api/v1/ready")
        assert resp_db_down.status_code == 503
        assert resp_db_down.json()["checks"]["database"]["status"] == "unavailable"
        assert resp_db_down.json()["checks"]["redis"]["status"] == "ready"
        assert secret_db_pw not in resp_db_down.text
        assert "postgres:5432" not in resp_db_down.text

        # Lightweight liveness /health stays 200
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/health").status_code == 200

        # Case 3: DB readiness timeout -> bounded by READINESS_CHECK_TIMEOUT_SECONDS
        class _SlowSession:
            bind = None

            def __enter__(self) -> "_SlowSession":
                return self

            def __exit__(self, *_a: object) -> None:
                return None

            def execute(self, *_a: Any, **_kw: Any) -> Any:
                time.sleep(1.5)
                return None

        app.state.session_factory = lambda: _SlowSession()
        started = time.perf_counter()
        resp_timeout = client.get("/api/v1/ready")
        elapsed = time.perf_counter() - started
        assert resp_timeout.status_code == 503
        assert elapsed < 1.3
        app.state.session_factory = orig_sf


# --- 3. Connection Pool Budget & Settings Validation ---


def test_connection_pool_settings_validation_and_budget_math() -> None:
    """Verify conservative pool defaults, bounds validation, engine sizing, and checkpointer wiring."""
    defaults = Settings(APP_ENV="development", _env_file=None)
    assert defaults.DB_POOL_SIZE == 5
    assert defaults.DB_MAX_OVERFLOW == 10
    assert defaults.BI_DB_POOL_SIZE == 3
    assert defaults.BI_DB_MAX_OVERFLOW == 4
    assert defaults.CHECKPOINT_DB_POOL_MIN_SIZE == 1
    assert defaults.CHECKPOINT_DB_POOL_MAX_SIZE == 5
    assert defaults.DB_POOL_TIMEOUT_SECONDS == 15.0
    assert defaults.DB_POOL_RECYCLE_SECONDS == 1800
    assert defaults.max_pg_connections_per_worker == 27
    assert defaults.estimated_max_pg_connections == 27

    with pytest.raises(ValidationError, match="CHECKPOINT_DB_POOL_MAX_SIZE"):
        Settings(
            APP_ENV="development",
            CHECKPOINT_DB_POOL_MIN_SIZE=6,
            CHECKPOINT_DB_POOL_MAX_SIZE=2,
            _env_file=None,
        )

    custom = Settings(
        APP_ENV="development",
        UVICORN_WORKERS=3,
        DB_POOL_SIZE=4,
        DB_MAX_OVERFLOW=6,
        BI_DB_POOL_SIZE=2,
        BI_DB_MAX_OVERFLOW=2,
        CHECKPOINT_DB_POOL_MAX_SIZE=4,
        _env_file=None,
    )
    assert custom.max_pg_connections_per_worker == 18
    assert custom.estimated_max_pg_connections == 54

    pg_engine = create_db_engine(
        "postgresql+psycopg://u:p@localhost:5432/nexus",
        custom,
        pool_size=custom.BI_DB_POOL_SIZE,
        max_overflow=custom.BI_DB_MAX_OVERFLOW,
    )
    try:
        assert pg_engine.pool.size() == 2
        assert pg_engine.pool._max_overflow == 2  # noqa: SLF001
        assert pg_engine.pool._timeout == 15.0  # noqa: SLF001
        assert pg_engine.pool._recycle == 1800  # noqa: SLF001
    finally:
        pg_engine.dispose()
