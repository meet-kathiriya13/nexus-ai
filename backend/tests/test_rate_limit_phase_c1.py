"""Phase C.1 tests for async RateLimiterBackend protocol, reservations, leases, auth race defense, and aclose."""

import asyncio
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
import threading

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import httpx
from langchain_core.messages import AIMessage
import pytest

from app.agents.graph import build_agent_graph
from app.core.config import Settings
from app.core.exceptions import RateLimitError, UnauthorizedError
from app.core.rate_limit import (
    AcquiredLease,
    IPNetwork,
    InMemorySlidingWindowLimiter,
    LeaseRule,
    RateLimitReservation,
    RateLimitRule,
    RateLimiterBackend,
    compile_trusted_proxy_networks,
    consume_global_gemini_quota,
)
from app.main import create_app
from app.rag.embeddings import GeminiEmbeddingService
from app.services.gemini_service import GeminiService
from app.tools.registry import ToolRegistry


class _FakeClock:
    def __init__(self, initial: float = 3000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class _FakeAsyncModels:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"type": "generate", "model": model, "contents": contents, "config": config})
        return SimpleNamespace(
            text="Synthetic reply.",
            usage_metadata=SimpleNamespace(
                prompt_token_count=4,
                candidates_token_count=2,
                total_token_count=6,
            ),
        )

    async def generate_content_stream(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"type": "stream", "model": model, "contents": contents, "config": config})

        async def _iter() -> Any:
            yield SimpleNamespace(
                text="Chunk",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=4,
                    candidates_token_count=2,
                    total_token_count=6,
                ),
            )

        return _iter()

    async def embed_content(self, *, model: str, contents: Any, config: Any) -> Any:
        batch = contents if isinstance(contents, list) else [contents]
        self.calls.append({"type": "embed", "model": model, "count": len(batch)})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3]) for _ in batch])


class _FakeGenAIClient:
    def __init__(self, models: _FakeAsyncModels) -> None:
        self.aio = SimpleNamespace(models=models)


class _SpyAsyncBackend:
    """Custom async-only RateLimiterBackend delegating to an internal store to verify protocol decoupling."""

    def __init__(self, inner: InMemorySlidingWindowLimiter) -> None:
        self._inner = inner
        self.calls: list[str] = []
        self.closed = False

    @property
    def trusted_networks(self) -> tuple[IPNetwork, ...]:
        return self._inner.trusted_networks

    async def check_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None:
        self.calls.append("check_many")
        await self._inner.check_many(rules, error_message=error_message)

    async def consume_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None:
        self.calls.append("consume_many")
        await self._inner.consume_many(rules, error_message=error_message)

    async def reserve_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> RateLimitReservation:
        self.calls.append("reserve_many")
        inner_res = await self._inner.reserve_many(rules, error_message=error_message)
        return RateLimitReservation(limiter=self, entries=inner_res._entries)

    async def reserve_chat_quotas(
        self,
        *,
        user_rules: Sequence[RateLimitRule],
        global_rule: RateLimitRule,
        user_error_message: str = "Chat rate limit exceeded. Please wait before sending more messages.",
        global_error_message: str = "AI service is experiencing high demand. Please retry shortly.",
    ) -> tuple[RateLimitReservation, RateLimitReservation]:
        self.calls.append("reserve_chat_quotas")
        u_res, g_res = await self._inner.reserve_chat_quotas(
            user_rules=user_rules,
            global_rule=global_rule,
            user_error_message=user_error_message,
            global_error_message=global_error_message,
        )
        return (
            RateLimitReservation(limiter=self, entries=u_res._entries),
            RateLimitReservation(limiter=self, entries=g_res._entries),
        )

    async def reserve_agent_and_initial_gemini_quotas(
        self,
        *,
        agent_rules: Sequence[RateLimitRule],
        global_rule: RateLimitRule,
        agent_error_message: str = "Agent execution rate limit exceeded. Please try again later.",
        global_error_message: str = "AI service is experiencing high demand. Please retry shortly.",
    ) -> tuple[RateLimitReservation, RateLimitReservation]:
        self.calls.append("reserve_agent_and_initial_gemini_quotas")
        a_res, g_res = await self._inner.reserve_agent_and_initial_gemini_quotas(
            agent_rules=agent_rules,
            global_rule=global_rule,
            agent_error_message=agent_error_message,
            global_error_message=global_error_message,
        )
        return (
            RateLimitReservation(limiter=self, entries=a_res._entries),
            RateLimitReservation(limiter=self, entries=g_res._entries),
        )

    async def refund_entries(self, entries: Sequence[tuple[str, float]]) -> None:
        self.calls.append("refund_entries")
        await self._inner.refund_entries(entries)

    async def record(self, rule: RateLimitRule) -> int:
        self.calls.append("record")
        return await self._inner.record(rule)

    def account_auth_guard(self, key: str) -> AbstractAsyncContextManager[None]:
        self.calls.append("account_auth_guard")
        return self._inner.account_auth_guard(key)

    async def acquire_lease(
        self,
        rules: Sequence[LeaseRule],
        *,
        start_heartbeat: bool = False,
    ) -> AcquiredLease:
        self.calls.append("acquire_lease")
        inner_lease = await self._inner.acquire_lease(rules, start_heartbeat=False)
        lease = AcquiredLease(
            limiter=self,
            lease_id=inner_lease.lease_id,
            ttl_seconds=inner_lease._ttl_seconds,
        )
        if start_heartbeat:
            lease.start_heartbeat()
        return lease

    async def renew_lease(self, lease_id: str) -> bool:
        self.calls.append("renew_lease")
        return await self._inner.renew_lease(lease_id)

    async def release_lease(self, lease_id: str) -> bool:
        self.calls.append("release_lease")
        return await self._inner.release_lease(lease_id)

    async def active_lease_count(self, key: str | None = None) -> int:
        self.calls.append("active_lease_count")
        return await self._inner.active_lease_count(key)

    async def aclose(self) -> None:
        self.calls.append("aclose")
        self.closed = True
        await self._inner.aclose()


def _c1_settings(tmp_path: Path, name: str = "rl_c1.db", **overrides: Any) -> Settings:
    db_file = tmp_path / name
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    params: dict[str, Any] = {
        "APP_NAME": "NEXUS AI Phase C.1 Test",
        "APP_VERSION": "0.1.0-test",
        "APP_ENV": "test",
        "DEBUG": False,
        "LOG_LEVEL": "WARNING",
        "API_V1_PREFIX": "/api/v1",
        "BACKEND_CORS_ORIGINS": ["http://localhost:3000"],
        "DATABASE_URL": db_url,
        "JWT_SECRET_KEY": "r8L4mN9pQ2sT6vW1yZ5bD7fH3jK8nP0rS4uW9yA2cE6g",
        "JWT_ALGORITHM": "HS256",
        "ACCESS_TOKEN_EXPIRE_MINUTES": 30,
        "GEMINI_API_KEY": "m3N7pQ2rS6tV9xZ1bD4fH8jK0lM5nP7rT2vW6yA9cE3g",
        "CHROMA_PERSIST_DIRECTORY": str(tmp_path / "chroma"),
        "_env_file": None,
    }
    params.update(overrides)
    return Settings(**params)


def test_rate_limiter_backend_protocol_runtime_compliance() -> None:
    """InMemorySlidingWindowLimiter and custom async backends satisfy RateLimiterBackend."""
    mem = InMemorySlidingWindowLimiter(trusted_proxies=["127.0.0.1"])
    spy = _SpyAsyncBackend(mem)

    assert isinstance(mem, RateLimiterBackend)
    assert isinstance(spy, RateLimiterBackend)
    assert spy.trusted_networks == compile_trusted_proxy_networks(["127.0.0.1"])


@pytest.mark.asyncio
async def test_async_reservation_consume_once_and_refund_async_atomic() -> None:
    """Reservation supports async rollback with strict single-use mutual exclusion."""
    clock = _FakeClock()
    backend = _SpyAsyncBackend(InMemorySlidingWindowLimiter(clock=clock))
    rule = RateLimitRule(key="res:c1", limit=1, window_seconds=60)

    reservation = await backend.reserve_many((rule,))
    # Capacity is currently exhausted (1/1).
    with pytest.raises(RateLimitError):
        await backend.check_many((rule,))

    # Refund rolls back the reserved slot asynchronously and is idempotent.
    assert await reservation.refund_async() is True
    assert await reservation.refund_async() is False
    assert reservation.consume_once() is False
    assert "refund_entries" in backend.calls

    # Capacity is available again.
    res2 = await backend.reserve_many((rule,))
    assert res2.consume_once() is True
    assert res2.consume_once() is False
    # Consumed reservation cannot be refunded afterwards.
    assert await res2.refund_async() is False
    with pytest.raises(RateLimitError):
        await backend.check_many((rule,))


@pytest.mark.asyncio
async def test_async_lease_heartbeat_renew_async_and_concurrent_release_safety() -> None:
    """Async lease heartbeat calls renew_async, stops cleanly on release_async, and resists races."""
    wall_backend = _SpyAsyncBackend(InMemorySlidingWindowLimiter())
    rule = LeaseRule(key="lease:c1", limit=1, ttl_seconds=0.12)

    lease = await wall_backend.acquire_lease((rule,), start_heartbeat=True)
    hb_task = lease.heartbeat_task
    assert hb_task is not None

    async with lease:
        await asyncio.sleep(0.28)
        assert "renew_lease" in wall_backend.calls
        assert await wall_backend.active_lease_count("lease:c1") == 1

    assert lease.released is True
    assert hb_task.done() is True
    assert "release_lease" in wall_backend.calls
    assert await wall_backend.active_lease_count("lease:c1") == 0
    assert await lease.renew_async() is False

    # Concurrent renew_async and release_async must leave lease cleanly released with no resurrection.
    race_lease = await wall_backend.acquire_lease((rule,))
    await asyncio.gather(
        race_lease.renew_async(),
        race_lease.release_async(),
        race_lease.renew_async(),
    )
    assert race_lease.released is True
    assert await wall_backend.active_lease_count("lease:c1") == 0
    assert await race_lease.renew_async() is False


@pytest.mark.asyncio
async def test_concurrent_failed_logins_atomic_account_guard_and_no_valid_login_charge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent wrong-password logins cannot slip past account limit, and valid logins never consume it."""
    from app.api.v1.endpoints import auth as auth_endpoint

    settings = _c1_settings(
        tmp_path,
        RATE_LIMIT_AUTH_LOGIN_IP=40,
        RATE_LIMIT_AUTH_LOGIN_ACCOUNT=3,
        RATE_LIMIT_AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS=900,
    )
    app = create_app(settings_override=settings)
    spy_backend = _SpyAsyncBackend(InMemorySlidingWindowLimiter())

    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.rate_limiter = spy_backend

        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "race@example.com",
                "full_name": "Race User",
                "password": "ValidPass123!",
            },
        )
        assert reg.status_code == 201

        # Put account at 2/3 failed attempts, then fire 8 concurrent VALID logins via asyncio.gather.
        for _ in range(2):
            bad = client.post(
                "/api/v1/auth/login",
                json={"email": "race@example.com", "password": "WrongPass!"},
            )
            assert bad.status_code == 401

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            valid_responses = await asyncio.gather(
                *[
                    aclient.post(
                        "/api/v1/auth/login",
                        json={"email": "race@example.com", "password": "ValidPass123!"},
                    )
                    for _ in range(8)
                ]
            )
        assert all(r.status_code == 200 for r in valid_responses)
        assert "account_auth_guard" in spy_backend.calls

        # Internal DB/unexpected errors during authenticate_user must NOT count as failed attempts.
        orig_auth = auth_endpoint.authenticate_user

        def _db_boom(_db: Any, _payload: Any) -> Any:
            raise RuntimeError("transient db error")

        monkeypatch.setattr(auth_endpoint, "authenticate_user", _db_boom)
        err_resp = client.post(
            "/api/v1/auth/login",
            json={"email": "race@example.com", "password": "ValidPass123!"},
        )
        assert err_resp.status_code == 500
        monkeypatch.setattr(auth_endpoint, "authenticate_user", orig_auth)

        # Still at 2/3 failed attempts: 1 wrong password -> 401 (3/3), next -> 429!
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"email": "race@example.com", "password": "WrongPass!"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"email": "race@example.com", "password": "WrongPass!"},
            ).status_code
            == 429
        )

        # Reset backend and test 7 concurrent wrong-password requests racing at limit=3.
        app.state.rate_limiter = _SpyAsyncBackend(InMemorySlidingWindowLimiter())
        auth_calls = 0
        calls_lock = threading.Lock()

        def _slow_bad_auth(_db: Any, _payload: Any) -> Any:
            nonlocal auth_calls
            with calls_lock:
                auth_calls += 1
            time.sleep(0.03)
            raise UnauthorizedError("Invalid email or password.")

        monkeypatch.setattr(auth_endpoint, "authenticate_user", _slow_bad_auth)

        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            responses = await asyncio.gather(
                *[
                    aclient.post(
                        "/api/v1/auth/login",
                        json={"email": "race@example.com", "password": "WrongPassword!"},
                    )
                    for _ in range(7)
                ]
            )

        status_codes = [r.status_code for r in responses]
        assert status_codes.count(401) == 3
        assert status_codes.count(429) == 4
        assert auth_calls == 3


@pytest.mark.asyncio
async def test_concurrent_mixed_valid_and_invalid_logins_near_account_limit(
    tmp_path: Path,
) -> None:
    """DEF-1: Mixed concurrent valid + invalid logins near limit never penalize valid credentials."""
    settings = _c1_settings(
        tmp_path,
        name="mixed_login.db",
        RATE_LIMIT_AUTH_LOGIN_IP=50,
        RATE_LIMIT_AUTH_LOGIN_ACCOUNT=5,
        RATE_LIMIT_AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS=900,
    )
    app = create_app(settings_override=settings)
    backend = _SpyAsyncBackend(InMemorySlidingWindowLimiter())

    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.rate_limiter = backend
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "mixed@example.com",
                "full_name": "Mixed User",
                "password": "ValidPass123!",
            },
        )
        assert reg.status_code == 201

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            # Launch 6 valid + 3 invalid logins concurrently (max 3 failures < 5 limit).
            tasks = [
                aclient.post(
                    "/api/v1/auth/login",
                    json={"email": "mixed@example.com", "password": "ValidPass123!"},
                )
                for _ in range(6)
            ] + [
                aclient.post(
                    "/api/v1/auth/login",
                    json={"email": "mixed@example.com", "password": "WrongPass!"},
                )
                for _ in range(3)
            ]
            mixed_responses = await asyncio.gather(*tasks)

        valid_codes = [r.status_code for r in mixed_responses[:6]]
        invalid_codes = [r.status_code for r in mixed_responses[6:]]
        assert valid_codes == [200] * 6
        assert invalid_codes == [401] * 3

        # Exactly 3 failed attempts recorded -> 2 more wrong passwords succeed 401, 3rd hits 429.
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            tail_bad = await asyncio.gather(
                *[
                    aclient.post(
                        "/api/v1/auth/login",
                        json={"email": "mixed@example.com", "password": "WrongPass!"},
                    )
                    for _ in range(3)
                ]
            )
        tail_codes = sorted(r.status_code for r in tail_bad)
        assert tail_codes == [401, 401, 429]


@pytest.mark.asyncio
async def test_async_gemini_metering_zero_double_count_and_custom_backend(
    tmp_path: Path,
) -> None:
    """Async Gemini, Embedding, and LangGraph calls meter exactly once through RateLimiterBackend."""
    settings = _c1_settings(tmp_path, RATE_LIMIT_GLOBAL_GEMINI_RPM=4)
    backend = _SpyAsyncBackend(InMemorySlidingWindowLimiter())
    fake_models = _FakeAsyncModels()

    gemini_service = GeminiService(
        settings=settings,
        client_factory=lambda _k: _FakeGenAIClient(fake_models),
        rate_limiter_provider=lambda: backend,
    )
    embedding_service = GeminiEmbeddingService(
        settings=settings,
        client_factory=lambda _k: _FakeGenAIClient(fake_models),
        rate_limiter_provider=lambda: backend,
    )

    class _MinimalLLM:
        def bind_tools(self, _tools: Any) -> "_MinimalLLM":
            return self

        async def ainvoke(self, _messages: Any) -> AIMessage:
            return AIMessage(content="Graph OK")

    # 1. Pre-reserved chat quota consumed once by GeminiService (no double count).
    _, gemini_res = await backend.reserve_chat_quotas(
        user_rules=(RateLimitRule(key="u1", limit=10, window_seconds=60),),
        global_rule=RateLimitRule(key="ai:gemini:global", limit=4, window_seconds=60),
    )
    await gemini_service.generate_reply(prompt="One", global_reservation=gemini_res)

    # 2. Embedding call consumes 2/4.
    await embedding_service.embed_query("Two")

    # 3. Direct graph step consumes 3/4.
    graph = build_agent_graph(
        llm=_MinimalLLM(),
        tool_registry=ToolRegistry(),
        settings=settings,
        rate_limiter_provider=lambda: backend,
    )
    await graph.ainvoke(
        {
            "messages": [],
            "user_id": "u1",
            "conversation_id": "c1",
            "iteration_count": 0,
            "max_iterations": 2,
            "tool_calls_made": 0,
            "pending_approval": False,
            "status": "running",
        }
    )

    # 4. Async consume_global_gemini_quota consumes 4/4, and 5th raises 429 cleanly.
    await consume_global_gemini_quota(backend, settings)
    with pytest.raises(RateLimitError):
        await consume_global_gemini_quota(backend, settings)
    with pytest.raises(RateLimitError):
        await gemini_service.generate_reply(prompt="Blocked")


def test_lifespan_shutdown_calls_rate_limiter_aclose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastAPI lifespan shutdown runs aclose before checkpointer/DB cleanup and contains errors safely."""
    import app.main as main_mod

    order: list[str] = []
    settings = _c1_settings(tmp_path, name="aclose.db")

    orig_create_ck = main_mod.create_checkpointer
    orig_dispose = main_mod.dispose_database

    def _tracked_create_ck(s: Settings, sf: Any) -> Any:
        ck, orig_close = orig_create_ck(s, sf)

        def _tracked_close() -> None:
            order.append("checkpointer_close")
            orig_close()

        return ck, _tracked_close

    def _tracked_dispose(eng: Any) -> None:
        order.append("dispose_database")
        orig_dispose(eng)

    monkeypatch.setattr(main_mod, "create_checkpointer", _tracked_create_ck)
    monkeypatch.setattr(main_mod, "dispose_database", _tracked_dispose)

    # 1. Verify cleanup order: rate_limiter.aclose -> close_checkpointer -> dispose_database.
    app = create_app(settings_override=settings)
    spy_backend = _SpyAsyncBackend(InMemorySlidingWindowLimiter())

    async def _ordered_aclose() -> None:
        order.append("rate_limiter_aclose")
        spy_backend.closed = True

    monkeypatch.setattr(spy_backend, "aclose", _ordered_aclose)

    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.rate_limiter = spy_backend
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200

    assert spy_backend.closed is True
    assert order[:2] == ["rate_limiter_aclose", "checkpointer_close"]
    assert "dispose_database" in order

    # 2. If aclose raises an exception with sensitive URI text, log safely and run later cleanup.
    order.clear()
    app_err = create_app(settings_override=_c1_settings(tmp_path, name="aclose_err.db"))

    class _FailingBackend(_SpyAsyncBackend):
        async def aclose(self) -> None:
            order.append("rate_limiter_aclose")
            raise RuntimeError("redis://user:supersecret-cred@internal-redis:6379/0 failed")

    logged_warnings: list[tuple[str, dict[str, Any]]] = []
    orig_warning = main_mod.logger.warning

    def _capture_warning(msg: str, *args: Any, **kwargs: Any) -> None:
        logged_warnings.append((str(msg), dict(kwargs)))
        orig_warning(msg, *args, **kwargs)

    monkeypatch.setattr(main_mod.logger, "warning", _capture_warning)

    with TestClient(app_err, raise_server_exceptions=False) as client:
        app_err.state.rate_limiter = _FailingBackend(InMemorySlidingWindowLimiter())
        assert client.get("/api/v1/health").status_code == 200

    assert order[:2] == ["rate_limiter_aclose", "checkpointer_close"]
    assert "dispose_database" in order
    warning_payload = repr(logged_warnings)
    assert "Rate limiter shutdown raised an error" in warning_payload
    assert "RuntimeError" in warning_payload
    assert "supersecret-cred" not in warning_payload
    assert "internal-redis" not in warning_payload


@pytest.mark.asyncio
async def test_lifespan_shutdown_does_not_mask_app_error_or_swallow_cancelled_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DEF-2: Limiter shutdown failure never masks an unwinding exception and re-raises CancelledError."""
    import app.main as main_mod

    cleanup_called = False
    orig_dispose = main_mod.dispose_database

    def _tracked_dispose(eng: Any) -> None:
        nonlocal cleanup_called
        cleanup_called = True
        orig_dispose(eng)

    monkeypatch.setattr(main_mod, "dispose_database", _tracked_dispose)

    # Unwinding exception preserved even when rate_limiter.aclose raises RuntimeError.
    app1 = create_app(settings_override=_c1_settings(tmp_path, name="mask.db"))

    class _BoomBackend(_SpyAsyncBackend):
        async def aclose(self) -> None:
            raise RuntimeError("aclose failed")

    with pytest.raises(ValueError, match="unwinding app failure"):
        async with app1.router.lifespan_context(app1):
            app1.state.rate_limiter = _BoomBackend(InMemorySlidingWindowLimiter())
            raise ValueError("unwinding app failure")
    assert cleanup_called is True

    # External asyncio.CancelledError from aclose propagates instead of being swallowed.
    cleanup_called = False
    app2 = create_app(settings_override=_c1_settings(tmp_path, name="cancel.db"))

    class _CancelBackend(_SpyAsyncBackend):
        async def aclose(self) -> None:
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        async with app2.router.lifespan_context(app2):
            app2.state.rate_limiter = _CancelBackend(InMemorySlidingWindowLimiter())
    assert cleanup_called is True
