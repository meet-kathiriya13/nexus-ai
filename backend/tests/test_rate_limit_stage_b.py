"""Offline unit and integration tests for H-1 Stage B AI, streaming, upload, agent, approval, and MCP protection."""

import asyncio
from collections.abc import AsyncIterator
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import uuid

from alembic import command
from alembic.config import Config
from fastapi import UploadFile
from fastapi.testclient import TestClient
import httpx
from langchain_core.messages import AIMessage
import pytest
from starlette.datastructures import Headers

from app.core.config import Settings
from app.core.exceptions import BadRequestError, RateLimitError
from app.core.rate_limit import (
    InMemorySlidingWindowLimiter,
    LeaseRule,
    RateLimitRule,
    acquire_sse_stream_lease,
)
from app.main import create_app
from app.rag.embeddings import GeminiEmbeddingService
from app.services.agent_service import AgentService
from app.services.chat_service import ConversationContextStore
from app.services.gemini_service import GeminiService
from app.tools.registry import ToolMetadata


class _FakeClock:
    def __init__(self, initial: float = 2000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class _FakeAsyncModels:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.gate: asyncio.Event | None = None
        self.entered: asyncio.Event | None = None
        self.raise_on_stream: Exception | None = None

    async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"type": "generate", "model": model, "config": config})
        return SimpleNamespace(
            text="Synthetic response.",
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
                total_token_count=15,
            ),
        )

    async def generate_content_stream(
        self, *, model: str, contents: Any, config: Any
    ) -> AsyncIterator[Any]:
        self.calls.append({"type": "stream", "model": model, "config": config})
        if self.entered is not None:
            self.entered.set()
        if self.raise_on_stream is not None:
            raise self.raise_on_stream
        if self.gate is not None:
            await self.gate.wait()

        async def _iter() -> AsyncIterator[Any]:
            yield SimpleNamespace(
                text="Chunk 1",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=8,
                    candidates_token_count=3,
                    total_token_count=11,
                ),
            )

        return _iter()

    async def embed_content(self, *, model: str, contents: Any, config: Any) -> Any:
        batch = contents if isinstance(contents, list) else [contents]
        self.calls.append({"type": "embed", "model": model, "count": len(batch)})
        vectors = [SimpleNamespace(values=[0.1, 0.2, 0.3, 0.4]) for _ in batch]
        return SimpleNamespace(embeddings=vectors)


class _FakeGenAIClient:
    def __init__(self, models: _FakeAsyncModels) -> None:
        self.aio = SimpleNamespace(models=models)


class _ScriptedAgentLLM:
    def __init__(self, outputs: list[AIMessage], *, gate: asyncio.Event | None = None, entered: asyncio.Event | None = None) -> None:
        self._outputs = list(outputs)
        self.calls = 0
        self._gate = gate
        self._entered = entered

    def bind_tools(self, _tools: list[Any]) -> "_ScriptedAgentLLM":
        return self

    async def ainvoke(self, _messages: list[Any]) -> AIMessage:
        self.calls += 1
        if self._entered is not None:
            self._entered.set()
        if self._gate is not None:
            await self._gate.wait()
        if self._outputs:
            return self._outputs.pop(0)
        return AIMessage(content="Default done.")


def _stage_b_settings(tmp_path: Path, name: str = "rl_b.db", **overrides: Any) -> Settings:
    db_file = tmp_path / name
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    params: dict[str, Any] = {
        "APP_NAME": "NEXUS AI Stage B Test",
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
        "GEMINI_MAX_OUTPUT_TOKENS": 2048,
        "CHROMA_PERSIST_DIRECTORY": str(tmp_path / "chroma"),
        "_env_file": None,
    }
    params.update(overrides)
    return Settings(**params)


def _register_and_login(
    client: TestClient,
    email: str,
    password: str = "StrongPass123",
) -> tuple[str, dict[str, str]]:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": email.split("@")[0], "password": password},
    )
    assert reg.status_code == 201
    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    data = login.json()
    return data["user"]["id"], {"Authorization": f"Bearer {data['access_token']}"}


def _attach_fake_gemini(app: Any, settings: Settings, models: _FakeAsyncModels, limiter: InMemorySlidingWindowLimiter) -> None:
    app.state.rate_limiter = limiter
    provider = lambda: getattr(app.state, "rate_limiter", None)
    gemini = GeminiService(settings=settings, client_factory=lambda _k: _FakeGenAIClient(models), rate_limiter_provider=provider)
    embeddings = GeminiEmbeddingService(settings=settings, client_factory=lambda _k: _FakeGenAIClient(models), rate_limiter_provider=provider)
    app.state.gemini_service = gemini
    app.state.embedding_service = embeddings
    app.state.rag_service._gemini = gemini
    app.state.rag_service._embeddings = embeddings


def test_chat_user_limits_token_clamping_and_global_gemini_ceiling(tmp_path: Path) -> None:
    """Verify per-user chat limit, user isolation, max_output_tokens clamping, and global Gemini ceiling without double-counting."""
    clock = _FakeClock()
    settings = _stage_b_settings(
        tmp_path,
        GEMINI_MAX_OUTPUT_TOKENS=512,
        RATE_LIMIT_CHAT_USER_RPM=2,
        RATE_LIMIT_CHAT_USER_DAILY=10,
        RATE_LIMIT_GLOBAL_GEMINI_RPM=3,
    )
    app = create_app(settings_override=settings)
    fake_models = _FakeAsyncModels()
    limiter = InMemorySlidingWindowLimiter(max_keys=100, clock=clock)

    with TestClient(app, raise_server_exceptions=False) as client:
        _attach_fake_gemini(app, settings, fake_models, limiter)
        _, hdr_a = _register_and_login(client, "chata@example.com")
        _, hdr_b = _register_and_login(client, "chatb@example.com")
        _, hdr_c = _register_and_login(client, "chatc@example.com")

        # User A sends request asking for 65536 max_output_tokens -> must clamp to 512!
        r1 = client.post(
            "/api/v1/chat",
            json={"message": "Hello 1", "max_output_tokens": 65536},
            headers=hdr_a,
        )
        assert r1.status_code == 200
        assert fake_models.calls[-1]["config"].max_output_tokens == 512

        # User A sends request 2 (global Gemini count should now be 2, NOT 4!)
        r2 = client.post("/api/v1/chat", json={"message": "Hello 2"}, headers=hdr_a)
        assert r2.status_code == 200
        assert len(fake_models.calls) == 2

        # User A hits per-user chat RPM (2/min) BEFORE Gemini is called
        r3 = client.post("/api/v1/chat", json={"message": "Hello 3"}, headers=hdr_a)
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1
        assert len(fake_models.calls) == 2

        # User B still has per-user quota and takes the 3rd global Gemini slot cleanly
        rb = client.post("/api/v1/chat", json={"message": "User B"}, headers=hdr_b)
        assert rb.status_code == 200
        assert len(fake_models.calls) == 3

        # User C has fresh per-user quota, but global Gemini RPM (3/min) is now exhausted -> 429 before calling Gemini!
        rc = client.post("/api/v1/chat", json={"message": "User C"}, headers=hdr_c)
        assert rc.status_code == 429
        assert int(rc.headers["Retry-After"]) >= 1
        assert len(fake_models.calls) == 3

        # Verify stream max_output_tokens clamping after advancing clock
        clock.advance(65.0)
        rs = client.post(
            "/api/v1/chat/stream",
            json={"message": "Stream clamp", "max_output_tokens": 9999},
            headers=hdr_a,
        )
        assert rs.status_code == 200
        assert fake_models.calls[-1]["config"].max_output_tokens == 512


def test_conversation_context_store_lru_ttl_and_active_pin_protection() -> None:
    """Verify bounded ConversationContextStore evicts idle/expired entries while never evicting pinned active turns."""
    clock = _FakeClock()
    store = ConversationContextStore(
        max_messages=4,
        max_conversations=2,
        ttl_seconds=60.0,
        clock=clock,
    )

    store.append_turn(user_id="u1", conversation_id="c1", user_message="m1", assistant_message="a1")
    with store.pin_conversation("u1", "c1"):
        # c2 fills capacity=2 while c1 is pinned active
        store.append_turn(user_id="u1", conversation_id="c2", user_message="m2", assistant_message="a2")
        clock.advance(10.0)
        # c3 arrives when capacity is full -> must evict unpinned c2, NOT pinned c1!
        store.append_turn(user_id="u1", conversation_id="c3", user_message="m3", assistant_message="a3")
        assert len(store.get_history("u1", "c1")) == 2
        assert store.get_history("u1", "c2") == []
        assert len(store.get_history("u1", "c3")) == 2
        # Advance past TTL while c1 stays pinned -> c3 expires, c1 remains intact
        clock.advance(65.0)
        assert store.active_conversation_count() == 1
        assert len(store.get_history("u1", "c1")) == 2


@pytest.mark.asyncio
async def test_sse_stream_concurrency_lease_release_on_success_disconnect_and_failure(
    tmp_path: Path,
) -> None:
    """Verify max concurrent SSE streams per user rejects excess with 429 and always releases leases."""
    clock = _FakeClock()
    settings = _stage_b_settings(
        tmp_path,
        RATE_LIMIT_CHAT_USER_RPM=50,
        RATE_LIMIT_CHAT_MAX_CONCURRENT_STREAMS=2,
        RATE_LIMIT_GLOBAL_GEMINI_RPM=50,
    )
    app = create_app(settings_override=settings)
    fake_models = _FakeAsyncModels()
    limiter = InMemorySlidingWindowLimiter(max_keys=100, clock=clock)

    with TestClient(app, raise_server_exceptions=False) as client:
        _attach_fake_gemini(app, settings, fake_models, limiter)
        uid_a, hdr_a = _register_and_login(client, "ssea@example.com")
        uid_b, hdr_b = _register_and_login(client, "sseb@example.com")

        # 1. Pre-fill 2 concurrent SSE leases for User A -> 3rd stream request immediately gets 429 BEFORE Gemini
        lease1 = await acquire_sse_stream_lease(user_id=uid_a, limiter=limiter, settings=settings)
        lease2 = await acquire_sse_stream_lease(user_id=uid_a, limiter=limiter, settings=settings)
        calls_before = len(fake_models.calls)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            blocked = await aclient.post(
                "/api/v1/chat/stream",
                json={"message": "Excess SSE"},
                headers=hdr_a,
            )
            assert blocked.status_code == 429
            assert int(blocked.headers["Retry-After"]) >= 1
            assert len(fake_models.calls) == calls_before

            # User B is unaffected by User A's concurrent streams
            ok_b = await aclient.post(
                "/api/v1/chat",
                json={"message": "SSE B", "stream": True},
                headers=hdr_b,
            )
            assert ok_b.status_code == 200
            assert await limiter.active_lease_count(f"ai:sse:user:{uid_b}") == 0

        # Release User A's active leases idempotently
        await lease1.release_async()
        await lease1.release_async()  # idempotent check
        await lease2.release_async()
        assert await limiter.active_lease_count(f"ai:sse:user:{uid_a}") == 0

        # 2. Early stream failure (both provider error and pre-first-event failure) releases SSE lease cleanly
        fake_models.raise_on_stream = RuntimeError("boom during stream start")
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            err_resp = await aclient.post(
                "/api/v1/chat/stream",
                json={"message": "Failure stream"},
                headers=hdr_a,
            )
            assert err_resp.status_code == 200
            assert "ai_provider_error" in err_resp.text
        assert await limiter.active_lease_count(f"ai:sse:user:{uid_a}") == 0

        # Also verify failure BEFORE first yielded event releases SSE lease cleanly
        from app.services.chat_service import ChatService

        async def _fail_before_yield(*_args: Any, **_kwargs: Any) -> AsyncIterator[str]:
            raise RuntimeError("boom before first yielded event")
            yield ""  # pragma: no cover

        orig_stream_message = ChatService.stream_message
        ChatService.stream_message = _fail_before_yield  # type: ignore[method-assign]
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
                with pytest.raises(RuntimeError, match="boom before first yielded event"):
                    await aclient.post(
                        "/api/v1/chat/stream",
                        json={"message": "Pre-yield failure"},
                        headers=hdr_a,
                    )
        finally:
            ChatService.stream_message = orig_stream_message  # type: ignore[method-assign]
        assert await limiter.active_lease_count(f"ai:sse:user:{uid_a}") == 0

        # 3. Real concurrent stream disconnect/cancellation releases lease
        fake_models.raise_on_stream = None
        fake_models.gate = asyncio.Event()
        fake_models.entered = asyncio.Event()

        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            async def _open_stream() -> None:
                async with aclient.stream(
                    "POST",
                    "/api/v1/chat/stream",
                    json={"message": "Hold SSE"},
                    headers=hdr_a,
                ) as resp:
                    assert resp.status_code == 200
                    async for _line in resp.aiter_lines():
                        pass

            task = asyncio.create_task(_open_stream())
            await asyncio.wait_for(fake_models.entered.wait(), timeout=2.0)
            assert await limiter.active_lease_count(f"ai:sse:user:{uid_a}") == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.05)
            assert await limiter.active_lease_count(f"ai:sse:user:{uid_a}") == 0


@pytest.mark.asyncio
async def test_agent_limits_concurrent_runs_and_approval_resume_protection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify agent RPM + concurrency caps and approval resume protection preserving HITL integrity."""
    clock = _FakeClock()
    settings = _stage_b_settings(
        tmp_path,
        RATE_LIMIT_AGENT_USER_RPM=4,
        RATE_LIMIT_AGENT_MAX_CONCURRENT_RUNS=2,
        RATE_LIMIT_GLOBAL_GEMINI_RPM=50,
    )
    app = create_app(settings_override=settings)
    limiter = InMemorySlidingWindowLimiter(max_keys=100, clock=clock)

    from app.api.deps import get_agent_service
    from langchain_core.tools import tool

    gate = asyncio.Event()
    entered = asyncio.Event()
    counter = 0

    @tool("sensitive_test_tool")
    def sensitive_test_tool(note: str) -> str:
        """Harmless sensitive tool."""
        nonlocal counter
        counter += 1
        return f"done:{note}"

    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.rate_limiter = limiter
        app.state.tool_registry.register(
            sensitive_test_tool,
            category="test",
            requires_approval=True,
        )
        uid, hdr = _register_and_login(client, "agentb@example.com")

        # Hold 2 concurrent agent runs in flight -> 3rd gets 429 before LLM execution
        slow_llm = _ScriptedAgentLLM(
            [AIMessage(content="Finished")],
            gate=gate,
            entered=entered,
        )
        app.dependency_overrides[get_agent_service] = lambda: AgentService(
            settings=settings,
            tool_registry=app.state.tool_registry,
            context_store=app.state.agent_conversation_store,
            llm_factory=lambda _s: slow_llm,
            checkpointer=app.state.checkpointer,
            conversation_service=app.state.conversation_service,
            approval_service=app.state.approval_service,
            memory_service=app.state.memory_service,
            rate_limiter_provider=lambda: getattr(app.state, "rate_limiter", None),
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            t1 = asyncio.create_task(
                aclient.post("/api/v1/agent/run", json={"message": "run 1"}, headers=hdr)
            )
            t2 = asyncio.create_task(
                aclient.post("/api/v1/agent/run", json={"message": "run 2"}, headers=hdr)
            )
            for _ in range(50):
                if (
                    await limiter.active_lease_count(f"ai:agent:concurrent:user:{uid}") == 2
                    and slow_llm.calls == 2
                ):
                    break
                await asyncio.sleep(0.02)
            assert await limiter.active_lease_count(f"ai:agent:concurrent:user:{uid}") == 2
            assert slow_llm.calls == 2

            # 3rd concurrent run rejected with 429 without invoking slow_llm
            calls_before = slow_llm.calls
            r_conc = await aclient.post("/api/v1/agent/run", json={"message": "run 3"}, headers=hdr)
            assert r_conc.status_code == 429
            assert int(r_conc.headers["Retry-After"]) >= 1
            assert slow_llm.calls == calls_before

            gate.set()
            res1, res2 = await asyncio.gather(t1, t2)
            assert res1.status_code == 200
            assert res2.status_code == 200
            assert await limiter.active_lease_count(f"ai:agent:concurrent:user:{uid}") == 0

            # Now test HITL approval + duplicate replay preserves HITL audit/fingerprint & consumes resume once
            hitl_llm = _ScriptedAgentLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "sensitive_test_tool", "args": {"note": "alpha"}, "id": "call_1"}
                        ],
                    ),
                    AIMessage(content="Resumed cleanly after approval."),
                ]
            )
            app.dependency_overrides[get_agent_service] = lambda: AgentService(
                settings=settings,
                tool_registry=app.state.tool_registry,
                context_store=app.state.agent_conversation_store,
                llm_factory=lambda _s: hitl_llm,
                checkpointer=app.state.checkpointer,
                conversation_service=app.state.conversation_service,
                approval_service=app.state.approval_service,
                memory_service=app.state.memory_service,
                rate_limiter_provider=lambda: getattr(app.state, "rate_limiter", None),
            )

            pause_resp = await aclient.post(
                "/api/v1/agent/run",
                json={"message": "Run sensitive"},
                headers=hdr,
            )
            assert pause_resp.status_code == 200
            approval_id = pause_resp.json()["pending_approval"]["approval_ids"][0]
            assert counter == 0

            # Approve consumes 4th/last agent RPM token (runs 1,2 + pause=3 + resume=4)
            app_resp = await aclient.post(f"/api/v1/approvals/{approval_id}/approve", headers=hdr)
            assert app_resp.status_code == 200
            assert app_resp.json()["resumed"] is True
            assert counter == 1

            # Duplicate approve must hit Agent RPM (or 409 when under limit) and NEVER re-execute tool
            clock.advance(65.0)
            dup_resp = await aclient.post(f"/api/v1/approvals/{approval_id}/approve", headers=hdr)
            assert dup_resp.status_code == 409
            assert counter == 1


@pytest.mark.asyncio
async def test_rag_upload_rate_limits_pre_read_lease_and_cleanup_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify upload frequency limits (incl. reprocess=true), pre-file.read 429, and lease release on failure/cancel."""
    clock = _FakeClock()
    settings = _stage_b_settings(
        tmp_path,
        RATE_LIMIT_UPLOAD_USER_RPM=2,
        RATE_LIMIT_UPLOAD_USER_HOURLY=10,
        RATE_LIMIT_UPLOAD_MAX_CONCURRENT_USER=1,
        RATE_LIMIT_UPLOAD_MAX_CONCURRENT_GLOBAL=2,
        RATE_LIMIT_RAG_SEARCH_USER_RPM=2,
        RATE_LIMIT_MCP_USER_RPM=2,
        RATE_LIMIT_GLOBAL_GEMINI_RPM=50,
    )
    app = create_app(settings_override=settings)
    fake_models = _FakeAsyncModels()
    limiter = InMemorySlidingWindowLimiter(max_keys=100, clock=clock)

    with TestClient(app, raise_server_exceptions=False) as client:
        _attach_fake_gemini(app, settings, fake_models, limiter)
        uid_a, hdr_a = _register_and_login(client, "raga@example.com")
        uid_b, hdr_b = _register_and_login(client, "ragb@example.com")

        # Direct call verifying UploadFile.read is NEVER invoked when concurrent upload lease is already held!
        from app.api.v1.endpoints.rag import upload_document

        held_lease = await limiter.acquire_lease(
            (
                LeaseRule(
                    key=f"rag:upload:concurrent:user:{uid_a}",
                    limit=1,
                    ttl_seconds=60.0,
                ),
            )
        )
        read_called = False

        class _SpyUploadFile(UploadFile):
            async def read(self, size: int = -1) -> bytes:
                nonlocal read_called
                read_called = True
                return await super().read(size)

        spy_file = _SpyUploadFile(
            file=io.BytesIO(b"Nexus upload content"),
            filename="notes.txt",
            headers=Headers({"content-type": "text/plain"}),
        )
        session_factory = app.state.session_factory
        with session_factory() as db:
            from app.services.auth_service import get_user_by_id

            user_a = get_user_by_id(db, uuid.UUID(uid_a))
            assert user_a is not None
            with pytest.raises(RateLimitError):
                await upload_document(
                    file=spy_file,
                    reprocess=False,
                    current_user=user_a,
                    db=db,
                    rag_service=app.state.rag_service,
                    settings=settings,
                    limiter=limiter,
                )
        assert read_called is False
        held_lease.release()

        # Advance past earlier rate-limit call and test reprocess=true counts against upload limits & cleans up on error
        clock.advance(65.0)
        ok_up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("doc1.txt", b"Alpha fact 100", "text/plain")},
            headers=hdr_a,
        )
        assert ok_up.status_code == 201
        assert await limiter.active_lease_count() == 0

        # Invalid/empty upload fails extraction -> must still release upload lease
        bad_up = client.post(
            "/api/v1/documents/upload?reprocess=true",
            files={"file": ("empty.txt", b"   ", "text/plain")},
            headers=hdr_a,
        )
        assert bad_up.status_code == 400
        assert await limiter.active_lease_count() == 0

        # 3rd upload in same minute hits 2/min limit even with reprocess=true
        blocked_up = client.post(
            "/api/v1/documents/upload?reprocess=true",
            files={"file": ("doc2.txt", b"Beta fact 200", "text/plain")},
            headers=hdr_a,
        )
        assert blocked_up.status_code == 429
        assert int(blocked_up.headers["Retry-After"]) >= 1

        # Cancellation during ingestion releases lease cleanly
        async def _slow_ingest(*_args: Any, **_kwargs: Any) -> Any:
            await asyncio.sleep(5)

        monkeypatch.setattr(app.state.rag_service, "ingest_document", _slow_ingest)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            up_task = asyncio.create_task(
                aclient.post(
                    "/api/v1/documents/upload",
                    files={"file": ("doc_b.txt", b"Cancel me", "text/plain")},
                    headers=hdr_b,
                )
            )
            await asyncio.sleep(0.05)
            up_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await up_task
            await asyncio.sleep(0.05)
            assert await limiter.active_lease_count(f"rag:upload:concurrent:user:{uid_b}") == 0

        # RAG Search limit (2/min/user) rejects before embedding/LLM
        calls_before_search = len(fake_models.calls)
        assert client.post("/api/v1/documents/search", json={"query": "Alpha"}, headers=hdr_a).status_code == 200
        assert client.post("/api/v1/documents/search", json={"query": "Alpha"}, headers=hdr_a).status_code == 200
        s_calls = len(fake_models.calls)
        assert s_calls > calls_before_search
        s3 = client.post("/api/v1/documents/search", json={"query": "Alpha"}, headers=hdr_a)
        assert s3.status_code == 429
        assert len(fake_models.calls) == s_calls

        # MCP discovery & health limits (2/min/user)
        assert client.get("/api/v1/mcp/tools", headers=hdr_a).status_code == 200
        assert client.get("/api/v1/mcp/resources", headers=hdr_a).status_code == 200
        m3 = client.get("/api/v1/mcp/prompts", headers=hdr_a)
        assert m3.status_code == 429
        assert int(m3.headers["Retry-After"]) >= 1
        assert client.get("/api/v1/mcp/servers/nexus-business-mcp/health", headers=hdr_b).status_code == 200


@pytest.mark.asyncio
async def test_lease_ttl_expiry_capacity_limit_and_idempotency() -> None:
    """Verify Lease storage bounds, TTL expiration, unique IDs, and idempotent release."""
    clock = _FakeClock()
    limiter = InMemorySlidingWindowLimiter(max_keys=10, max_leases=2, clock=clock)

    l1 = await limiter.acquire_lease((LeaseRule(key="res", limit=5, ttl_seconds=10.0),))
    l2 = await limiter.acquire_lease((LeaseRule(key="res", limit=5, ttl_seconds=10.0),))
    assert l1.lease_id != l2.lease_id
    assert await limiter.active_lease_count() == 2

    # 3rd lease hits max_leases=2 capacity -> fails closed with 429
    with pytest.raises(RateLimitError) as exc_info:
        await limiter.acquire_lease((LeaseRule(key="res", limit=5, ttl_seconds=10.0),))
    assert exc_info.value.status_code == 429

    # Advancing past TTL expires orphaned leases and allows new acquisitions
    clock.advance(11.0)
    assert await limiter.active_lease_count() == 0
    l3 = await limiter.acquire_lease((LeaseRule(key="res", limit=5, ttl_seconds=10.0),))
    assert await limiter.active_lease_count() == 1
    await l3.release_async()
    await l3.release_async()
    assert await limiter.active_lease_count() == 0


# ---------------------------------------------------------------------------
# S-1, S-2, S-3 Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_s1_lease_heartbeat_prevents_premature_expiry_and_resurrection() -> None:
    """S-1: Heartbeat extends active leases past TTL, cleans up on exit/cancel, and never resurrects."""
    # 1. Real monotonic heartbeat keeps lease active >2.5x TTL while blocking concurrent acquisition
    wall_limiter = InMemorySlidingWindowLimiter(max_keys=10, max_leases=10)
    rule = LeaseRule(key="longop", limit=1, ttl_seconds=0.15)
    lease = await wall_limiter.acquire_lease((rule,), start_heartbeat=True)
    lease.start_heartbeat()  # idempotent: must not spawn duplicate task
    first_task = lease.heartbeat_task
    assert first_task is not None
    assert lease.heartbeat_task is first_task

    async with lease:
        # Sleep well beyond initial 0.15s TTL -> heartbeat refreshes at ~0.05s intervals
        await asyncio.sleep(0.32)
        assert await wall_limiter.active_lease_count("longop") == 1
        with pytest.raises(RateLimitError):
            await wall_limiter.acquire_lease((rule,))

    assert lease.released is True
    assert first_task.done() is True
    assert await wall_limiter.active_lease_count("longop") == 0

    # 2. Cancellation while heartbeat is active cleans up slot and stops heartbeat task
    held_task_lease = await wall_limiter.acquire_lease((rule,), start_heartbeat=True)
    hb_task = held_task_lease.heartbeat_task
    assert hb_task is not None

    async def _cancellable_worker() -> None:
        async with held_task_lease:
            await asyncio.sleep(5.0)

    worker = asyncio.create_task(_cancellable_worker())
    await asyncio.sleep(0.05)
    assert await wall_limiter.active_lease_count("longop") == 1
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker
    assert hb_task.done() is True
    assert await wall_limiter.active_lease_count("longop") == 0

    # 3. Released or already-expired leases can NEVER be resurrected by renew_async()
    clock = _FakeClock()
    fake_limiter = InMemorySlidingWindowLimiter(max_keys=10, max_leases=10, clock=clock)
    l_exp = await fake_limiter.acquire_lease((LeaseRule(key="k", limit=1, ttl_seconds=10.0),))
    clock.advance(5.0)
    assert await l_exp.renew_async() is True  # extends to t=15.0
    clock.advance(7.0)  # t=12.0 > original 10.0, still valid!
    assert await fake_limiter.active_lease_count("k") == 1
    clock.advance(4.0)  # t=16.0 > 15.0 -> expired
    assert await l_exp.renew_async() is False
    assert await fake_limiter.renew_lease(l_exp.lease_id or "") is False
    assert await fake_limiter.active_lease_count("k") == 0

    l_rel = await fake_limiter.acquire_lease((LeaseRule(key="k", limit=1, ttl_seconds=10.0),))
    rel_id = l_rel.lease_id or ""
    await l_rel.release_async()
    await l_rel.release_async()  # idempotent
    assert await l_rel.renew_async() is False
    assert await fake_limiter.renew_lease(rel_id) is False


@pytest.mark.asyncio
async def test_s2_concurrent_sse_last_global_slot_returns_http_429_without_start_event_or_double_count(
    tmp_path: Path,
) -> None:
    """S-2: Concurrent SSE requests racing for last global slot admit 1 HTTP 200 and reject rest with HTTP 429 + Retry-After before event: start."""
    clock = _FakeClock()
    settings = _stage_b_settings(
        tmp_path,
        RATE_LIMIT_GLOBAL_GEMINI_RPM=2,
        RATE_LIMIT_CHAT_USER_RPM=20,
        RATE_LIMIT_CHAT_MAX_CONCURRENT_STREAMS=10,
        RATE_LIMIT_AUTH_REGISTER_IP=20,
        RATE_LIMIT_AUTH_REGISTER_IP_BURST=20,
    )
    app = create_app(settings_override=settings)
    fake_models = _FakeAsyncModels()
    limiter = InMemorySlidingWindowLimiter(max_keys=100, clock=clock)

    with TestClient(app, raise_server_exceptions=False) as client:
        _attach_fake_gemini(app, settings, fake_models, limiter)
        users_hdrs = [
            _register_and_login(client, f"s2user{i}@example.com")[1]
            for i in range(5)
        ]

        # Consume 1 global Gemini slot via /chat -> exactly 1 slot left (1/2)
        first = client.post("/api/v1/chat", json={"message": "Warmup"}, headers=users_hdrs[0])
        assert first.status_code == 200
        assert len(fake_models.calls) == 1

        # Launch 5 concurrent SSE requests across 5 users for the single remaining global slot
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            responses = await asyncio.gather(
                *[
                    aclient.post(
                        "/api/v1/chat/stream",
                        json={"message": f"Concurrent SSE {i}"},
                        headers=users_hdrs[i],
                    )
                    for i in range(5)
                ]
            )

        ok_resps = [r for r in responses if r.status_code == 200]
        limited_resps = [r for r in responses if r.status_code == 429]
        assert len(ok_resps) == 1
        assert len(limited_resps) == 4
        assert "event: start" in ok_resps[0].text
        assert "event: done" in ok_resps[0].text
        for rej in limited_resps:
            assert int(rej.headers["Retry-After"]) >= 1
            assert "event: start" not in rej.text
            assert rej.json()["error"]["code"] == "rate_limit_exceeded"

        # Total Gemini SDK calls must be exactly 2 (no double-count, no over-admission)
        assert len(fake_models.calls) == 2

        # Verify single-use reservation refund if stream fails BEFORE Gemini starts
        clock.advance(65.0)
        from app.services.chat_service import ChatService

        async def _abort_before_gemini(*_args: Any, **_kwargs: Any) -> AsyncIterator[str]:
            raise RuntimeError("aborted prior to stream_reply")
            yield ""  # pragma: no cover

        orig_stream_msg = ChatService.stream_message
        ChatService.stream_message = _abort_before_gemini  # type: ignore[method-assign]
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
                with pytest.raises(RuntimeError, match="aborted prior to stream_reply"):
                    await aclient.post(
                        "/api/v1/chat/stream",
                        json={"message": "Cancel before Gemini"},
                        headers=users_hdrs[1],
                    )
        finally:
            ChatService.stream_message = orig_stream_msg  # type: ignore[method-assign]

        # Global quota was refunded so 2 full streams can STILL succeed
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            ok1 = await aclient.post("/api/v1/chat/stream", json={"message": "After refund 1"}, headers=users_hdrs[2])
            ok2 = await aclient.post("/api/v1/chat/stream", json={"message": "After refund 2"}, headers=users_hdrs[3])
            assert ok1.status_code == 200
            assert ok2.status_code == 200
            # Verify single-use reservation guarantees (consume_once / refund mutual exclusion)
            unit_res = await limiter.reserve_many(
                (RateLimitRule(key="s2:unit", limit=1, window_seconds=60),)
            )
            assert unit_res.consume_once() is True
            assert unit_res.consume_once() is False
            assert unit_res.refund() is False


@pytest.mark.asyncio
async def test_s3_approval_resume_secures_quota_against_concurrent_agent_run(
    tmp_path: Path,
) -> None:
    """S-3: Approval resume secures Agent & initial Gemini quota before decide_approval commits, blocking concurrent theft."""
    clock = _FakeClock()
    settings = _stage_b_settings(
        tmp_path,
        RATE_LIMIT_AGENT_USER_RPM=2,
        RATE_LIMIT_AGENT_MAX_CONCURRENT_RUNS=2,
        RATE_LIMIT_GLOBAL_GEMINI_RPM=10,
    )
    app = create_app(settings_override=settings)
    limiter = InMemorySlidingWindowLimiter(max_keys=100, clock=clock)
    exec_counter = 0

    from app.api.deps import get_agent_service
    from langchain_core.tools import tool

    @tool("s3_demo_tool")
    def s3_demo_tool(item: str) -> str:
        """Harmless sensitive demo tool for S-3 race regression test."""
        nonlocal exec_counter
        exec_counter += 1
        return f"executed:{item}"

    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.rate_limiter = limiter
        app.state.tool_registry.register(s3_demo_tool, category="test", requires_approval=True)
        _, hdr = _register_and_login(client, "s3approver@example.com")

        llm = _ScriptedAgentLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "s3_demo_tool", "args": {"item": "invoice-9"}, "id": "call_s3_1"}
                    ],
                ),
                AIMessage(content="Invoice approved and finalized."),
            ]
        )
        app.dependency_overrides[get_agent_service] = lambda: AgentService(
            settings=settings,
            tool_registry=app.state.tool_registry,
            context_store=app.state.agent_conversation_store,
            llm_factory=lambda _s: llm,
            checkpointer=app.state.checkpointer,
            conversation_service=app.state.conversation_service,
            approval_service=app.state.approval_service,
            memory_service=app.state.memory_service,
            rate_limiter_provider=lambda: getattr(app.state, "rate_limiter", None),
        )

        # Turn 1 consumes Agent RPM slot #1 of 2 and pauses for approval
        pause_resp = client.post("/api/v1/agent/run", json={"message": "Run invoice tool"}, headers=hdr)
        assert pause_resp.status_code == 200
        approval_id = pause_resp.json()["pending_approval"]["approval_ids"][0]
        assert exec_counter == 0

        # Duplicate/tampered/concurrent theft simulation:
        # Hook decide_approval so right AFTER approval commits, another /agent/run attempts to steal slot #2 of 2!
        transport = httpx.ASGITransport(app=app)
        concurrent_run_status: list[int] = []
        orig_decide = app.state.approval_service.decide_approval

        async def _racing_decide_approval(*args: Any, **kwargs: Any) -> Any:
            outcome = await orig_decide(*args, **kwargs)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as race_client:
                theft = await race_client.post(
                    "/api/v1/agent/run",
                    json={"message": "Concurrent steal attempt"},
                    headers=hdr,
                )
                concurrent_run_status.append(theft.status_code)
            return outcome

        app.state.approval_service.decide_approval = _racing_decide_approval

        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            app_resp = await aclient.post(f"/api/v1/approvals/{approval_id}/approve", headers=hdr)

        assert app_resp.status_code == 200
        body = app_resp.json()
        assert body["approval"]["approval_status"] == "approved"
        assert body["resumed"] is True
        assert exec_counter == 1
        assert concurrent_run_status == [429]

        # Non-resumable 409 duplicate replay after reset must refund any temporary reservation
        clock.advance(65.0)
        dup_resp = client.post(f"/api/v1/approvals/{approval_id}/approve", headers=hdr)
        assert dup_resp.status_code == 409
        assert exec_counter == 1

        # Verify user still has full 2 Agent RPM slots available because 409 refunded cleanly!
        app.state.approval_service.decide_approval = orig_decide
        llm2 = _ScriptedAgentLLM([AIMessage(content="Ok 1"), AIMessage(content="Ok 2")])
        app.dependency_overrides[get_agent_service] = lambda: AgentService(
            settings=settings,
            tool_registry=app.state.tool_registry,
            context_store=app.state.agent_conversation_store,
            llm_factory=lambda _s: llm2,
            checkpointer=app.state.checkpointer,
            conversation_service=app.state.conversation_service,
            approval_service=app.state.approval_service,
            memory_service=app.state.memory_service,
            rate_limiter_provider=lambda: getattr(app.state, "rate_limiter", None),
        )
        assert client.post("/api/v1/agent/run", json={"message": "Check quota 1"}, headers=hdr).status_code == 200
        assert client.post("/api/v1/agent/run", json={"message": "Check quota 2"}, headers=hdr).status_code == 200
        assert client.post("/api/v1/agent/run", json={"message": "Exceed 3"}, headers=hdr).status_code == 429
