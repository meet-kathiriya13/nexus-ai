"""Tests for Phase 4 Gemini AI service, chat endpoints, SSE streaming, usage, and security."""

import asyncio
from collections.abc import AsyncIterator
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
import pytest

from app.api.deps import get_gemini_service
from app.core.config import Settings
from app.main import create_app
from app.services.gemini_service import GeminiService, extract_token_usage

_REGISTER_URL = "/api/v1/auth/register"
_LOGIN_URL = "/api/v1/auth/login"
_CHAT_URL = "/api/v1/chat"
_CHAT_STREAM_URL = "/api/v1/chat/stream"
_AI_HEALTH_URL = "/api/v1/ai/health"


class _FakeAsyncModels:
    """Controllable mock for `google.genai.Client.aio.models`."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.next_response: Any = SimpleNamespace(
            text="Quarterly revenue grew 18% YoY.",
            usage_metadata=SimpleNamespace(
                prompt_token_count=24,
                candidates_token_count=9,
                total_token_count=33,
            ),
        )
        self.next_stream_chunks: list[Any] = [
            SimpleNamespace(text="Hello ", usage_metadata=None),
            SimpleNamespace(
                text="world!",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=12,
                    candidates_token_count=4,
                    total_token_count=16,
                ),
            ),
        ]
        self.raise_error: Exception | None = None
        self.stream_error_after: int | None = None
        self.delay_seconds: float = 0.0

    async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.raise_error is not None:
            raise self.raise_error
        return self.next_response

    async def generate_content_stream(
        self, *, model: str, contents: Any, config: Any
    ) -> AsyncIterator[Any]:
        self.calls.append({"model": model, "contents": contents, "config": config, "stream": True})
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.raise_error is not None and self.stream_error_after is None:
            raise self.raise_error

        async def _iter() -> AsyncIterator[Any]:
            for idx, chunk in enumerate(self.next_stream_chunks):
                if self.stream_error_after is not None and idx >= self.stream_error_after:
                    assert self.raise_error is not None
                    raise self.raise_error
                yield chunk

        return _iter()


class _FakeGenAIClient:
    """Fake `google.genai.Client` exposing `.aio.models`."""

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.models_impl = _FakeAsyncModels()
        self.aio = SimpleNamespace(models=self.models_impl)


def _make_migrated_settings(tmp_path: Path, *, gemini_api_key: str | None, timeout: float = 5.0) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "ai_test.db"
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
        GEMINI_API_KEY=gemini_api_key,
        GEMINI_MODEL="gemini-2.5-flash",
        GEMINI_TIMEOUT_SECONDS=timeout,
        _env_file=None,
    )


def _register_and_login(client: TestClient, email: str, full_name: str = "Test Operator") -> str:
    reg = client.post(
        _REGISTER_URL,
        json={"email": email, "full_name": full_name, "password": "StrongPass123"},
    )
    assert reg.status_code == 201
    login = client.post(
        _LOGIN_URL,
        json={"email": email, "password": "StrongPass123"},
    )
    assert login.status_code == 200
    return str(login.json()["access_token"])


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_raw = line.split(":", 1)[1].strip()
        if event_name:
            events.append((event_name, json.loads(data_raw)))
    return events


def test_ai_health_reports_ready_and_unconfigured_without_leaking_key(tmp_path: Path) -> None:
    """GET /api/v1/ai/health should report configuration state and never expose GEMINI_API_KEY."""
    unconf_settings = _make_migrated_settings(tmp_path / "u", gemini_api_key="CHANGE_ME_YOUR_GEMINI_API_KEY")
    with TestClient(create_app(settings_override=unconf_settings)) as client:
        resp = client.get(_AI_HEALTH_URL)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "unconfigured"
        assert body["api_key_configured"] is False
        assert body["model"] == "gemini-2.5-flash"
        assert "CHANGE_ME" not in resp.text

    ready_settings = _make_migrated_settings(tmp_path / "r", gemini_api_key="fake-secret-gemini-key-xyz")
    with TestClient(create_app(settings_override=ready_settings)) as client:
        resp = client.get(_AI_HEALTH_URL)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ready"
        assert body["api_key_configured"] is True
        assert "fake-secret-gemini-key-xyz" not in resp.text


def test_chat_requires_jwt_authentication(tmp_path: Path) -> None:
    """POST /api/v1/chat and /api/v1/chat/stream must require valid JWT authentication."""
    settings = _make_migrated_settings(tmp_path, gemini_api_key="fake-gemini-key")
    with TestClient(create_app(settings_override=settings)) as client:
        assert client.post(_CHAT_URL, json={"message": "Hello"}).status_code == 401
        assert (
            client.post(
                _CHAT_URL,
                json={"message": "Hello"},
                headers={"Authorization": "Bearer bad.jwt.token"},
            ).status_code
            == 401
        )
        assert client.post(_CHAT_STREAM_URL, json={"message": "Hello"}).status_code == 401


def test_chat_success_returns_structured_response_and_token_usage(tmp_path: Path) -> None:
    """POST /api/v1/chat should return structured text, model name, and token usage."""
    settings = _make_migrated_settings(tmp_path, gemini_api_key="fake-gemini-key")
    fake_clients: list[_FakeGenAIClient] = []

    def _factory(api_key: str) -> _FakeGenAIClient:
        c = _FakeGenAIClient(api_key)
        fake_clients.append(c)
        return c

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_gemini_service] = lambda: GeminiService(
        settings=settings,
        client_factory=_factory,
    )

    with TestClient(app) as client:
        token = _register_and_login(client, "operator@example.com")
        resp = client.post(
            _CHAT_URL,
            json={"message": "Summarize Q3 revenue."},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["message"] == "Quarterly revenue grew 18% YoY."
        assert data["model"] == "gemini-2.5-flash"
        assert data["conversation_id"]
        assert data["usage"] == {
            "available": True,
            "input_tokens": 24,
            "output_tokens": 9,
            "total_tokens": 33,
            "model": "gemini-2.5-flash",
        }
        assert len(fake_clients) == 1
        assert fake_clients[0].api_key == "fake-gemini-key"


def test_token_usage_distinguishes_unavailable_from_zero() -> None:
    """Unavailable metadata must have available=False and None counts, unlike explicit zero counts."""
    unavailable = extract_token_usage(None, model="gemini-2.5-flash")
    assert unavailable.available is False
    assert unavailable.input_tokens is None
    assert unavailable.output_tokens is None
    assert unavailable.total_tokens is None

    zero_usage = extract_token_usage(
        SimpleNamespace(prompt_token_count=0, candidates_token_count=0, total_token_count=0),
        model="gemini-2.5-flash",
    )
    assert zero_usage.available is True
    assert zero_usage.input_tokens == 0
    assert zero_usage.output_tokens == 0
    assert zero_usage.total_tokens == 0


def test_chat_rejects_empty_and_whitespace_messages(tmp_path: Path) -> None:
    """Empty or whitespace-only prompts and history items must fail validation with 422."""
    settings = _make_migrated_settings(tmp_path, gemini_api_key="fake-gemini-key")
    with TestClient(create_app(settings_override=settings)) as client:
        token = _register_and_login(client, "val@example.com")
        headers = {"Authorization": f"Bearer {token}"}

        assert client.post(_CHAT_URL, json={"message": ""}, headers=headers).status_code == 422
        assert client.post(_CHAT_URL, json={"message": "   \n\t  "}, headers=headers).status_code == 422
        assert (
            client.post(
                _CHAT_URL,
                json={
                    "message": "Valid question",
                    "history": [{"role": "user", "content": "   "}],
                },
                headers=headers,
            ).status_code
            == 422
        )


def test_chat_missing_api_key_returns_service_unavailable(tmp_path: Path) -> None:
    """Missing GEMINI_API_KEY should return 503 for both JSON and streaming requests."""
    settings = _make_migrated_settings(tmp_path, gemini_api_key=None)
    with TestClient(create_app(settings_override=settings)) as client:
        token = _register_and_login(client, "nokey@example.com")
        headers = {"Authorization": f"Bearer {token}"}

        json_resp = client.post(_CHAT_URL, json={"message": "Hello"}, headers=headers)
        assert json_resp.status_code == 503
        assert json_resp.json()["error"]["code"] == "service_unavailable"

        stream_resp = client.post(
            _CHAT_URL,
            json={"message": "Hello", "stream": True},
            headers=headers,
        )
        assert stream_resp.status_code == 503


def test_chat_handles_gemini_api_error_without_exposing_secrets(tmp_path: Path) -> None:
    """Upstream Gemini APIError should return sanitized 502 without leaking SDK details."""
    settings = _make_migrated_settings(tmp_path, gemini_api_key="super-secret-key-do-not-leak")
    fake_client = _FakeGenAIClient("super-secret-key-do-not-leak")
    fake_client.models_impl.raise_error = genai_errors.APIError(
        500,
        {"error": {"message": "internal upstream failure with key=super-secret-key-do-not-leak"}},
    )

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_gemini_service] = lambda: GeminiService(
        settings=settings,
        client_factory=lambda _: fake_client,
    )

    with TestClient(app) as client:
        token = _register_and_login(client, "err@example.com")
        resp = client.post(
            _CHAT_URL,
            json={"message": "Run analysis"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 502
        body = resp.json()
        assert body["error"]["code"] == "ai_provider_error"
        assert "super-secret-key-do-not-leak" not in resp.text
        assert "internal upstream failure" not in resp.text


def test_chat_handles_timeout(tmp_path: Path) -> None:
    """Calls exceeding GEMINI_TIMEOUT_SECONDS must return 504 ai_timeout."""
    settings = _make_migrated_settings(tmp_path, gemini_api_key="fake-key", timeout=1.0)
    fake_client = _FakeGenAIClient("fake-key")
    fake_client.models_impl.delay_seconds = 1.25

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_gemini_service] = lambda: GeminiService(
        settings=settings,
        client_factory=lambda _: fake_client,
    )

    with TestClient(app) as client:
        token = _register_and_login(client, "timeout@example.com")
        resp = client.post(
            _CHAT_URL,
            json={"message": "Slow request"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 504
        assert resp.json()["error"]["code"] == "ai_timeout"


def test_chat_maintains_user_isolated_conversation_context_and_system_instruction(
    tmp_path: Path,
) -> None:
    """Conversation context should persist across turns per user and isolate different users."""
    settings = _make_migrated_settings(tmp_path, gemini_api_key="fake-key")
    fake_client = _FakeGenAIClient("fake-key")

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_gemini_service] = lambda: GeminiService(
        settings=settings,
        client_factory=lambda _: fake_client,
    )

    with TestClient(app) as client:
        token_a = _register_and_login(client, "usera@example.com", "User A")
        token_b = _register_and_login(client, "userb@example.com", "User B")

        turn1 = client.post(
            _CHAT_URL,
            json={
                "message": "My company is Acme Corp.",
                "system_instruction": "Answer in executive bullet points.",
            },
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert turn1.status_code == 200
        conv_id = turn1.json()["conversation_id"]

        turn2 = client.post(
            _CHAT_URL,
            json={"message": "What is my company?", "conversation_id": conv_id},
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert turn2.status_code == 200

        # Second call for User A should include turn 1 (user + model) plus current user turn
        second_call = fake_client.models_impl.calls[1]
        assert len(second_call["contents"]) == 3
        assert second_call["contents"][0].role == "user"
        assert second_call["contents"][0].parts[0].text == "My company is Acme Corp."
        assert second_call["contents"][1].role == "model"
        assert second_call["contents"][1].parts[0].text == "Quarterly revenue grew 18% YoY."
        assert second_call["contents"][2].role == "user"
        assert second_call["contents"][2].parts[0].text == "What is my company?"
        assert fake_client.models_impl.calls[0]["config"].system_instruction == (
            "Answer in executive bullet points."
        )

        # User B using the same conversation_id must NOT inherit User A's history
        other_user_turn = client.post(
            _CHAT_URL,
            json={"message": "Who am I?", "conversation_id": conv_id},
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert other_user_turn.status_code == 200
        third_call = fake_client.models_impl.calls[2]
        assert len(third_call["contents"]) == 1


def test_chat_streaming_sse_success_and_safe_stream_error(tmp_path: Path) -> None:
    """Streaming SSE endpoint should emit start/chunk/done events and safe error events on failure."""
    settings = _make_migrated_settings(tmp_path, gemini_api_key="fake-key")
    fake_client = _FakeGenAIClient("fake-key")

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_gemini_service] = lambda: GeminiService(
        settings=settings,
        client_factory=lambda _: fake_client,
    )

    with TestClient(app) as client:
        token = _register_and_login(client, "stream@example.com")
        headers = {"Authorization": f"Bearer {token}"}

        with client.stream(
            "POST",
            _CHAT_URL,
            json={"message": "Stream greeting", "stream": True},
            headers=headers,
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            raw_body = "".join(response.iter_text())

        events = _parse_sse_events(raw_body)
        assert [name for name, _ in events] == ["start", "chunk", "chunk", "done"]
        assert events[1][1] == {"delta": "Hello ", "index": 0}
        assert events[2][1] == {"delta": "world!", "index": 1}
        assert events[3][1]["message"] == "Hello world!"
        assert events[3][1]["usage"]["total_tokens"] == 16

        # Mid-stream API failure should emit sanitized SSE error event without internal message leak
        fake_client.models_impl.stream_error_after = 1
        fake_client.models_impl.raise_error = genai_errors.APIError(
            503,
            {"error": {"message": "secret upstream stack trace"}},
        )
        with client.stream(
            "POST",
            _CHAT_STREAM_URL,
            json={"message": "Trigger stream error"},
            headers=headers,
        ) as err_response:
            assert err_response.status_code == 200
            err_raw = "".join(err_response.iter_text())

        err_events = _parse_sse_events(err_raw)
        assert err_events[-1][0] == "error"
        assert err_events[-1][1]["code"] == "ai_provider_error"
        assert "secret upstream stack trace" not in err_raw


@pytest.mark.asyncio
async def test_stream_stops_cleanly_on_client_disconnect(tmp_path: Path) -> None:
    """ChatService.stream_message should exit early and skip context persistence on disconnect."""
    import uuid
    from app.schemas.ai import ChatRequest
    from app.services.chat_service import ChatService, ConversationContextStore

    settings = _make_migrated_settings(tmp_path, gemini_api_key="fake-key")
    fake_client = _FakeGenAIClient("fake-key")
    gemini = GeminiService(settings=settings, client_factory=lambda _: fake_client)
    store = ConversationContextStore()
    chat_service = ChatService(gemini_service=gemini, context_store=store, settings=settings)

    checks = 0

    async def _is_disconnected() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    user_id = uuid.uuid4()
    frames: list[str] = []
    async for frame in chat_service.stream_message(
        user_id=user_id,
        request=ChatRequest(message="Stream then disconnect", conversation_id="conv-dc"),
        is_disconnected=_is_disconnected,
    ):
        frames.append(frame)

    # Should have start + 1st chunk, then stop before 2nd chunk and before done
    parsed = _parse_sse_events("".join(frames))
    assert [name for name, _ in parsed] == ["start", "chunk"]
    assert store.get_history(str(user_id), "conv-dc") == []


def test_openapi_documents_phase4_ai_endpoints(tmp_path: Path) -> None:
    """OpenAPI schema should document /api/v1/ai/health, /api/v1/chat, and /api/v1/chat/stream."""
    settings = _make_migrated_settings(tmp_path, gemini_api_key=None)
    with TestClient(create_app(settings_override=settings)) as client:
        spec = client.get("/openapi.json").json()
        assert _AI_HEALTH_URL in spec["paths"]
        assert _CHAT_URL in spec["paths"]
        assert _CHAT_STREAM_URL in spec["paths"]
        assert "security" in spec["paths"][_CHAT_URL]["post"]
        assert "security" in spec["paths"][_CHAT_STREAM_URL]["post"]

