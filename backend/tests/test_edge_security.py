"""Tests for Phase 12.1 edge & security hardening: headers, HSTS, hosts, 422 sanitization, and body limits."""

import asyncio
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.api.deps import get_rag_service
from app.core.config import Settings
from app.core.middleware import MaxJsonBodySizeMiddleware
from app.main import create_app
from app.rag.embeddings import GeminiEmbeddingService
from app.rag.vector_store import ChromaVectorStore
from app.services.gemini_service import GeminiService
from app.services.rag_service import RAGService


def _prod_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "APP_ENV": "production",
        "DEBUG": False,
        "BACKEND_CORS_ORIGINS": ["https://app.example.com"],
        "ALLOWED_HOSTS": ["api.example.com"],
        "JWT_ALGORITHM": "HS256",
        "JWT_SECRET_KEY": "synthetic-unit-test-only-jwt-signing-secret-key",
        "DATABASE_URL": "postgresql+psycopg://unit_test_user:unit_test_pw@localhost:5432/unit_test_db",
        "BI_READONLY_DATABASE_URL": "postgresql+psycopg://unit_test_ro:unit_test_ro_pw@localhost:5432/unit_test_db",
        "GEMINI_API_KEY": "synthetic-unit-test-gemini-credential",
        "_env_file": None,
    }
    base.update(overrides)
    return base


def _migrated_sqlite_settings(tmp_path: Path, **overrides: object) -> Settings:
    db_file = tmp_path / "edge_sec.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    kwargs: dict[str, object] = {
        "APP_NAME": "NEXUS AI Edge Test",
        "APP_VERSION": "0.1.0-test",
        "APP_ENV": "test",
        "DEBUG": False,
        "LOG_LEVEL": "WARNING",
        "API_V1_PREFIX": "/api/v1",
        "BACKEND_CORS_ORIGINS": ["http://localhost:3000"],
        "DATABASE_URL": db_url,
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-chars",
        "JWT_ALGORITHM": "HS256",
        "ACCESS_TOKEN_EXPIRE_MINUTES": 30,
        "_env_file": None,
    }
    kwargs.update(overrides)
    return Settings(**kwargs)  # type: ignore[arg-type]


# --- 1. Security Headers & HSTS ---


def test_security_headers_attached_and_no_breaking_csp(client: TestClient) -> None:
    """Public endpoints receive safe baseline security headers without a restrictive CSP."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "content-security-policy" not in resp.headers
    assert "strict-transport-security" not in resp.headers
    assert "cache-control" not in resp.headers


def test_cache_control_no_store_on_authenticated_and_auth_responses(tmp_path: Path) -> None:
    """Auth endpoints and Authorization-bearing API requests emit Cache-Control: no-store."""
    settings = _migrated_sqlite_settings(tmp_path)
    app = create_app(settings_override=settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "cachetest@example.com",
                "full_name": "Cache Tester",
                "password": "StrongPass123",
            },
        )
        assert reg.status_code == 201
        assert reg.headers.get("cache-control") == "no-store"

        login = client.post(
            "/api/v1/auth/login",
            json={"email": "cachetest@example.com", "password": "StrongPass123"},
        )
        assert login.status_code == 200
        assert login.headers.get("cache-control") == "no-store"
        token = login.json()["access_token"]

        me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.headers.get("cache-control") == "no-store"


def test_hsts_emitted_only_when_https_configured(test_settings: Settings) -> None:
    """HSTS must remain off by default (even with forged X-Forwarded-Proto) and enable when configured."""
    app_default = create_app(settings_override=test_settings)
    with TestClient(app_default, raise_server_exceptions=False) as default_client:
        spoofed = default_client.get("/health", headers={"X-Forwarded-Proto": "https"})
        assert spoofed.status_code == 200
        assert "strict-transport-security" not in spoofed.headers

    hsts_settings = test_settings.model_copy(
        update={"ENABLE_HSTS": True, "HSTS_MAX_AGE_SECONDS": 31536000}
    )
    app_hsts = create_app(settings_override=hsts_settings)
    with TestClient(app_hsts, raise_server_exceptions=False) as hsts_client:
        resp = hsts_client.get("/health")
        assert resp.status_code == 200
        assert resp.headers.get("strict-transport-security") == "max-age=31536000"


# --- 2. TrustedHostMiddleware & Config Validation ---


def test_trusted_host_allows_local_and_docker_defaults_in_dev(test_settings: Settings) -> None:
    """Default dev/test configuration allows localhost, 127.0.0.1, backend, and testserver, rejecting unknown hosts."""
    dev_settings = Settings(APP_ENV="development", _env_file=None)
    assert dev_settings.effective_allowed_hosts == ["localhost", "127.0.0.1", "backend", "testserver"]

    app = create_app(settings_override=test_settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        for host in ("localhost", "localhost:8000", "127.0.0.1:8000", "backend:8000", "testserver"):
            ok = client.get("/health", headers={"Host": host})
            assert ok.status_code == 200, f"Expected 200 for allowed host '{host}'"

        rejected = client.get("/health", headers={"Host": "evil.attacker.com"})
        assert rejected.status_code == 400
        assert rejected.headers["x-content-type-options"] == "nosniff"
        assert "x-request-id" in rejected.headers


def test_trusted_host_enforces_explicit_hosts_in_production(tmp_path: Path) -> None:
    """Explicit ALLOWED_HOSTS in production permits configured domains and rejects unlisted hosts."""
    db_file = tmp_path / "prod_hosts.db"
    ro_db_file = tmp_path / "prod_hosts_ro.db"
    prod_settings = Settings(
        **_prod_kwargs(
            ALLOWED_HOSTS=["api.nexus.example.com"],
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            BI_READONLY_DATABASE_URL=f"sqlite:///{ro_db_file.as_posix()}",
        )  # type: ignore[arg-type]
    )
    app = create_app(settings_override=prod_settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        allowed = client.get("/health", headers={"Host": "api.nexus.example.com"})
        assert allowed.status_code == 200

        blocked = client.get("/health", headers={"Host": "localhost"})
        assert blocked.status_code == 400


@pytest.mark.parametrize("env_name", ["production", "staging"])
def test_production_and_staging_require_explicit_non_wildcard_allowed_hosts(env_name: str) -> None:
    """Production and staging must reject empty, omitted, or wildcard ALLOWED_HOSTS."""
    with pytest.raises(ValidationError, match="ALLOWED_HOSTS"):
        kwargs = _prod_kwargs(APP_ENV=env_name)
        kwargs.pop("ALLOWED_HOSTS")
        Settings(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="ALLOWED_HOSTS"):
        Settings(**_prod_kwargs(APP_ENV=env_name, ALLOWED_HOSTS=[]))  # type: ignore[arg-type]

    for wildcard in ("*", "*.example.com"):
        with pytest.raises(ValidationError, match="Wildcard ALLOWED_HOSTS"):
            Settings(**_prod_kwargs(APP_ENV=env_name, ALLOWED_HOSTS=[wildcard]))  # type: ignore[arg-type]


def test_allowed_hosts_parsing_and_validation() -> None:
    """ALLOWED_HOSTS supports CSV/JSON formats and rejects malformed host entries."""
    csv_cfg = Settings(
        **_prod_kwargs(ALLOWED_HOSTS="API.Example.com., nexus.example.com ")  # type: ignore[arg-type]
    )
    assert csv_cfg.ALLOWED_HOSTS == ["api.example.com", "nexus.example.com"]

    json_cfg = Settings(
        **_prod_kwargs(ALLOWED_HOSTS='["api.example.com", "admin.example.com"]')  # type: ignore[arg-type]
    )
    assert json_cfg.ALLOWED_HOSTS == ["api.example.com", "admin.example.com"]

    for bad in ("https://api.example.com", "api.example.com:8000", "api.example.com/v1", "foo*bar.com", ""):
        with pytest.raises(ValidationError):
            Settings(APP_ENV="development", ALLOWED_HOSTS=[bad], _env_file=None)


# --- 3. 422 Validation Error Sanitization ---


def test_validation_error_never_echoes_submitted_password_or_input(tmp_path: Path) -> None:
    """422 responses must omit Pydantic 'input' fields so submitted secrets or malformed bodies never leak."""
    settings = _migrated_sqlite_settings(tmp_path)
    app = create_app(settings_override=settings)
    secret_candidate = "WeakSecretOnlyTextNoDigits"
    malformed_secret = '{"email":"user@example.com","password":"MalformedSecretPassword123"'

    with TestClient(app, raise_server_exceptions=False) as client:
        weak_resp = client.post(
            "/api/v1/auth/register",
            json={
                "email": "leakcheck@example.com",
                "full_name": "Leak Checker",
                "password": secret_candidate,
            },
        )
        assert weak_resp.status_code == 422
        assert secret_candidate not in weak_resp.text
        details = weak_resp.json()["error"]["details"]
        assert isinstance(details, list) and len(details) >= 1
        assert all("input" not in item for item in details)

        bad_json_resp = client.post(
            "/api/v1/auth/login",
            content=malformed_secret.encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert bad_json_resp.status_code == 422
        assert "MalformedSecretPassword123" not in bad_json_resp.text
        bad_details = bad_json_resp.json()["error"]["details"]
        assert all("input" not in item for item in bad_details)


# --- 4. Streaming JSON Request Body Limits & Upload Compatibility ---


def test_json_body_limit_returns_413_via_content_length_and_chunked_streams(
    test_settings: Settings,
) -> None:
    """Oversized JSON requests (declared Content-Length or chunked) return 413 without full buffering."""
    capped_settings = test_settings.model_copy(update={"MAX_JSON_BODY_BYTES": 1024})
    app = create_app(settings_override=capped_settings)

    with TestClient(app, raise_server_exceptions=False) as client:
        oversized = {"message": "A" * 1500}
        resp = client.post(
            "/api/v1/auth/login",
            json=oversized,
            headers={"Origin": "http://localhost:3000"},
        )
        assert resp.status_code == 413
        body = resp.json()
        assert body["error"]["code"] == "payload_too_large"
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"

        def chunked_generator() -> Any:
            for _ in range(10):
                yield b'{"data":"' + (b"x" * 200) + b'"}'

        chunked_resp = client.post(
            "/api/v1/auth/login",
            content=chunked_generator(),
            headers={"Content-Type": "application/json"},
        )
        assert chunked_resp.status_code == 413
        assert chunked_resp.json()["error"]["code"] == "payload_too_large"


@pytest.mark.asyncio
async def test_json_body_size_middleware_stops_reading_early_without_buffering() -> None:
    """ASGI size guard must reject oversized Content-Length before receive() and halt chunked streams early."""
    downstream_called = False

    async def dummy_app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal downstream_called
        downstream_called = True
        while True:
            msg = await receive()
            if not msg.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = MaxJsonBodySizeMiddleware(dummy_app, max_bytes=100)

    # Case A: Declared Content-Length > limit must reject without calling receive() at all.
    receive_calls = 0

    async def forbidden_receive() -> dict[str, Any]:
        nonlocal receive_calls
        receive_calls += 1
        return {"type": "http.request", "body": b"x" * 500, "more_body": False}

    sent_a: list[dict[str, Any]] = []
    await middleware(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/auth/login",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", b"500"),
            ],
        },
        forbidden_receive,
        lambda m: asyncio.sleep(0, result=sent_a.append(m)),
    )
    assert receive_calls == 0
    assert downstream_called is False
    assert sent_a[0]["status"] == 413

    # Case B: Chunked stream without Content-Length stops after exceeding 100 bytes (does not read trailing chunks).
    chunks = [
        {"type": "http.request", "body": b"a" * 60, "more_body": True},
        {"type": "http.request", "body": b"b" * 60, "more_body": True},
        {"type": "http.request", "body": b"c" * 5000, "more_body": False},
    ]
    chunk_reads = 0

    async def chunked_receive() -> dict[str, Any]:
        nonlocal chunk_reads
        item = chunks[chunk_reads]
        chunk_reads += 1
        return item

    sent_b: list[dict[str, Any]] = []
    await middleware(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/auth/login",
            "headers": [(b"content-type", b"application/json")],
        },
        chunked_receive,
        lambda m: asyncio.sleep(0, result=sent_b.append(m)),
    )
    assert chunk_reads == 2  # Stopped immediately on chunk #2 (120 > 100), never read 5000-byte chunk #3
    assert sent_b[0]["status"] == 413


def test_multipart_document_upload_not_blocked_by_json_body_limit(tmp_path: Path) -> None:
    """Multipart uploads exceeding MAX_JSON_BODY_BYTES remain governed by MAX_UPLOAD_SIZE_MB."""
    settings = _migrated_sqlite_settings(
        tmp_path,
        MAX_JSON_BODY_BYTES=1024,
        MAX_UPLOAD_SIZE_MB=1,
        GEMINI_API_KEY="synthetic-unit-test-gemini-credential",
        CHROMA_PERSIST_DIRECTORY=str(tmp_path / "chroma"),
    )
    app = create_app(settings_override=settings)

    class _StubEmbeddingClient:
        class _Models:
            @staticmethod
            async def embed_content(**kwargs: Any) -> Any:
                contents = kwargs.get("contents") or []
                return type(
                    "Resp",
                    (),
                    {"embeddings": [type("Emb", (), {"values": [0.1, 0.2, 0.3]})() for _ in contents]},
                )()

        class _Aio:
            models = None  # populated below

        aio = _Aio()
        aio.models = _Models()  # type: ignore[assignment]

    stub_embeddings = GeminiEmbeddingService(
        settings=settings,
        client_factory=lambda _key: _StubEmbeddingClient(),
    )
    stub_rag = RAGService(
        settings=settings,
        embedding_service=stub_embeddings,
        vector_store=ChromaVectorStore(persist_directory=str(tmp_path / "chroma")),
        gemini_service=GeminiService(settings=settings),
    )
    # Bypass API key check on stub client by attaching the fake client directly.
    stub_embeddings._client = _StubEmbeddingClient()  # noqa: SLF001
    app.dependency_overrides[get_rag_service] = lambda: stub_rag

    with TestClient(app, raise_server_exceptions=False) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "uploader@example.com",
                "full_name": "Uploader",
                "password": "StrongPass123",
            },
        )
        assert reg.status_code == 201
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "uploader@example.com", "password": "StrongPass123"},
        )
        token = login.json()["access_token"]

        large_txt_payload = b"Enterprise telemetry row data.\n" * 100  # ~3100 bytes > 1024 MAX_JSON_BODY_BYTES
        upload_resp = client.post(
            "/api/v1/documents/upload",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("metrics.txt", large_txt_payload, "text/plain")},
        )
        assert upload_resp.status_code == 201
        assert upload_resp.json()["filename"] == "metrics.txt"
