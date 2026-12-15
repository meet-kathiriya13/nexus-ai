"""Tests for Phase 2 FastAPI foundation: config, health, versioning, CORS, and errors."""

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.main import create_app


def test_root_endpoint(client: TestClient) -> None:
    """GET / should return service metadata and API v1 discovery prefix."""
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "NEXUS AI Test"
    assert payload["version"] == "0.1.0-test"
    assert payload["environment"] == "test"
    assert payload["status"] == "operational"
    assert payload["api_v1_prefix"] == "/api/v1"
    assert payload["docs_url"] == "/docs"


def test_health_endpoint(client: TestClient) -> None:
    """GET /health should return healthy status and UTC timestamp."""
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["service"] == "NEXUS AI Test"
    assert "timestamp" in payload


def test_api_v1_index_and_health(client: TestClient) -> None:
    """Versioned /api/v1 endpoints should be reachable and return structured metadata."""
    index_response = client.get("/api/v1/")
    assert index_response.status_code == 200
    index_payload = index_response.json()
    assert index_payload["api_version"] == "v1"
    assert index_payload["health_endpoint"] == "/api/v1/health"

    health_response = client.get("/api/v1/health")
    assert health_response.status_code == 200
    assert health_response.json()["status"] == "healthy"


def test_request_id_header_is_propagated_and_generated(client: TestClient) -> None:
    """Middleware should echo provided X-Request-ID or generate a UUID when absent."""
    generated = client.get("/health")
    assert "X-Request-ID" in generated.headers
    assert len(generated.headers["X-Request-ID"]) > 0

    custom_id = "req-test-12345"
    echoed = client.get("/health", headers={"X-Request-ID": custom_id})
    assert echoed.headers["X-Request-ID"] == custom_id


def test_cors_allows_configured_origin_and_blocks_unknown_origin(client: TestClient) -> None:
    """CORS should allow localhost:3000 and omit Access-Control-Allow-Origin for unknown origins."""
    allowed = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert allowed.headers.get("access-control-allow-credentials") == "true"

    blocked = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in blocked.headers


def test_not_found_returns_structured_error(client: TestClient) -> None:
    """Unknown routes should return the standard structured error envelope."""
    response = client.get("/api/v1/nonexistent")
    assert response.status_code == 404
    body = response.json()
    assert "error" in body
    assert body["error"]["code"] == "http_404"
    assert body["error"]["request_id"]


def test_custom_and_unhandled_errors_do_not_leak_internals(test_settings: Settings) -> None:
    """Handled domain errors return custom codes; unhandled errors hide raw stack details when DEBUG=False."""
    app = create_app(settings_override=test_settings)

    @app.get("/_test/bad-request")
    async def trigger_bad_request() -> None:
        raise BadRequestError("Invalid business parameter", details={"field": "quarter"})

    @app.get("/_test/crash")
    async def trigger_crash() -> None:
        raise RuntimeError("sensitive internal connection string")

    with TestClient(app, raise_server_exceptions=False) as local_client:
        bad_resp = local_client.get("/_test/bad-request")
        assert bad_resp.status_code == 400
        assert bad_resp.json()["error"]["code"] == "bad_request"
        assert bad_resp.json()["error"]["details"] == {"field": "quarter"}

        crash_resp = local_client.get("/_test/crash")
        assert crash_resp.status_code == 500
        crash_body = crash_resp.json()["error"]
        assert crash_body["code"] == "internal_server_error"
        assert "details" not in crash_body
        assert "sensitive" not in crash_body["message"]


def test_settings_load_secrets_from_environment_only(monkeypatch: object) -> None:
    """Settings must not contain hardcoded secrets and must parse env values properly."""
    default_settings = Settings(_env_file=None)
    assert default_settings.JWT_SECRET_KEY is None
    assert default_settings.GEMINI_API_KEY is None
    assert default_settings.DATABASE_URL is None

    monkeypatch.setenv("JWT_SECRET_KEY", "super-secret-env-value")  # type: ignore[attr-defined]
    monkeypatch.setenv("BACKEND_CORS_ORIGINS", "http://localhost:3000,http://localhost:3001")  # type: ignore[attr-defined]
    monkeypatch.setenv("API_V1_PREFIX", "api/v1/")  # type: ignore[attr-defined]

    loaded = Settings(_env_file=None)
    assert loaded.JWT_SECRET_KEY is not None
    assert loaded.JWT_SECRET_KEY.get_secret_value() == "super-secret-env-value"
    assert loaded.BACKEND_CORS_ORIGINS == ["http://localhost:3000", "http://localhost:3001"]
    assert loaded.API_V1_PREFIX == "/api/v1"

    monkeypatch.setenv("BACKEND_CORS_ORIGINS", '["http://localhost:3000"]')  # type: ignore[attr-defined]
    loaded_json = Settings(_env_file=None)
    assert loaded_json.BACKEND_CORS_ORIGINS == ["http://localhost:3000"]

