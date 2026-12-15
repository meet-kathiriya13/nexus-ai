"""Offline unit and integration tests for H-1 Stage A rate limiting and auth brute-force protection."""

import asyncio
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import httpx
from pydantic import ValidationError
import pytest
from starlette.requests import Request

from app.core.config import Settings
from app.core.exceptions import RateLimitError
from app.core.rate_limit import (
    InMemorySlidingWindowLimiter,
    RateLimitRule,
    compile_trusted_proxy_networks,
    extract_client_ip,
)
from app.main import create_app


class _FakeClock:
    """Deterministic monotonic clock helper for sliding-window and TTL tests."""

    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _build_migrated_settings(tmp_path: Path, name: str = "rl_test.db", **overrides: Any) -> Settings:
    db_file = tmp_path / name
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    params: dict[str, Any] = {
        "APP_NAME": "NEXUS AI RateLimit Test",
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
        "_env_file": None,
    }
    params.update(overrides)
    return Settings(**params)


def _make_request(
    *,
    peer_host: str | None,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> Request:
    scope: dict[str, Any] = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/api/v1/auth/login",
        "headers": headers or [],
        "client": (peer_host, 54321) if peer_host is not None else None,
        "server": ("testserver", 80),
        "scheme": "http",
    }
    return Request(scope)


def test_rate_limit_config_validation_and_trusted_proxy_cidrs() -> None:
    """Validate RATE_LIMIT_* parsing, CIDR normalization, wildcard rejection, and prod checks."""
    settings = Settings(
        APP_ENV="production",
        DEBUG=False,
        JWT_SECRET_KEY="x9K2mP8qR4vT7wZ1bN5cF3hJ6lM0pS2uV8yA4dE7gI1k",
        DATABASE_URL="postgresql+psycopg://u:p@db:5432/nexus",
        BI_READONLY_DATABASE_URL="postgresql+psycopg://ro_u:ro_p@db:5432/nexus",
        GEMINI_API_KEY="m3N7pQ2rS6tV9xZ1bD4fH8jK0lM5nP7rT2vW6yA9cE3g",
        BACKEND_CORS_ORIGINS=["https://nexus.example.com"],
        ALLOWED_HOSTS=["api.example.com"],
        RATE_LIMIT_TRUSTED_PROXIES=["127.0.0.1", "10.0.0.0/8", "::1"],
        _env_file=None,
    )
    assert settings.RATE_LIMIT_TRUSTED_PROXIES == ["127.0.0.1/32", "10.0.0.0/8", "::1/128"]
    assert settings.RATE_LIMIT_AUTH_LOGIN_IP == 15
    assert settings.RATE_LIMIT_AUTH_LOGIN_ACCOUNT == 5
    assert settings.RATE_LIMIT_AUTH_REGISTER_IP == 5
    assert settings.RATE_LIMIT_AUTH_REGISTER_IP_BURST == 3
    assert settings.RATE_LIMIT_MAX_KEYS == 10000

    for bad_proxy in ("not-an-ip", "999.999.999.999", "0.0.0.0/0", "::/0", "fe80::1%eth0"):
        with pytest.raises(ValidationError):
            Settings(RATE_LIMIT_TRUSTED_PROXIES=[bad_proxy], _env_file=None)

    with pytest.raises(ValidationError):
        Settings(RATE_LIMIT_BACKEND="redis", _env_file=None)  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="RATE_LIMIT_ENABLED"):
        Settings(
            APP_ENV="production",
            DEBUG=False,
            JWT_SECRET_KEY="x9K2mP8qR4vT7wZ1bN5cF3hJ6lM0pS2uV8yA4dE7gI1k",
            DATABASE_URL="postgresql+psycopg://u:p@db:5432/nexus",
            BI_READONLY_DATABASE_URL="postgresql+psycopg://ro_u:ro_p@db:5432/nexus",
            GEMINI_API_KEY="m3N7pQ2rS6tV9xZ1bD4fH8jK0lM5nP7rT2vW6yA9cE3g",
            BACKEND_CORS_ORIGINS=["https://nexus.example.com"],
            ALLOWED_HOSTS=["api.example.com"],
            RATE_LIMIT_ENABLED=False,
            _env_file=None,
        )


def test_extract_client_ip_ignores_spoofed_headers_and_parses_trusted_chain() -> None:
    """Verify untrusted peers cannot spoof X-Forwarded-For, while trusted proxy chains resolve cleanly."""
    trusted = compile_trusted_proxy_networks(["127.0.0.1/32", "10.0.0.0/8", "fd00::/8"])

    # Untrusted peer sending spoofed XFF and X-Real-IP -> must ignore headers
    spoofed_req = _make_request(
        peer_host="198.51.100.42",
        headers=[
            (b"x-forwarded-for", b"203.0.113.99"),
            (b"x-real-ip", b"203.0.113.77"),
        ],
    )
    assert extract_client_ip(spoofed_req, trusted) == "198.51.100.42"
    assert extract_client_ip(spoofed_req, ()) == "198.51.100.42"

    # Trusted proxy appending real client IP after attacker-forged leftmost IP -> stops at first untrusted hop
    proxied_req = _make_request(
        peer_host="127.0.0.1",
        headers=[
            (b"x-forwarded-for", b"1.2.3.4, 203.0.113.88, 10.20.30.40"),
        ],
    )
    assert extract_client_ip(proxied_req, trusted) == "203.0.113.88"

    # Multiple XFF header lines + dual-stack IPv4-mapped peer ::ffff:127.0.0.1
    dual_stack_req = _make_request(
        peer_host="::ffff:127.0.0.1",
        headers=[
            (b"x-forwarded-for", b"9.9.9.9, 198.51.100.7"),
            (b"x-forwarded-for", b"10.1.2.3"),
        ],
    )
    assert extract_client_ip(dual_stack_req, trusted) == "198.51.100.7"

    # Malformed XFF value from trusted proxy falls back safely to peer IP
    malformed_req = _make_request(
        peer_host="127.0.0.1",
        headers=[(b"x-forwarded-for", b"invalid-attacker-string")],
    )
    assert extract_client_ip(malformed_req, trusted) == "127.0.0.1"


def test_login_ip_limit_retry_after_and_cors_exposure(tmp_path: Path) -> None:
    """Verify login IP rate limiting returns HTTP 429, Retry-After, JSON envelope, and CORS header."""
    clock = _FakeClock()
    settings = _build_migrated_settings(
        tmp_path,
        RATE_LIMIT_AUTH_LOGIN_IP=3,
        RATE_LIMIT_AUTH_LOGIN_IP_WINDOW_SECONDS=60,
        RATE_LIMIT_AUTH_LOGIN_ACCOUNT=10,
    )
    app = create_app(settings_override=settings)
    limiter = InMemorySlidingWindowLimiter(max_keys=100, clock=clock)

    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.rate_limiter = limiter
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "ipcheck@example.com",
                "full_name": "IP Check",
                "password": "StrongPass123",
            },
        )
        assert reg.status_code == 201

        for idx in range(3):
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "ipcheck@example.com", "password": "StrongPass123"},
                headers={"Origin": "http://localhost:3000"},
            )
            assert resp.status_code == 200, f"request {idx + 1} failed"

        # 4th login from same IP exceeds 3/min even with valid credentials
        limited = client.post(
            "/api/v1/auth/login",
            json={"email": "ipcheck@example.com", "password": "StrongPass123"},
            headers={"Origin": "http://localhost:3000"},
        )
        assert limited.status_code == 429
        retry_after = int(limited.headers["Retry-After"])
        assert 1 <= retry_after <= 60
        assert "Retry-After" in limited.headers.get("Access-Control-Expose-Headers", "")
        body = limited.json()
        assert body["error"]["code"] == "rate_limit_exceeded"
        assert body["error"]["request_id"]

        # Window expiration restores access
        clock.advance(61.0)
        recovered = client.post(
            "/api/v1/auth/login",
            json={"email": "ipcheck@example.com", "password": "StrongPass123"},
        )
        assert recovered.status_code == 200


@pytest.mark.asyncio
async def test_login_account_failures_block_ip_rotation_preserve_timing_and_allow_other_accounts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 5 failures/15m per account blocks rotating IPs, ignores success, and isolates other users."""
    clock = _FakeClock()
    settings = _build_migrated_settings(
        tmp_path,
        RATE_LIMIT_TRUSTED_PROXIES=["127.0.0.1/32"],
        RATE_LIMIT_AUTH_LOGIN_IP=15,
        RATE_LIMIT_AUTH_LOGIN_ACCOUNT=5,
        RATE_LIMIT_AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS=900,
    )
    app = create_app(settings_override=settings)

    from app.api.v1.endpoints import auth as auth_ep
    from app.services import auth_service

    dummy_checks = 0
    real_verify = auth_service.verify_password

    def _spy_verify(plain: str, hashed: str) -> bool:
        nonlocal dummy_checks
        if hashed == auth_service._DUMMY_ARGON2_HASH:
            dummy_checks += 1
        return real_verify(plain, hashed)

    monkeypatch.setattr(auth_service, "verify_password", _spy_verify)

    auth_calls_after_lock = 0
    real_auth_user = auth_ep.authenticate_user

    def _spy_auth(db: Any, payload: Any) -> Any:
        nonlocal auth_calls_after_lock
        if payload.email == "victim@example.com":
            auth_calls_after_lock += 1
        return real_auth_user(db, payload)

    monkeypatch.setattr(auth_ep, "authenticate_user", _spy_auth)

    with TestClient(app, raise_server_exceptions=False):
        app.state.rate_limiter = InMemorySlidingWindowLimiter(
            max_keys=100,
            trusted_proxies=settings.RATE_LIMIT_TRUSTED_PROXIES,
            clock=clock,
        )
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for email in ("victim@example.com", "colleague@example.com"):
                reg_resp = await client.post(
                    "/api/v1/auth/register",
                    json={"email": email, "full_name": "Test User", "password": "StrongPass123"},
                    headers={"X-Forwarded-For": "203.0.113.1"},
                )
                assert reg_resp.status_code == 201

            # Successful logins do NOT count toward account failure threshold
            for _ in range(7):
                ok_resp = await client.post(
                    "/api/v1/auth/login",
                    json={"email": "colleague@example.com", "password": "StrongPass123"},
                    headers={"X-Forwarded-For": "203.0.113.2"},
                )
                assert ok_resp.status_code == 200

            # Distributed attacker rotates IPs for 5 failed attempts on victim@example.com
            for idx in range(5):
                fail_resp = await client.post(
                    "/api/v1/auth/login",
                    json={"email": "  VICTIM@Example.com ", "password": "WrongPassword!"},
                    headers={"X-Forwarded-For": f"198.51.100.{idx + 10}"},
                )
                assert fail_resp.status_code == 401
                assert fail_resp.json()["error"]["message"] == "Invalid email or password."

            assert auth_calls_after_lock == 5

            # 6th attempt from a brand-new IP is blocked with 429 BEFORE running Argon2 authenticate_user
            blocked = await client.post(
                "/api/v1/auth/login",
                json={"email": "victim@example.com", "password": "StrongPass123"},
                headers={"X-Forwarded-For": "198.51.100.250"},
            )
            assert blocked.status_code == 429
            assert int(blocked.headers["Retry-After"]) >= 1
            assert auth_calls_after_lock == 5

            # Same threshold + generic error parity applies to unknown emails (preserving dummy hash timing)
            for idx in range(5):
                unk_resp = await client.post(
                    "/api/v1/auth/login",
                    json={"email": "ghost@example.com", "password": "WrongPassword!"},
                    headers={"X-Forwarded-For": f"203.0.113.{idx + 50}"},
                )
                assert unk_resp.status_code == 401
                assert unk_resp.json()["error"]["message"] == "Invalid email or password."
            assert dummy_checks == 5

            unk_blocked = await client.post(
                "/api/v1/auth/login",
                json={"email": "ghost@example.com", "password": "WrongPassword!"},
                headers={"X-Forwarded-For": "203.0.113.200"},
            )
            assert unk_blocked.status_code == 429

            # Different account on the same shared corporate IP succeeds normally
            colleague_ok = await client.post(
                "/api/v1/auth/login",
                json={"email": "colleague@example.com", "password": "StrongPass123"},
                headers={"X-Forwarded-For": "198.51.100.250"},
            )
            assert colleague_ok.status_code == 200

            # After 15 minutes pass, victim login recovers
            clock.advance(901.0)
            victim_recovered = await client.post(
                "/api/v1/auth/login",
                json={"email": "victim@example.com", "password": "StrongPass123"},
                headers={"X-Forwarded-For": "198.51.100.250"},
            )
            assert victim_recovered.status_code == 200


@pytest.mark.asyncio
async def test_register_flood_burst_ip_isolation_and_pre_argon2_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify registration enforces burst (3/10m) and hourly (5/h) IP limits before Argon2 hashing."""
    clock = _FakeClock()
    settings = _build_migrated_settings(
        tmp_path,
        RATE_LIMIT_TRUSTED_PROXIES=["127.0.0.1/32"],
        RATE_LIMIT_AUTH_REGISTER_IP=5,
        RATE_LIMIT_AUTH_REGISTER_IP_WINDOW_SECONDS=3600,
        RATE_LIMIT_AUTH_REGISTER_IP_BURST=3,
        RATE_LIMIT_AUTH_REGISTER_IP_BURST_WINDOW_SECONDS=600,
    )
    app = create_app(settings_override=settings)

    from app.services import auth_service

    hash_calls = 0
    real_hash = auth_service.hash_password

    def _spy_hash(password: str) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return real_hash(password)

    monkeypatch.setattr(auth_service, "hash_password", _spy_hash)

    with TestClient(app, raise_server_exceptions=False):
        app.state.rate_limiter = InMemorySlidingWindowLimiter(
            max_keys=100,
            trusted_proxies=settings.RATE_LIMIT_TRUSTED_PROXIES,
            clock=clock,
        )
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # First 3 registrations from IP A succeed within 10-minute burst limit
            for i in range(3):
                resp = await client.post(
                    "/api/v1/auth/register",
                    json={
                        "email": f"user{i}@example.com",
                        "full_name": f"User {i}",
                        "password": "StrongPass123",
                    },
                    headers={"X-Forwarded-For": "203.0.113.10"},
                )
                assert resp.status_code == 201
            assert hash_calls == 3

            # 4th attempt within 10 minutes hits burst 429 BEFORE hash_password (Argon2)
            burst_blocked = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "user3@example.com",
                    "full_name": "User 3",
                    "password": "StrongPass123",
                },
                headers={"X-Forwarded-For": "203.0.113.10"},
            )
            assert burst_blocked.status_code == 429
            assert int(burst_blocked.headers["Retry-After"]) >= 1
            assert hash_calls == 3

            # Independent IP B is completely unaffected
            other_ip = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "other@example.com",
                    "full_name": "Other User",
                    "password": "StrongPass123",
                },
                headers={"X-Forwarded-For": "198.51.100.88"},
            )
            assert other_ip.status_code == 201
            assert hash_calls == 4

            # Advance 11 minutes -> burst window resets, allowing 2 more from IP A (total 5 in 1 hour)
            clock.advance(660.0)
            for i in (4, 5):
                resp = await client.post(
                    "/api/v1/auth/register",
                    json={
                        "email": f"user{i}@example.com",
                        "full_name": f"User {i}",
                        "password": "StrongPass123",
                    },
                    headers={"X-Forwarded-For": "203.0.113.10"},
                )
                assert resp.status_code == 201

            # 6th attempt within 1 hour hits hourly 5/hour cap cleanly
            hourly_blocked = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "user6@example.com",
                    "full_name": "User 6",
                    "password": "StrongPass123",
                },
                headers={"X-Forwarded-For": "203.0.113.10"},
            )
            assert hourly_blocked.status_code == 429
            assert int(hourly_blocked.headers["Retry-After"]) >= 1
            assert hash_calls == 6

            # Advance past 1 hour from first burst -> hourly window resets
            clock.advance(3000.0)
            recovered = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "user7@example.com",
                    "full_name": "User 7",
                    "password": "StrongPass123",
                },
                headers={"X-Forwarded-For": "203.0.113.10"},
            )
            assert recovered.status_code == 201


@pytest.mark.asyncio
async def test_limiter_key_capacity_ttl_cleanup_concurrency_and_app_isolation(tmp_path: Path) -> None:
    """Verify bounded key capacity fails safely, TTL prunes expired keys, and apps are isolated."""
    clock = _FakeClock()
    limiter = InMemorySlidingWindowLimiter(max_keys=3, clock=clock)

    # Fill capacity to max_keys=3
    for i in range(3):
        await limiter.consume_many((RateLimitRule(key=f"k:{i}", limit=5, window_seconds=60),))
    assert limiter.active_key_count() == 3

    # 4th new key fails safely without growing past max_keys=3 or evicting active keys
    with pytest.raises(RateLimitError) as exc_info:
        await limiter.consume_many((RateLimitRule(key="k:overflow", limit=5, window_seconds=60),))
    assert exc_info.value.status_code == 429
    assert int(exc_info.value.headers["Retry-After"]) >= 1  # type: ignore[index]
    assert limiter.active_key_count() == 3

    # Existing key keeps counting up to limit (proving it was not evicted)
    for _ in range(4):
        await limiter.consume_many((RateLimitRule(key="k:0", limit=5, window_seconds=60),))
    with pytest.raises(RateLimitError):
        await limiter.consume_many((RateLimitRule(key="k:0", limit=5, window_seconds=60),))

    # Advance past TTL -> expired keys prune cleanly and new keys succeed
    clock.advance(65.0)
    assert limiter.active_key_count() == 0
    await limiter.consume_many((RateLimitRule(key="k:fresh", limit=5, window_seconds=60),))

    # Concurrent asyncio requests enforce exact sliding window without over-admission
    conc_limiter = InMemorySlidingWindowLimiter(max_keys=20, clock=clock)
    results = await asyncio.gather(
        *[
            conc_limiter.consume_many((RateLimitRule(key="conc", limit=4, window_seconds=60),))
            for _ in range(10)
        ],
        return_exceptions=True,
    )
    ok_count = sum(1 for r in results if r is None)
    err_count = sum(1 for r in results if isinstance(r, RateLimitError))
    assert ok_count == 4
    assert err_count == 6

    # Two separate create_app instances must maintain isolated limiter state
    s1 = _build_migrated_settings(tmp_path, "app1.db", RATE_LIMIT_AUTH_LOGIN_IP=2)
    s2 = _build_migrated_settings(tmp_path, "app2.db", RATE_LIMIT_AUTH_LOGIN_IP=2)
    app1 = create_app(settings_override=s1)
    app2 = create_app(settings_override=s2)

    with TestClient(app1, raise_server_exceptions=False) as c1, TestClient(
        app2, raise_server_exceptions=False
    ) as c2:
        for _ in range(2):
            assert c1.post("/api/v1/auth/login", json={"email": "a@b.com", "password": "x"}).status_code == 401
        assert c1.post("/api/v1/auth/login", json={"email": "a@b.com", "password": "x"}).status_code == 429
        # App 2 unaffected by App 1 hitting 429
        assert c2.post("/api/v1/auth/login", json={"email": "a@b.com", "password": "x"}).status_code == 401
