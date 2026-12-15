"""Security tests for Phase 12.4 JWT revocation, /auth/logout, Redis storage, and fail-closed prod."""

import logging
from pathlib import Path
import time
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import jwt
import pytest
from redis.exceptions import RedisError

from app.core.config import Settings
from app.core.security import create_access_token, decode_access_token
from app.core.token_revocation import (
    FailClosedTokenRevocationStore,
    InMemoryTokenRevocationStore,
    RedisTokenRevocationStore,
    compute_remaining_ttl_seconds,
    create_token_revocation_store,
    hash_token_jti,
)
from app.main import create_app


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeAsyncRedisKV:
    """In-memory async Redis stub enforcing TTL expiration cleanly."""

    def __init__(self, clock: _FakeClock | None = None) -> None:
        self._clock = clock or _FakeClock()
        self.data: dict[str, tuple[str, float]] = {}
        self.set_calls: list[tuple[str, str, int | None]] = []

    def _prune(self, key: str) -> None:
        item = self.data.get(key)
        if item is not None and item[1] <= self._clock():
            del self.data[key]

    async def exists(self, key: str) -> int:
        self._prune(key)
        return 1 if key in self.data else 0

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.set_calls.append((key, value, ex))
        exp_ts = self._clock() + float(ex) if ex is not None else float("inf")
        self.data[key] = (value, exp_ts)
        return True

    async def ping(self) -> bool:
        return True

    def register_script(self, _script: str) -> Any:
        return lambda **_kw: None

    async def aclose(self) -> None:
        return None


def _sqlite_auth_settings(tmp_path: Path, **overrides: object) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "phase124_auth.db"
    ro_file = tmp_path / "phase124_auth_ro.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    ro_url = f"sqlite:///{ro_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    kwargs: dict[str, object] = {
        "APP_NAME": "NEXUS AI Auth Revocation Test",
        "APP_VERSION": "0.1.0-test",
        "APP_ENV": "test",
        "DEBUG": False,
        "LOG_LEVEL": "INFO",
        "ALLOWED_HOSTS": ["testserver", "localhost", "127.0.0.1"],
        "BACKEND_CORS_ORIGINS": ["https://app.example.com"],
        "DATABASE_URL": db_url,
        "BI_READONLY_DATABASE_URL": ro_url,
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-chars",
        "JWT_ALGORITHM": "HS256",
        "ACCESS_TOKEN_EXPIRE_MINUTES": 15,
        "GEMINI_API_KEY": "synthetic-unit-test-gemini-credential",
        "_env_file": None,
    }
    kwargs.update(overrides)
    return Settings(**kwargs)  # type: ignore[arg-type]


def _register_and_login(client: TestClient, email: str) -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Revocation Tester", "password": "StrongPass123"},
    )
    assert reg.status_code == 201
    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPass123"},
    )
    assert login.status_code == 200
    return str(login.json()["access_token"])


# --- 1. Hashing, TTL & Store Unit Tests ---


@pytest.mark.asyncio
async def test_redis_revocation_stores_hashed_jti_with_ttl_and_cleans_up_on_expiry() -> None:
    """Revoked tokens are stored via SHA-256 jti digest with positive remaining TTL and auto-expire."""
    clock = _FakeClock(start=1_700_000_000.0)
    fake_redis = _FakeAsyncRedisKV(clock=clock)
    store = RedisTokenRevocationStore(
        client=fake_redis,
        key_prefix="nexus:rl",
        fail_mode="closed",
        app_env="production",
    )

    raw_jti = "b9d8b7d4-1111-4444-8888-1234567890ab"
    expected_hash = hash_token_jti(raw_jti)
    assert raw_jti not in expected_hash

    assert await store.is_revoked(raw_jti) is False

    exp_ts = time.time() + 120.0
    await store.revoke(raw_jti, exp_ts)
    assert len(fake_redis.set_calls) == 1
    stored_key, stored_val, ttl_seconds = fake_redis.set_calls[0]
    assert stored_key == f"nexus:rl:jwt_revoked:{expected_hash}"
    assert raw_jti not in stored_key
    assert stored_val == "1"
    assert ttl_seconds is not None and 115 <= ttl_seconds <= 125

    assert await store.is_revoked(raw_jti) is True

    # Already-expired token writes no Redis entry
    await store.revoke("already-expired-jti", time.time() - 5)
    assert len(fake_redis.set_calls) == 1

    # Idempotent revoke preserves valid TTL without raising
    await store.revoke(raw_jti, exp_ts)
    assert len(fake_redis.set_calls) == 2

    # TTL cleanup in Redis removes expired entry
    clock.advance(float(ttl_seconds) + 1.0)
    assert await store.is_revoked(raw_jti) is False

    # In-memory store also prunes expired entries cleanly
    mem = InMemoryTokenRevocationStore(clock=clock)
    assert compute_remaining_ttl_seconds(clock() + 30.0, now=clock()) == 30
    await mem.revoke("mem-jti-1", clock() + 30.0)
    assert await mem.is_revoked("mem-jti-1") is True
    assert mem.tracked_count() == 1
    clock.advance(31.0)
    assert await mem.is_revoked("mem-jti-1") is False
    assert mem.tracked_count() == 0


# --- 2. HTTP /auth/logout & Token Validation Flow ---


def test_logout_revokes_token_blocks_subsequent_auth_and_hides_secrets(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """POST /api/v1/auth/logout revokes only the active token, rejects reuse (including duplicate logout), and hides JWTs."""
    settings = _sqlite_auth_settings(tmp_path)
    app = create_app(settings_override=settings)
    fake_redis = _FakeAsyncRedisKV(clock=_FakeClock(start=time.time()))

    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.token_revocation_store = RedisTokenRevocationStore(
            client=fake_redis,
            key_prefix="nexus:rl",
            fail_mode="closed",
            app_env="development",
        )

        token_a1 = _register_and_login(client, "alice_rev@example.com")
        token_b = _register_and_login(client, "bob_rev@example.com")
        decoded_a1 = decode_access_token(token_a1, settings)

        # Valid before logout
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token_a1}"}).status_code == 200

        with caplog.at_level(logging.INFO):
            logout_resp = client.post(
                "/api/v1/auth/logout",
                headers={"Authorization": f"Bearer {token_a1}"},
            )

        assert logout_resp.status_code == 200
        assert logout_resp.json()["status"] == "logged_out"
        assert token_a1 not in logout_resp.text
        assert str(decoded_a1["jti"]) not in logout_resp.text
        assert token_a1 not in caplog.text
        assert str(decoded_a1["jti"]) not in caplog.text
        assert "StrongPass123" not in caplog.text

        # Same revoked token cannot authenticate again (neither /me, /agent/tools, nor duplicate /logout)
        me_after = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token_a1}"})
        assert me_after.status_code == 401

        dup_logout = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token_a1}"})
        assert dup_logout.status_code == 401

        # Other user's session remains unaffected
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token_b}"}).status_code == 200

        # Alice logging in again obtains a fresh token (new jti) that works cleanly
        relogin = client.post(
            "/api/v1/auth/login",
            json={"email": "alice_rev@example.com", "password": "StrongPass123"},
        )
        assert relogin.status_code == 200
        token_a2 = str(relogin.json()["access_token"])
        assert token_a2 != token_a1
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token_a2}"}).status_code == 200


def test_logout_and_protected_endpoints_reject_missing_malformed_and_no_jti_tokens(
    tmp_path: Path,
) -> None:
    """Missing, malformed, or jti-less tokens must be rejected with HTTP 401."""
    settings = _sqlite_auth_settings(tmp_path)
    app = create_app(settings_override=settings)

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post("/api/v1/auth/logout").status_code == 401
        assert (
            client.post(
                "/api/v1/auth/logout",
                headers={"Authorization": "Bearer not.a.jwt"},
            ).status_code
            == 401
        )

        # Craft a signed JWT missing the required 'jti' claim
        secret = settings.JWT_SECRET_KEY.get_secret_value()  # type: ignore[union-attr]
        now = int(time.time())
        no_jti_jwt = jwt.encode(
            {"sub": "00000000-0000-0000-0000-000000000001", "type": "access", "iat": now, "exp": now + 60},
            secret,
            algorithm=settings.JWT_ALGORITHM,
        )
        assert (
            client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {no_jti_jwt}"}).status_code
            == 401
        )


# --- 3. Fail-Closed Production/Staging Redis Outage Behavior ---


@pytest.mark.parametrize("env_name", ["production", "staging"])
def test_production_and_staging_never_fall_back_to_memory_revocation(
    tmp_path: Path,
    env_name: str,
) -> None:
    """Production/staging without Redis must return FailClosedTokenRevocationStore (503), never in-memory."""
    prod_settings = _sqlite_auth_settings(
        tmp_path,
        APP_ENV=env_name,
        RATE_LIMIT_BACKEND="memory",
        RATE_LIMIT_REDIS_URL=None,
    )
    store = create_token_revocation_store(prod_settings)
    assert isinstance(store, FailClosedTokenRevocationStore)

    app = create_app(settings_override=prod_settings)
    token, _ = create_access_token(
        subject="00000000-0000-0000-0000-000000000001",
        settings=prod_settings,
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        resp_me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert resp_me.status_code == 503
        assert token not in resp_me.text

        resp_logout = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})
        assert resp_logout.status_code == 503


def test_production_redis_outage_fails_closed_without_leaking_credentials(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Redis outage during revocation check/write in production returns 503 and hides secrets."""
    secret_redis_url = "rediss://:UltraSecretRedisPass!123@redis.example.com:6380/0"
    prod_settings = _sqlite_auth_settings(
        tmp_path,
        APP_ENV="production",
        RATE_LIMIT_BACKEND="redis",
        RATE_LIMIT_REDIS_URL=secret_redis_url,
    )

    class _OutageRedisClient:
        def register_script(self, _script: str) -> Any:
            return lambda **_kw: None

        async def exists(self, _key: str) -> int:
            raise RedisError(f"Failed connecting to {secret_redis_url}")

        async def set(self, _key: str, _val: str, ex: int | None = None) -> bool:
            raise RedisError(f"Failed writing to {secret_redis_url}")

        async def ping(self) -> bool:
            return False

        async def aclose(self) -> None:
            return None

    app = create_app(settings_override=prod_settings)
    token, _ = create_access_token(
        subject="00000000-0000-0000-0000-000000000001",
        settings=prod_settings,
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        # Force closed Redis outage store directly (bypassing rate_limiter for login/me test isolation)
        app.state.token_revocation_store = RedisTokenRevocationStore(
            client=_OutageRedisClient(),
            key_prefix="nexus:rl",
            fail_mode="open",  # Even if 'open' is passed, production enforces 'closed'
            app_env="production",
        )
        with caplog.at_level(logging.WARNING):
            me_resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
            assert me_resp.status_code == 503
            assert "UltraSecretRedisPass!123" not in me_resp.text
            assert token not in me_resp.text

    assert "UltraSecretRedisPass!123" not in caplog.text
    assert token not in caplog.text
