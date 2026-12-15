"""Live Redis integration tests executed against a dedicated disposable Redis test instance.

Run explicitly via:
    NEXUS_TEST_REDIS_URL=redis://127.0.0.1:16379/15 pytest tests_live/test_rate_limit_redis_live.py -q
"""

import asyncio
from collections.abc import AsyncIterator
import os
from pathlib import Path
import uuid

from alembic import command
from alembic.config import Config
import httpx
import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from app.core.config import Settings
from app.core.exceptions import RateLimitError, ServiceUnavailableError
from app.core.rate_limit import LeaseRule, RateLimitRule
from app.core.rate_limit_redis import RedisSlidingWindowLimiter
from app.main import create_app


def _live_redis_url() -> str:
    return os.environ.get("NEXUS_TEST_REDIS_URL", "redis://127.0.0.1:16379/15").strip()


@pytest_asyncio.fixture
async def live_redis_prefix() -> AsyncIterator[tuple[str, str]]:
    """Provide an isolated Redis key prefix and clean up only test-owned keys on teardown."""
    url = _live_redis_url()
    prefix = f"nexus:live_test:{uuid.uuid4().hex[:12]}"
    cleanup_client = aioredis.Redis.from_url(url, decode_responses=True, socket_timeout=2.0)
    await cleanup_client.ping()
    try:
        yield url, prefix
    finally:
        cursor = 0
        pattern = f"{prefix}:*"
        while True:
            cursor, keys = await cleanup_client.scan(cursor=cursor, match=pattern, count=200)
            if keys:
                await cleanup_client.delete(*keys)
            if cursor == 0:
                break
        await cleanup_client.aclose()


@pytest.mark.asyncio
async def test_live_redis_sliding_window_atomic_reservation_and_refund(
    live_redis_prefix: tuple[str, str],
) -> None:
    """Verify real Redis sliding-window quota, Lua TIME expiry, atomic multi-key reserve, and refund."""
    url, prefix = live_redis_prefix
    limiter = RedisSlidingWindowLimiter(
        redis_url=url,
        key_prefix=prefix,
        fail_mode="closed",
        app_env="development",
    )
    try:
        # 1. Sliding window enforcement + real TIME expiration (1s window).
        short_rule = RateLimitRule(key="quota:short", limit=2, window_seconds=1)
        await limiter.consume_many((short_rule,))
        await limiter.consume_many((short_rule,))
        with pytest.raises(RateLimitError) as exc_info:
            await limiter.consume_many((short_rule,))
        assert int(exc_info.value.headers["Retry-After"]) >= 1  # type: ignore[index]

        await asyncio.sleep(1.15)
        await limiter.consume_many((short_rule,))

        # 2. Atomic multi-key reservation: full rule B must leave rule A untouched.
        rule_a = RateLimitRule(key="atomic:a", limit=2, window_seconds=30)
        rule_b = RateLimitRule(key="atomic:b", limit=1, window_seconds=30)
        res_ok = await limiter.reserve_many((rule_a, rule_b))
        with pytest.raises(RateLimitError):
            await limiter.reserve_many((rule_a, rule_b))
        # Rule A still has 1/2 remaining!
        await limiter.check_many((rule_a,))

        # 3. Reservation refund immediately restores quota in Redis.
        assert await res_ok.refund_async() is True
        await limiter.consume_many((rule_a, rule_b))
        await limiter.consume_many((rule_a,))
    finally:
        await limiter.aclose()


@pytest.mark.asyncio
async def test_live_redis_distributed_leases_renewal_and_expiry(
    live_redis_prefix: tuple[str, str],
) -> None:
    """Verify lease acquisition across independent instances, renewal, and real TTL expiration."""
    url, prefix = live_redis_prefix
    worker_1 = RedisSlidingWindowLimiter(redis_url=url, key_prefix=prefix, max_leases=10)
    worker_2 = RedisSlidingWindowLimiter(redis_url=url, key_prefix=prefix, max_leases=10)
    try:
        rule = LeaseRule(key="sse:live:u1", limit=2, ttl_seconds=0.35)
        outcomes = await asyncio.gather(
            worker_1.acquire_lease((rule,)),
            worker_2.acquire_lease((rule,)),
            worker_1.acquire_lease((rule,)),
            worker_2.acquire_lease((rule,)),
            return_exceptions=True,
        )
        acquired = [o for o in outcomes if not isinstance(o, BaseException)]
        rejected = [o for o in outcomes if isinstance(o, RateLimitError)]
        assert len(acquired) == 2
        assert len(rejected) == 2
        assert await worker_2.active_lease_count("sse:live:u1") == 2

        # Release one, renew the other past its initial 0.35s TTL.
        await acquired[0].release_async()
        assert await worker_1.active_lease_count("sse:live:u1") == 1

        await asyncio.sleep(0.20)
        assert await acquired[1].renew_async() is True
        await asyncio.sleep(0.22)  # t = 0.42s > original 0.35s TTL; renewed lease remains valid!
        assert await worker_2.active_lease_count("sse:live:u1") == 1

        # Wait past renewed TTL -> expires cleanly in Redis and renew returns False.
        await asyncio.sleep(0.45)
        assert await worker_1.active_lease_count("sse:live:u1") == 0
        assert await acquired[1].renew_async() is False
    finally:
        await worker_1.aclose()
        await worker_2.aclose()


@pytest.mark.asyncio
async def test_live_redis_account_auth_guard_outage_and_recovery(
    live_redis_prefix: tuple[str, str],
) -> None:
    """Verify live cross-instance account serialization, multi-account concurrency, outage, and recovery."""
    url, prefix = live_redis_prefix
    worker_1 = RedisSlidingWindowLimiter(
        redis_url=url,
        key_prefix=prefix,
        auth_lock_ttl_seconds=2.0,
        auth_lock_wait_timeout_seconds=2.0,
        auth_lock_retry_interval_seconds=0.01,
    )
    worker_2 = RedisSlidingWindowLimiter(
        redis_url=url,
        key_prefix=prefix,
        auth_lock_ttl_seconds=2.0,
        auth_lock_wait_timeout_seconds=2.0,
        auth_lock_retry_interval_seconds=0.01,
    )
    down_limiter = RedisSlidingWindowLimiter(
        redis_url="redis://127.0.0.1:16399/15",
        key_prefix=prefix,
        connect_timeout_seconds=0.2,
        socket_timeout_seconds=0.2,
        fail_mode="closed",
        app_env="production",
    )
    try:
        same_active = 0
        same_max = 0

        async def _same_acct(worker: RedisSlidingWindowLimiter) -> None:
            nonlocal same_active, same_max
            async with worker.account_auth_guard("live-lock@example.com"):
                same_active += 1
                same_max = max(same_max, same_active)
                await asyncio.sleep(0.03)
                same_active -= 1

        await asyncio.gather(_same_acct(worker_1), _same_acct(worker_2), _same_acct(worker_1))
        assert same_max == 1

        distinct_active = 0
        distinct_max = 0
        both_in = asyncio.Event()

        async def _diff_acct(worker: RedisSlidingWindowLimiter, email: str) -> None:
            nonlocal distinct_active, distinct_max
            async with worker.account_auth_guard(email):
                distinct_active += 1
                distinct_max = max(distinct_max, distinct_active)
                if distinct_active >= 2:
                    both_in.set()
                await asyncio.wait_for(both_in.wait(), timeout=1.0)
                distinct_active -= 1

        await asyncio.gather(
            _diff_acct(worker_1, "user1@example.com"),
            _diff_acct(worker_2, "user2@example.com"),
        )
        assert distinct_max == 2

        # Outage fails closed (503 ServiceUnavailableError) — never falls back silently to memory.
        with pytest.raises(ServiceUnavailableError):
            await down_limiter.consume_many((RateLimitRule(key="outage", limit=5, window_seconds=60),))
        with pytest.raises(ServiceUnavailableError):
            async with down_limiter.account_auth_guard("live-lock@example.com"):
                pass  # pragma: no cover

        # Recovery / live limiter still works cleanly.
        await worker_1.consume_many((RateLimitRule(key="recovered", limit=2, window_seconds=60),))
    finally:
        await worker_1.aclose()
        await worker_2.aclose()
        await down_limiter.aclose()


@pytest.mark.asyncio
async def test_live_redis_app_startup_shutdown_and_auth_e2e(
    tmp_path: Path,
    live_redis_prefix: tuple[str, str],
) -> None:
    """Verify full FastAPI startup/shutdown and end-to-end auth protection backed by real Redis."""
    url, prefix = live_redis_prefix
    db_file = tmp_path / "live_redis_auth.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    settings = Settings(
        APP_NAME="NEXUS AI Live Redis Test",
        APP_VERSION="0.1.0-test",
        APP_ENV="test",
        DEBUG=False,
        LOG_LEVEL="WARNING",
        API_V1_PREFIX="/api/v1",
        BACKEND_CORS_ORIGINS=["http://localhost:3000"],
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="r8L4mN9pQ2sT6vW1yZ5bD7fH3jK8nP0rS4uW9yA2cE6g",
        JWT_ALGORITHM="HS256",
        RATE_LIMIT_ENABLED=True,
        RATE_LIMIT_BACKEND="redis",
        RATE_LIMIT_REDIS_URL=url,
        RATE_LIMIT_REDIS_KEY_PREFIX=prefix,
        RATE_LIMIT_FAIL_MODE="closed",
        RATE_LIMIT_AUTH_LOGIN_IP=30,
        RATE_LIMIT_AUTH_LOGIN_ACCOUNT=3,
        UVICORN_WORKERS=2,
        _env_file=None,
    )
    app = create_app(settings_override=settings)

    async with app.router.lifespan_context(app):
        assert isinstance(app.state.rate_limiter, RedisSlidingWindowLimiter)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            assert (await aclient.get("/api/v1/health")).status_code == 200

            reg = await aclient.post(
                "/api/v1/auth/register",
                json={
                    "email": "live.user@example.com",
                    "full_name": "Live User",
                    "password": "ValidPass123!",
                },
            )
            assert reg.status_code == 201

            # 6 concurrent valid logins all succeed (never penalized).
            valid_resps = await asyncio.gather(
                *[
                    aclient.post(
                        "/api/v1/auth/login",
                        json={"email": "live.user@example.com", "password": "ValidPass123!"},
                    )
                    for _ in range(6)
                ]
            )
            assert [r.status_code for r in valid_resps] == [200] * 6

            # 5 concurrent invalid logins enforce strict 3/account limit via real Redis Lua + lock.
            bad_resps = await asyncio.gather(
                *[
                    aclient.post(
                        "/api/v1/auth/login",
                        json={"email": "live.user@example.com", "password": "WrongPassword!"},
                    )
                    for _ in range(5)
                ]
            )
            codes = [r.status_code for r in bad_resps]
            assert codes.count(401) == 3
            assert codes.count(429) == 2

    assert app.state.rate_limiter is None
