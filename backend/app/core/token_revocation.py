"""Server-side JWT access-token revocation backed by Redis (with fail-closed prod/staging behavior)."""

import asyncio
from collections import OrderedDict
from collections.abc import Callable
import hashlib
import math
import threading
import time
from typing import Any, Protocol, runtime_checkable

import redis.asyncio as aioredis
from redis.exceptions import RedisError

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, ServiceUnavailableError, UnauthorizedError
from app.core.logging import get_logger
from app.core.rate_limit import RateLimiterBackend
from app.core.rate_limit_redis import RedisSlidingWindowLimiter

logger = get_logger(__name__)

_PRODUCTION_ENVS = frozenset({"production", "staging"})


def hash_token_jti(jti: str) -> str:
    """Compute a domain-separated SHA-256 hex digest of a JWT `jti` (never storing raw tokens/IDs)."""
    cleaned = jti.strip()
    if not cleaned:
        raise UnauthorizedError("Could not validate credentials.")
    return hashlib.sha256(f"nexus:jwt:revoked:{cleaned}".encode("utf-8")).hexdigest()


def compute_remaining_ttl_seconds(exp: int | float, *, now: float | None = None) -> int:
    """Compute integer remaining lifetime seconds for a token; returns 0 if already expired."""
    current = time.time() if now is None else float(now)
    remaining = float(exp) - current
    if remaining <= 0:
        return 0
    return max(1, math.ceil(remaining))


@runtime_checkable
class TokenRevocationStore(Protocol):
    """Async protocol for checking and recording revoked JWT access tokens by hashed `jti`."""

    async def is_revoked(self, jti: str) -> bool: ...

    async def revoke(self, jti: str, exp: int | float) -> None: ...

    async def aclose(self) -> None: ...


class FailClosedTokenRevocationStore:
    """Fail-closed placeholder used in staging/production when Redis revocation is unconfigured."""

    async def is_revoked(self, jti: str) -> bool:
        _ = hash_token_jti(jti)
        raise ServiceUnavailableError(
            "Authentication revocation service is not configured. Please contact an administrator."
        )

    async def revoke(self, jti: str, exp: int | float) -> None:
        _ = (hash_token_jti(jti), exp)
        raise ServiceUnavailableError(
            "Authentication revocation service is not configured. Please contact an administrator."
        )

    async def aclose(self) -> None:
        return None


class InMemoryTokenRevocationStore:
    """Bounded TTL-pruned in-memory revocation store strictly for single-worker dev/test."""

    def __init__(
        self,
        *,
        max_entries: int = 10000,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_entries = max(10, int(max_entries))
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._revoked: OrderedDict[str, float] = OrderedDict()

    def _prune_expired_locked(self, now: float) -> None:
        expired = [k for k, exp_ts in self._revoked.items() if exp_ts <= now]
        for k in expired:
            del self._revoked[k]

    def tracked_count(self) -> int:
        """Prune expired revocations and return active tracked entry count."""
        with self._lock:
            self._prune_expired_locked(self._clock())
            return len(self._revoked)

    async def is_revoked(self, jti: str) -> bool:
        digest = hash_token_jti(jti)
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            exp_ts = self._revoked.get(digest)
            return exp_ts is not None and exp_ts > now

    async def revoke(self, jti: str, exp: int | float) -> None:
        digest = hash_token_jti(jti)
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            ttl = compute_remaining_ttl_seconds(exp, now=now)
            if ttl <= 0:
                return
            if digest not in self._revoked and len(self._revoked) >= self._max_entries:
                self._revoked.popitem(last=False)
            self._revoked[digest] = float(exp)
            self._revoked.move_to_end(digest)

    async def aclose(self) -> None:
        return None


class RedisTokenRevocationStore:
    """Distributed Redis JWT revocation store storing SHA-256 `jti` digests with remaining-lifetime TTL."""

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        key_prefix: str = "nexus:rl",
        connect_timeout_seconds: float = 2.0,
        socket_timeout_seconds: float = 2.0,
        max_connections: int = 20,
        fail_mode: str = "closed",
        app_env: str = "development",
        client: Any | None = None,
        owns_client: bool | None = None,
    ) -> None:
        self._key_prefix = key_prefix.strip()
        self._connect_timeout = max(0.1, float(connect_timeout_seconds))
        self._socket_timeout = max(0.1, float(socket_timeout_seconds))
        self._operation_timeout = max(0.5, self._connect_timeout + self._socket_timeout + 0.5)
        self._app_env = app_env.strip().lower()
        normalized_fail = fail_mode.strip().lower()
        self._fail_mode = "closed" if self._app_env in _PRODUCTION_ENVS else normalized_fail
        if self._fail_mode not in {"closed", "open"}:
            raise ConfigurationError("Invalid RATE_LIMIT_FAIL_MODE configuration.")

        self._pool: aioredis.ConnectionPool | None = None
        if client is not None:
            self._client: Any = client
            self._owns_client = False if owns_client is None else bool(owns_client)
        else:
            if not redis_url or not redis_url.strip():
                raise ConfigurationError(
                    "RATE_LIMIT_REDIS_URL is required when initializing RedisTokenRevocationStore."
                )
            self._pool = aioredis.ConnectionPool.from_url(
                redis_url.strip(),
                max_connections=max(1, int(max_connections)),
                socket_connect_timeout=self._connect_timeout,
                socket_timeout=self._socket_timeout,
                decode_responses=True,
                health_check_interval=30,
            )
            self._client = aioredis.Redis(connection_pool=self._pool)
            self._owns_client = True if owns_client is None else bool(owns_client)
        self._closed = False

    @classmethod
    def from_settings(cls, settings: Settings) -> "RedisTokenRevocationStore":
        raw_url = (
            settings.RATE_LIMIT_REDIS_URL.get_secret_value()
            if settings.RATE_LIMIT_REDIS_URL is not None
            else None
        )
        return cls(
            redis_url=raw_url,
            key_prefix=settings.RATE_LIMIT_REDIS_KEY_PREFIX,
            connect_timeout_seconds=settings.RATE_LIMIT_REDIS_CONNECT_TIMEOUT_SECONDS,
            socket_timeout_seconds=settings.RATE_LIMIT_REDIS_SOCKET_TIMEOUT_SECONDS,
            max_connections=min(settings.RATE_LIMIT_REDIS_MAX_CONNECTIONS, 25),
            fail_mode=settings.RATE_LIMIT_FAIL_MODE,
            app_env=settings.APP_ENV,
        )

    def _revoked_key(self, jti: str) -> str:
        digest = hash_token_jti(jti)
        return f"{self._key_prefix}:jwt_revoked:{digest}"

    async def is_revoked(self, jti: str) -> bool:
        key = self._revoked_key(jti)
        try:
            exists = await asyncio.wait_for(
                self._client.exists(key),
                timeout=self._operation_timeout,
            )
            return bool(exists)
        except asyncio.CancelledError:
            raise
        except (RedisError, TimeoutError, asyncio.TimeoutError, OSError) as exc:
            logger.warning(
                "Redis JWT revocation lookup failed",
                extra={"error_type": type(exc).__name__, "fail_mode": self._fail_mode},
            )
            if self._fail_mode == "closed":
                raise ServiceUnavailableError(
                    "Authentication revocation service is temporarily unavailable."
                ) from None
            return False

    async def revoke(self, jti: str, exp: int | float) -> None:
        key = self._revoked_key(jti)
        ttl_seconds = compute_remaining_ttl_seconds(exp)
        if ttl_seconds <= 0:
            return
        try:
            await asyncio.wait_for(
                self._client.set(key, "1", ex=ttl_seconds),
                timeout=self._operation_timeout,
            )
        except asyncio.CancelledError:
            raise
        except (RedisError, TimeoutError, asyncio.TimeoutError, OSError) as exc:
            logger.warning(
                "Redis JWT revocation write failed",
                extra={"error_type": type(exc).__name__, "fail_mode": self._fail_mode},
            )
            if self._fail_mode == "closed":
                raise ServiceUnavailableError(
                    "Authentication logout service is temporarily unavailable."
                ) from None

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._owns_client:
            return
        try:
            aclose_client = getattr(self._client, "aclose", None)
            if callable(aclose_client):
                await aclose_client()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Error closing Redis JWT revocation client",
                extra={"error_type": type(exc).__name__},
            )
        finally:
            if self._pool is not None:
                try:
                    aclose_pool = getattr(self._pool, "aclose", None)
                    if callable(aclose_pool):
                        await aclose_pool()
                    else:
                        await self._pool.disconnect(inuse_connections=True)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Error closing Redis JWT revocation pool",
                        extra={"error_type": type(exc).__name__},
                    )


def create_token_revocation_store(
    settings: Settings,
    rate_limiter: RateLimiterBackend | None = None,
) -> TokenRevocationStore:
    """Create the app-scoped JWT revocation store; fail closed in prod/staging without silent memory fallback."""
    if isinstance(rate_limiter, RedisSlidingWindowLimiter):
        return RedisTokenRevocationStore(
            client=rate_limiter._client,
            owns_client=False,
            key_prefix=settings.RATE_LIMIT_REDIS_KEY_PREFIX,
            connect_timeout_seconds=settings.RATE_LIMIT_REDIS_CONNECT_TIMEOUT_SECONDS,
            socket_timeout_seconds=settings.RATE_LIMIT_REDIS_SOCKET_TIMEOUT_SECONDS,
            fail_mode=settings.RATE_LIMIT_FAIL_MODE,
            app_env=settings.APP_ENV,
        )

    if settings.RATE_LIMIT_REDIS_URL is not None:
        return RedisTokenRevocationStore.from_settings(settings)

    if settings.APP_ENV in _PRODUCTION_ENVS:
        logger.warning(
            "Redis is not configured for JWT revocation in production/staging; failing closed without in-memory fallback",
            extra={"environment": settings.APP_ENV},
        )
        return FailClosedTokenRevocationStore()

    return InMemoryTokenRevocationStore(max_entries=settings.RATE_LIMIT_MAX_KEYS)
