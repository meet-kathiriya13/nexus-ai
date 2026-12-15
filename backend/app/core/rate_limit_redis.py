"""Redis-backed distributed sliding-window rate limiter using redis.asyncio and atomic Lua scripts."""

import asyncio
from collections.abc import AsyncIterator, Sequence
import contextlib
import hashlib
import math
from typing import Any
import uuid

import redis.asyncio as aioredis
from redis.exceptions import RedisError

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, RateLimitError, ServiceUnavailableError
from app.core.logging import get_logger
from app.core.rate_limit import (
    AcquiredLease,
    IPNetwork,
    LeaseRule,
    RateLimitReservation,
    RateLimitRule,
    compile_trusted_proxy_networks,
)

logger = get_logger(__name__)

_PRODUCTION_ENVS = frozenset({"production", "staging"})

# ---------------------------------------------------------------------------
# Atomic Sliding-Window Lua Scripts (authoritative clock: Redis TIME)
# ---------------------------------------------------------------------------

SW_CHECK = """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local max_retry = 0
local fail_group = -1

for i = 1, #KEYS do
    local base = (i - 1) * 3
    local limit = tonumber(ARGV[base + 1])
    local window_ms = tonumber(ARGV[base + 2])
    local group_idx = tonumber(ARGV[base + 3])
    local key = KEYS[i]
    local cutoff_ms = now_ms - window_ms
    local min_score = '(' .. tostring(cutoff_ms)
    local count = redis.call('ZCOUNT', key, min_score, '+inf')
    if count >= limit then
        local oldest = redis.call('ZRANGEBYSCORE', key, min_score, '+inf', 'WITHSCORES', 'LIMIT', 0, 1)
        local wait_s = 1
        if oldest[2] ~= nil then
            local wait_ms = tonumber(oldest[2]) + window_ms - now_ms
            wait_s = math.max(1, math.ceil(wait_ms / 1000))
        end
        if fail_group == -1 then
            fail_group = group_idx
        end
        if wait_s > max_retry then
            max_retry = wait_s
        end
    end
end

if max_retry > 0 then
    return {0, max_retry, fail_group}
end
return {1, 0, -1}
"""

_SW_WRITE_PREFIX = """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local nonce = ARGV[1]
local max_retry = 0
local fail_group = -1

for i = 1, #KEYS do
    local base = 1 + (i - 1) * 3
    local limit = tonumber(ARGV[base + 1])
    local window_ms = tonumber(ARGV[base + 2])
    local group_idx = tonumber(ARGV[base + 3])
    local key = KEYS[i]
    local cutoff_ms = now_ms - window_ms
    redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff_ms)
    local count = redis.call('ZCARD', key)
    if count >= limit then
        local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
        local wait_s = 1
        if oldest[2] ~= nil then
            local wait_ms = tonumber(oldest[2]) + window_ms - now_ms
            wait_s = math.max(1, math.ceil(wait_ms / 1000))
        end
        if fail_group == -1 then
            fail_group = group_idx
        end
        if wait_s > max_retry then
            max_retry = wait_s
        end
    else
        local pttl = redis.call('PTTL', key)
        if count > 0 and pttl == -1 then
            redis.call('PEXPIRE', key, math.max(window_ms, 1000))
        end
    end
end

if max_retry > 0 then
    return {0, max_retry, fail_group}
end
"""

SW_CONSUME = (
    _SW_WRITE_PREFIX
    + """
for i = 1, #KEYS do
    local base = 1 + (i - 1) * 3
    local window_ms = tonumber(ARGV[base + 2])
    local key = KEYS[i]
    local member = tostring(now_ms) .. ':' .. nonce .. ':' .. tostring(i)
    redis.call('ZADD', key, now_ms, member)
    local pttl = redis.call('PTTL', key)
    local target_ttl = math.max(window_ms, 1000)
    if pttl > target_ttl then
        target_ttl = pttl
    end
    redis.call('PEXPIRE', key, target_ttl)
end
return {1, 0, -1}
"""
)

SW_RESERVE = (
    _SW_WRITE_PREFIX
    + """
local res = {1, 0, -1}
for i = 1, #KEYS do
    local base = 1 + (i - 1) * 3
    local window_ms = tonumber(ARGV[base + 2])
    local key = KEYS[i]
    local member = tostring(now_ms) .. ':' .. nonce .. ':' .. tostring(i)
    redis.call('ZADD', key, now_ms, member)
    local pttl = redis.call('PTTL', key)
    local target_ttl = math.max(window_ms, 1000)
    if pttl > target_ttl then
        target_ttl = pttl
    end
    redis.call('PEXPIRE', key, target_ttl)
    res[3 + i] = member
end
return res
"""
)

SW_REFUND = """
local removed = 0
for i = 1, #KEYS do
    removed = removed + redis.call('ZREM', KEYS[i], ARGV[i])
end
return removed
"""

SW_RECORD = """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local key = KEYS[1]
local window_ms = tonumber(ARGV[1])
local nonce = ARGV[2]
local cutoff_ms = now_ms - window_ms
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff_ms)
local member = tostring(now_ms) .. ':' .. nonce .. ':1'
redis.call('ZADD', key, now_ms, member)
local pttl = redis.call('PTTL', key)
local target_ttl = math.max(window_ms, 1000)
if pttl > target_ttl then
    target_ttl = pttl
end
redis.call('PEXPIRE', key, target_ttl)
return redis.call('ZCARD', key)
"""

LEASE_ACQUIRE = """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local global_key = KEYS[1]
local meta_key = KEYS[2]
local lease_id = ARGV[1]
local max_leases = tonumber(ARGV[2])
local max_ttl_ms = math.max(1, math.floor(tonumber(ARGV[3])))

if redis.call('EXISTS', meta_key) == 1 then
    return {0, 1, -2}
end

redis.call('ZREMRANGEBYSCORE', global_key, '-inf', now_ms)
if redis.call('ZCARD', global_key) >= max_leases then
    return {0, 5, -1}
end

local max_retry = 0
local fail_idx = -1
for i = 3, #KEYS do
    local key = KEYS[i]
    local limit = tonumber(ARGV[1 + i])
    redis.call('ZREMRANGEBYSCORE', key, '-inf', now_ms)
    local count = redis.call('ZCARD', key)
    if count >= limit then
        local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
        local wait_s = 5
        if oldest[2] ~= nil then
            local wait_ms = tonumber(oldest[2]) - now_ms
            wait_s = math.max(1, math.min(30, math.ceil(wait_ms / 1000)))
        end
        if fail_idx == -1 then
            fail_idx = i - 3
        end
        if wait_s > max_retry then
            max_retry = wait_s
        end
    end
end

if max_retry > 0 then
    return {0, max_retry, fail_idx}
end

local expires_at_ms = now_ms + max_ttl_ms
local bucket_count = #KEYS - 2
redis.call('HSET', meta_key, 'token', lease_id, 'ttl_ms', max_ttl_ms, 'expires_at_ms', expires_at_ms, 'kcount', bucket_count)
for i = 3, #KEYS do
    local j = i - 2
    redis.call('HSET', meta_key, 'k_' .. tostring(j), KEYS[i])
end
redis.call('PEXPIRE', meta_key, max_ttl_ms)

redis.call('ZADD', global_key, expires_at_ms, lease_id)
local g_pttl = redis.call('PTTL', global_key)
if g_pttl < max_ttl_ms then
    redis.call('PEXPIRE', global_key, max_ttl_ms)
end

for i = 3, #KEYS do
    local key = KEYS[i]
    redis.call('ZADD', key, expires_at_ms, lease_id)
    local b_pttl = redis.call('PTTL', key)
    if b_pttl < max_ttl_ms then
        redis.call('PEXPIRE', key, max_ttl_ms)
    end
end

return {1, 0, -1}
"""

LEASE_RENEW = """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local global_key = KEYS[1]
local meta_key = KEYS[2]
local expected_token = ARGV[1]

local token = redis.call('HGET', meta_key, 'token')
if not token or token ~= expected_token then
    return 0
end

local expires_at_ms = tonumber(redis.call('HGET', meta_key, 'expires_at_ms'))
local ttl_ms = tonumber(redis.call('HGET', meta_key, 'ttl_ms'))
if not expires_at_ms or not ttl_ms or expires_at_ms <= now_ms then
    local kcount = tonumber(redis.call('HGET', meta_key, 'kcount') or '0')
    for j = 1, kcount do
        local bkey = redis.call('HGET', meta_key, 'k_' .. tostring(j))
        if bkey then
            redis.call('ZREM', bkey, expected_token)
        end
    end
    redis.call('ZREM', global_key, expected_token)
    redis.call('DEL', meta_key)
    return 0
end

local new_expires = now_ms + ttl_ms
redis.call('HSET', meta_key, 'expires_at_ms', new_expires)
redis.call('PEXPIRE', meta_key, ttl_ms)

redis.call('ZADD', global_key, new_expires, expected_token)
local g_pttl = redis.call('PTTL', global_key)
if g_pttl < ttl_ms then
    redis.call('PEXPIRE', global_key, ttl_ms)
end

local kcount = tonumber(redis.call('HGET', meta_key, 'kcount') or '0')
for j = 1, kcount do
    local bkey = redis.call('HGET', meta_key, 'k_' .. tostring(j))
    if bkey then
        redis.call('ZADD', bkey, new_expires, expected_token)
        local b_pttl = redis.call('PTTL', bkey)
        if b_pttl < ttl_ms then
            redis.call('PEXPIRE', bkey, ttl_ms)
        end
    end
end
return 1
"""

LEASE_RELEASE = """
local global_key = KEYS[1]
local meta_key = KEYS[2]
local expected_token = ARGV[1]

local token = redis.call('HGET', meta_key, 'token')
if not token or token ~= expected_token then
    return 0
end

local kcount = tonumber(redis.call('HGET', meta_key, 'kcount') or '0')
for j = 1, kcount do
    local bkey = redis.call('HGET', meta_key, 'k_' .. tostring(j))
    if bkey then
        redis.call('ZREM', bkey, expected_token)
    end
end
redis.call('ZREM', global_key, expected_token)
redis.call('DEL', meta_key)
return 1
"""

LEASE_COUNT = """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local target_key = KEYS[1]
redis.call('ZREMRANGEBYSCORE', target_key, '-inf', now_ms)
return redis.call('ZCARD', target_key)
"""

AUTH_LOCK_ACQUIRE = """
local ttl_ms = math.max(1, math.floor(tonumber(ARGV[2])))
local ok = redis.call('SET', KEYS[1], ARGV[1], 'NX', 'PX', ttl_ms)
if ok then
    return 1
end
return 0
"""

AUTH_LOCK_RELEASE = """
local current = redis.call('GET', KEYS[1])
if current and current == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


class RedisSlidingWindowLimiter:
    """Distributed async sliding-window rate limiter backed by Redis ZSETs and atomic Lua scripts."""

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        key_prefix: str = "nexus:rl",
        connect_timeout_seconds: float = 2.0,
        socket_timeout_seconds: float = 2.0,
        max_connections: int = 50,
        max_leases: int = 10000,
        auth_lock_ttl_seconds: float = 10.0,
        auth_lock_wait_timeout_seconds: float = 5.0,
        auth_lock_retry_interval_seconds: float = 0.02,
        fail_mode: str = "closed",
        app_env: str = "development",
        trusted_proxies: Sequence[str] = (),
        client: Any | None = None,
    ) -> None:
        self._key_prefix = key_prefix.strip()
        self._connect_timeout = max(0.1, float(connect_timeout_seconds))
        self._socket_timeout = max(0.1, float(socket_timeout_seconds))
        self._operation_timeout = max(0.5, self._connect_timeout + self._socket_timeout + 0.5)
        self._max_connections = max(1, int(max_connections))
        self._max_leases = max(1, int(max_leases))
        self._auth_lock_ttl_ms = max(1, math.floor(max(0.05, float(auth_lock_ttl_seconds)) * 1000))
        self._auth_lock_wait_timeout = max(0.05, float(auth_lock_wait_timeout_seconds))
        self._auth_lock_retry_interval = max(0.005, float(auth_lock_retry_interval_seconds))
        self._app_env = app_env.strip().lower()
        normalized_fail_mode = fail_mode.strip().lower()
        self._fail_mode = "closed" if self._app_env in _PRODUCTION_ENVS else normalized_fail_mode
        if self._fail_mode not in {"closed", "open"}:
            raise ConfigurationError("Invalid RATE_LIMIT_FAIL_MODE configuration.")
        self._trusted_networks = compile_trusted_proxy_networks(trusted_proxies)

        self._pool: aioredis.ConnectionPool | None = None
        self._owns_client = client is None
        if client is not None:
            self._client: Any = client
        else:
            if not redis_url or not redis_url.strip():
                raise ConfigurationError(
                    "RATE_LIMIT_REDIS_URL is required when initializing RedisSlidingWindowLimiter."
                )
            self._pool = aioredis.ConnectionPool.from_url(
                redis_url.strip(),
                max_connections=self._max_connections,
                socket_connect_timeout=self._connect_timeout,
                socket_timeout=self._socket_timeout,
                decode_responses=True,
                health_check_interval=30,
            )
            self._client = aioredis.Redis(connection_pool=self._pool)

        # Register atomic Lua scripts once; redis.asyncio AsyncScript handles EVALSHA + NOSCRIPT recovery.
        self._sw_check_script = self._client.register_script(SW_CHECK)
        self._sw_consume_script = self._client.register_script(SW_CONSUME)
        self._sw_reserve_script = self._client.register_script(SW_RESERVE)
        self._sw_refund_script = self._client.register_script(SW_REFUND)
        self._sw_record_script = self._client.register_script(SW_RECORD)
        self._lease_acquire_script = self._client.register_script(LEASE_ACQUIRE)
        self._lease_renew_script = self._client.register_script(LEASE_RENEW)
        self._lease_release_script = self._client.register_script(LEASE_RELEASE)
        self._lease_count_script = self._client.register_script(LEASE_COUNT)
        self._auth_lock_acquire_script = self._client.register_script(AUTH_LOCK_ACQUIRE)
        self._auth_lock_release_script = self._client.register_script(AUTH_LOCK_RELEASE)
        self._closed = False

    @classmethod
    def from_settings(cls, settings: Settings) -> "RedisSlidingWindowLimiter":
        """Construct a RedisSlidingWindowLimiter cleanly from validated application Settings."""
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
            max_connections=settings.RATE_LIMIT_REDIS_MAX_CONNECTIONS,
            max_leases=settings.RATE_LIMIT_MAX_LEASES,
            fail_mode=settings.RATE_LIMIT_FAIL_MODE,
            app_env=settings.APP_ENV,
            trusted_proxies=settings.RATE_LIMIT_TRUSTED_PROXIES,
        )

    @property
    def trusted_networks(self) -> tuple[IPNetwork, ...]:
        return self._trusted_networks

    @property
    def fail_mode(self) -> str:
        return self._fail_mode

    def _prefixed_key(self, raw_key: str) -> str:
        return f"{self._key_prefix}:{raw_key}"

    async def _run_script(
        self,
        script: Any,
        *,
        keys: Sequence[str],
        args: Sequence[Any],
        operation: str,
    ) -> Any:
        try:
            return await asyncio.wait_for(
                script(keys=list(keys), args=list(args)),
                timeout=self._operation_timeout,
            )
        except asyncio.CancelledError:
            raise
        except RateLimitError:
            raise
        except (RedisError, TimeoutError, asyncio.TimeoutError, OSError) as exc:
            # Never log raw exception text in case client/socket messages contain connection details.
            logger.warning(
                "Redis rate limiter operation failed",
                extra={
                    "operation": operation,
                    "error_type": type(exc).__name__,
                    "fail_mode": self._fail_mode,
                },
            )
            if self._fail_mode == "closed":
                raise ServiceUnavailableError(
                    "Rate limiting service is temporarily unavailable. Please try again shortly."
                ) from None
            return None

    @staticmethod
    def _raise_if_denied(
        result: Sequence[Any],
        group_messages: Sequence[str],
    ) -> None:
        if not result:
            raise ServiceUnavailableError("Unexpected response from rate limiting backend.")
        allowed = int(result[0])
        if allowed == 1:
            return
        retry_after = max(1, int(result[1])) if len(result) > 1 else 1
        fail_idx = int(result[2]) if len(result) > 2 else 0
        msg = (
            group_messages[fail_idx]
            if 0 <= fail_idx < len(group_messages)
            else group_messages[0]
        )
        raise RateLimitError(msg, retry_after=retry_after)

    async def check_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None:
        """Read-only multi-rule sliding-window check against Redis."""
        if not rules:
            return
        keys = [self._prefixed_key(r.key) for r in rules]
        args: list[int] = []
        for rule in rules:
            args.extend((int(rule.limit), max(1, int(rule.window_seconds)) * 1000, 0))
        result = await self._run_script(
            self._sw_check_script,
            keys=keys,
            args=args,
            operation="check_many",
        )
        if result is None:
            return
        self._raise_if_denied(result, (error_message,))

    async def consume_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None:
        """Atomically verify all rules and record one unique member per key when all pass."""
        if not rules:
            return
        keys = [self._prefixed_key(r.key) for r in rules]
        args: list[Any] = [uuid.uuid4().hex]
        for rule in rules:
            args.extend((int(rule.limit), max(1, int(rule.window_seconds)) * 1000, 0))
        result = await self._run_script(
            self._sw_consume_script,
            keys=keys,
            args=args,
            operation="consume_many",
        )
        if result is None:
            return
        self._raise_if_denied(result, (error_message,))

    async def _reserve_rule_groups(
        self,
        rule_groups: Sequence[tuple[Sequence[RateLimitRule], str]],
        *,
        operation: str,
    ) -> tuple[RateLimitReservation, ...]:
        """Atomically verify and reserve multiple rule groups in one Redis Lua invocation."""
        if not any(rules for rules, _ in rule_groups):
            return tuple(RateLimitReservation(limiter=None, entries=()) for _ in rule_groups)

        keys: list[str] = []
        args: list[Any] = [uuid.uuid4().hex]
        group_messages: list[str] = []
        group_counts: list[int] = []

        for group_idx, (rules, err_msg) in enumerate(rule_groups):
            group_messages.append(err_msg)
            group_counts.append(len(rules))
            for rule in rules:
                keys.append(self._prefixed_key(rule.key))
                args.extend((int(rule.limit), max(1, int(rule.window_seconds)) * 1000, group_idx))

        result = await self._run_script(
            self._sw_reserve_script,
            keys=keys,
            args=args,
            operation=operation,
        )
        if result is None:
            return tuple(RateLimitReservation(limiter=None, entries=()) for _ in rule_groups)

        self._raise_if_denied(result, group_messages)

        raw_members = result[3:]
        if len(raw_members) != len(keys):
            if self._fail_mode == "open":
                return tuple(RateLimitReservation(limiter=None, entries=()) for _ in rule_groups)
            raise ServiceUnavailableError("Unexpected reservation payload from rate limiting backend.")

        reservations: list[RateLimitReservation] = []
        offset = 0
        for count in group_counts:
            group_entries = tuple(
                (keys[idx], str(raw_members[idx]))
                for idx in range(offset, offset + count)
            )
            offset += count
            reservations.append(
                RateLimitReservation(
                    limiter=self if group_entries else None,
                    entries=group_entries,
                )
            )
        return tuple(reservations)

    async def reserve_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> RateLimitReservation:
        """Atomically verify and reserve all rules, returning a retry-safe RateLimitReservation."""
        return (await self._reserve_rule_groups(((rules, error_message),), operation="reserve_many"))[0]

    async def reserve_chat_quotas(
        self,
        *,
        user_rules: Sequence[RateLimitRule],
        global_rule: RateLimitRule,
        user_error_message: str = "Chat rate limit exceeded. Please wait before sending more messages.",
        global_error_message: str = "AI service is experiencing high demand. Please retry shortly.",
    ) -> tuple[RateLimitReservation, RateLimitReservation]:
        """Atomically reserve user chat quotas and global Gemini slot in one Lua call."""
        user_res, gemini_res = await self._reserve_rule_groups(
            ((user_rules, user_error_message), ((global_rule,), global_error_message)),
            operation="reserve_chat_quotas",
        )
        return user_res, gemini_res

    async def reserve_agent_and_initial_gemini_quotas(
        self,
        *,
        agent_rules: Sequence[RateLimitRule],
        global_rule: RateLimitRule,
        agent_error_message: str = "Agent execution rate limit exceeded. Please try again later.",
        global_error_message: str = "AI service is experiencing high demand. Please retry shortly.",
    ) -> tuple[RateLimitReservation, RateLimitReservation]:
        """Atomically reserve user agent quotas and initial global Gemini slot together."""
        agent_res, gemini_res = await self._reserve_rule_groups(
            ((agent_rules, agent_error_message), ((global_rule,), global_error_message)),
            operation="reserve_agent_quotas",
        )
        return agent_res, gemini_res

    async def refund_entries(self, entries: Sequence[tuple[str, Any]]) -> None:
        """Remove exact reserved ZSET members from Redis (idempotent and retry-safe)."""
        if not entries:
            return
        keys = [str(key) for key, _ in entries]
        members = [str(member) for _, member in entries]
        await self._run_script(
            self._sw_refund_script,
            keys=keys,
            args=members,
            operation="refund_entries",
        )

    async def record(self, rule: RateLimitRule) -> int:
        """Unconditionally record one event within the rule's sliding window and refresh PEXPIRE."""
        key = self._prefixed_key(rule.key)
        window_ms = max(1, int(rule.window_seconds)) * 1000
        result = await self._run_script(
            self._sw_record_script,
            keys=(key,),
            args=(window_ms, uuid.uuid4().hex),
            operation="record",
        )
        if result is None:
            return 0
        return int(result)

    def _auth_lock_key(self, raw_key: str) -> str:
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:32]
        return self._prefixed_key(f"auth:lock:{digest}")

    async def release_auth_lock_token(self, *, key: str, token: str) -> bool:
        """Atomically release a hashed auth lock only if the caller's token matches."""
        if not token:
            return False
        lock_key = self._auth_lock_key(key)
        result = await self._run_script(
            self._auth_lock_release_script,
            keys=(lock_key,),
            args=(token,),
            operation="auth_lock_release",
        )
        if result is None:
            return False
        return int(result) == 1

    @contextlib.asynccontextmanager
    async def account_auth_guard(self, key: str) -> AsyncIterator[None]:
        """Serialize same-account auth checks across workers via a bounded-TTL Redis token lock."""
        lock_key = self._auth_lock_key(key)
        token = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._auth_lock_wait_timeout
        acquired = False

        while True:
            result = await self._run_script(
                self._auth_lock_acquire_script,
                keys=(lock_key,),
                args=(token, self._auth_lock_ttl_ms),
                operation="auth_lock_acquire",
            )
            if result is None:
                # fail_mode='open' during non-prod outage: proceed without local in-memory lock.
                break
            if int(result) == 1:
                acquired = True
                break
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise RateLimitError(
                    "Too many concurrent login attempts for this account. Please retry shortly.",
                    retry_after=1,
                )
            await asyncio.sleep(min(self._auth_lock_retry_interval, remaining))

        try:
            yield
        finally:
            if acquired:
                try:
                    await self._run_script(
                        self._auth_lock_release_script,
                        keys=(lock_key,),
                        args=(token,),
                        operation="auth_lock_release",
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # Bounded TTL ensures lock expiry even if Redis drops after credential verification.
                    logger.warning(
                        "Failed to release Redis auth guard lock",
                        extra={"error_type": type(exc).__name__},
                    )

    def _global_lease_key(self) -> str:
        return self._prefixed_key("lease:global")

    def _lease_meta_key(self, lease_id: str) -> str:
        return self._prefixed_key(f"lease:meta:{lease_id}")

    def _lease_bucket_key(self, raw_key: str) -> str:
        return self._prefixed_key(f"lease:bucket:{raw_key}")

    async def acquire_lease(
        self,
        rules: Sequence[LeaseRule],
        *,
        start_heartbeat: bool = False,
    ) -> AcquiredLease:
        """Atomically acquire a distributed concurrency lease across workers via Redis Lua."""
        if not rules:
            return AcquiredLease(limiter=None, lease_id=None)

        deduped_limits: dict[str, int] = {}
        deduped_messages: dict[str, str] = {}
        for rule in rules:
            existing_limit = deduped_limits.get(rule.key)
            if existing_limit is None or rule.limit < existing_limit:
                deduped_limits[rule.key] = int(rule.limit)
                deduped_messages[rule.key] = rule.error_message

        unique_keys = list(deduped_limits.keys())
        max_ttl_seconds = max(float(r.ttl_seconds) for r in rules)
        max_ttl_ms = max(1, math.floor(max_ttl_seconds * 1000)) if max_ttl_seconds > 0 else 1000
        lease_id = uuid.uuid4().hex

        keys = [
            self._global_lease_key(),
            self._lease_meta_key(lease_id),
            *[self._lease_bucket_key(k) for k in unique_keys],
        ]
        args: list[Any] = [
            lease_id,
            self._max_leases,
            max_ttl_ms,
            *[deduped_limits[k] for k in unique_keys],
        ]
        result = await self._run_script(
            self._lease_acquire_script,
            keys=keys,
            args=args,
            operation="acquire_lease",
        )
        if result is None:
            return AcquiredLease(limiter=None, lease_id=None)

        allowed = int(result[0])
        if allowed != 1:
            retry_after = max(1, int(result[1])) if len(result) > 1 else 5
            fail_idx = int(result[2]) if len(result) > 2 else -1
            if fail_idx == -1:
                raise RateLimitError(
                    "Service concurrency capacity reached. Please try again later.",
                    retry_after=retry_after,
                )
            if fail_idx == -2:
                raise ServiceUnavailableError("Lease token collision; please retry.")
            err_msg = (
                deduped_messages[unique_keys[fail_idx]]
                if 0 <= fail_idx < len(unique_keys)
                else "Too many concurrent requests in progress. Please try again later."
            )
            raise RateLimitError(err_msg, retry_after=retry_after)

        lease = AcquiredLease(limiter=self, lease_id=lease_id, ttl_seconds=max_ttl_seconds)
        if start_heartbeat:
            lease.start_heartbeat()
        return lease

    async def renew_lease(self, lease_id: str) -> bool:
        """Atomically renew an active unexpired lease when token ownership matches; never resurrects."""
        if not lease_id:
            return False
        result = await self._run_script(
            self._lease_renew_script,
            keys=(self._global_lease_key(), self._lease_meta_key(lease_id)),
            args=(lease_id,),
            operation="renew_lease",
        )
        if result is None:
            return False
        return int(result) == 1

    async def release_lease(self, lease_id: str) -> bool:
        """Idempotently release an active lease in Redis only when matching token owns it."""
        if not lease_id:
            return False
        result = await self._run_script(
            self._lease_release_script,
            keys=(self._global_lease_key(), self._lease_meta_key(lease_id)),
            args=(lease_id,),
            operation="release_lease",
        )
        if result is None:
            return False
        return int(result) == 1

    async def active_lease_count(self, key: str | None = None) -> int:
        """Prune expired leases via Redis TIME and return active global or per-key lease count."""
        target_key = self._global_lease_key() if key is None else self._lease_bucket_key(key)
        result = await self._run_script(
            self._lease_count_script,
            keys=(target_key,),
            args=(),
            operation="active_lease_count",
        )
        if result is None:
            return 0
        return int(result)

    async def ping(self) -> bool:
        """Verify active Redis connectivity cleanly within bounded timeout without leaking credentials."""
        if self._closed or self._client is None:
            return False
        try:
            res = await asyncio.wait_for(
                self._client.ping(),
                timeout=self._operation_timeout,
            )
            return bool(res)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Redis readiness ping failed",
                extra={"error_type": type(exc).__name__},
            )
            return False

    async def aclose(self) -> None:
        """Safely close owned Redis client and connection pool without leaking credentials."""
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
                "Error while closing Redis rate limiter client",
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
                        "Error while closing Redis rate limiter pool",
                        extra={"error_type": type(exc).__name__},
                    )
