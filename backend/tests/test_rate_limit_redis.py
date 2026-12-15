"""Offline unit tests for Phase C.2.2 RedisSlidingWindowLimiter and atomic Lua sliding-window scripts."""

import asyncio
from collections.abc import Sequence
import hashlib
import math
from typing import Any

from fastapi.testclient import TestClient
import pytest
from redis._parsers.encoders import Encoder
from redis.commands.core import AsyncScript
from redis.exceptions import ConnectionError as RedisConnectionError, NoScriptError, TimeoutError as RedisTimeoutError

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, RateLimitError, ServiceUnavailableError
from app.core.rate_limit import (
    InMemorySlidingWindowLimiter,
    LeaseRule,
    RateLimitRule,
    RateLimiterBackend,
    create_rate_limiter,
)
from app.main import create_app
from app.core.rate_limit_redis import (
    AUTH_LOCK_ACQUIRE,
    AUTH_LOCK_RELEASE,
    LEASE_ACQUIRE,
    LEASE_COUNT,
    LEASE_RELEASE,
    LEASE_RENEW,
    SW_CHECK,
    SW_CONSUME,
    SW_RECORD,
    SW_REFUND,
    SW_RESERVE,
    RedisSlidingWindowLimiter,
)


class _FakeClock:
    def __init__(self, now_seconds: float = 1_700_000_000.0) -> None:
        self.now = now_seconds

    def now_ms(self) -> int:
        return int(round(self.now * 1000))

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class _FakeRedisClient:
    """Offline async Redis simulator supporting EVALSHA, NoScriptError, SCRIPT LOAD, ZSET, TIME, and PEXPIRE."""

    def __init__(self, clock: _FakeClock | None = None) -> None:
        self.clock = clock or _FakeClock()
        self.loaded_scripts: dict[str, str] = {}
        self.zsets: dict[str, dict[str, int]] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.strings: dict[str, str] = {}
        self.expires_at_ms: dict[str, int] = {}
        self.evalsha_calls = 0
        self.script_load_calls = 0
        self.noscript_recoveries = 0
        self.closed = False
        self.raise_on_command: Exception | None = None
        self.delay_seconds: float = 0.0

    def get_encoder(self) -> Encoder:
        return Encoder(encoding="utf-8", encoding_errors="strict", decode_responses=True)

    def register_script(self, script: str) -> AsyncScript:
        return AsyncScript(self, script)

    def flush_scripts(self) -> None:
        self.loaded_scripts.clear()

    def _prune_key_ttl(self, key: str, now_ms: int) -> None:
        exp = self.expires_at_ms.get(key)
        if exp is not None and exp <= now_ms:
            self.expires_at_ms.pop(key, None)
            self.zsets.pop(key, None)
            self.hashes.pop(key, None)
            self.strings.pop(key, None)

    def get_pttl_ms(self, key: str) -> int:
        now_ms = self.clock.now_ms()
        self._prune_key_ttl(key, now_ms)
        if key not in self.zsets and key not in self.hashes and key not in self.strings:
            return -2
        exp = self.expires_at_ms.get(key)
        if exp is None:
            return -1
        return max(0, exp - now_ms)

    async def script_load(self, script: str) -> str:
        self.script_load_calls += 1
        sha = hashlib.sha1(script.encode("utf-8")).hexdigest()
        self.loaded_scripts[sha] = script
        return sha

    async def evalsha(self, sha: str, numkeys: int, *keys_and_args: Any) -> Any:
        self.evalsha_calls += 1
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.raise_on_command is not None:
            raise self.raise_on_command
        script = self.loaded_scripts.get(sha)
        if script is None:
            self.noscript_recoveries += 1
            raise NoScriptError(f"NOSCRIPT No matching script for sha {sha}")

        keys = [str(k) for k in keys_and_args[:numkeys]]
        args = list(keys_and_args[numkeys:])
        return self._execute_lua_semantics(script, keys, args)

    def _set_pexpire(self, key: str, target_ttl_ms: int, now_ms: int) -> None:
        existing_exp = self.expires_at_ms.get(key)
        new_exp = now_ms + target_ttl_ms
        if existing_exp is None or new_exp > existing_exp:
            self.expires_at_ms[key] = new_exp

    def _execute_lua_semantics(self, script: str, keys: list[str], args: list[Any]) -> Any:
        now_ms = self.clock.now_ms()
        for key in keys:
            self._prune_key_ttl(key, now_ms)

        if script == SW_CHECK:
            max_retry = 0
            fail_group = -1
            for i, key in enumerate(keys):
                base = i * 3
                limit = int(args[base])
                window_ms = int(args[base + 1])
                group_idx = int(args[base + 2])
                cutoff_ms = now_ms - window_ms
                bucket = self.zsets.get(key, {})
                active = sorted((score, member) for member, score in bucket.items() if score > cutoff_ms)
                if len(active) >= limit:
                    oldest_score = active[0][0]
                    wait_ms = oldest_score + window_ms - now_ms
                    wait_s = max(1, math.ceil(wait_ms / 1000))
                    if fail_group == -1:
                        fail_group = group_idx
                    max_retry = max(max_retry, wait_s)
            return [0, max_retry, fail_group] if max_retry > 0 else [1, 0, -1]

        if script in {SW_CONSUME, SW_RESERVE}:
            nonce = str(args[0])
            max_retry = 0
            fail_group = -1
            for i, key in enumerate(keys):
                base = 1 + i * 3
                limit = int(args[base])
                window_ms = int(args[base + 1])
                group_idx = int(args[base + 2])
                cutoff_ms = now_ms - window_ms
                bucket = self.zsets.get(key)
                if bucket is not None:
                    expired = [m for m, s in bucket.items() if s <= cutoff_ms]
                    for m in expired:
                        del bucket[m]
                    if not bucket:
                        self.zsets.pop(key, None)
                        self.expires_at_ms.pop(key, None)
                active_bucket = self.zsets.get(key, {})
                if len(active_bucket) >= limit:
                    oldest_score = min(active_bucket.values())
                    wait_ms = oldest_score + window_ms - now_ms
                    wait_s = max(1, math.ceil(wait_ms / 1000))
                    if fail_group == -1:
                        fail_group = group_idx
                    max_retry = max(max_retry, wait_s)
            if max_retry > 0:
                return [0, max_retry, fail_group]

            members: list[str] = []
            for i, key in enumerate(keys):
                base = 1 + i * 3
                window_ms = int(args[base + 1])
                member = f"{now_ms}:{nonce}:{i + 1}"
                self.zsets.setdefault(key, {})[member] = now_ms
                self._set_pexpire(key, max(window_ms, 1000), now_ms)
                members.append(member)
            return [1, 0, -1] if script == SW_CONSUME else [1, 0, -1, *members]

        if script == SW_REFUND:
            removed = 0
            for key, member in zip(keys, args):
                bucket = self.zsets.get(key)
                if bucket is not None and str(member) in bucket:
                    del bucket[str(member)]
                    removed += 1
                    if not bucket:
                        self.zsets.pop(key, None)
                        self.expires_at_ms.pop(key, None)
            return removed

        if script == SW_RECORD:
            key = keys[0]
            window_ms = int(args[0])
            nonce = str(args[1])
            cutoff_ms = now_ms - window_ms
            bucket = self.zsets.setdefault(key, {})
            for m in [m for m, s in bucket.items() if s <= cutoff_ms]:
                del bucket[m]
            member = f"{now_ms}:{nonce}:1"
            bucket[member] = now_ms
            self._set_pexpire(key, max(window_ms, 1000), now_ms)
            return len(bucket)

        if script == LEASE_ACQUIRE:
            global_key = keys[0]
            meta_key = keys[1]
            bucket_keys = keys[2:]
            lease_id = str(args[0])
            max_leases = int(args[1])
            max_ttl_ms = max(1, int(args[2]))
            limits = [int(a) for a in args[3:]]

            if meta_key in self.hashes:
                return [0, 1, -2]

            gb = self.zsets.get(global_key)
            if gb is not None:
                for m in [m for m, s in gb.items() if s <= now_ms]:
                    del gb[m]
                if not gb:
                    self.zsets.pop(global_key, None)
                    self.expires_at_ms.pop(global_key, None)
            if len(self.zsets.get(global_key, {})) >= max_leases:
                return [0, 5, -1]

            max_retry = 0
            fail_idx = -1
            for idx, (bkey, limit) in enumerate(zip(bucket_keys, limits)):
                bb = self.zsets.get(bkey)
                if bb is not None:
                    for m in [m for m, s in bb.items() if s <= now_ms]:
                        del bb[m]
                    if not bb:
                        self.zsets.pop(bkey, None)
                        self.expires_at_ms.pop(bkey, None)
                active_bb = self.zsets.get(bkey, {})
                if len(active_bb) >= limit:
                    earliest = min(active_bb.values())
                    wait_s = max(1, min(30, math.ceil((earliest - now_ms) / 1000)))
                    if fail_idx == -1:
                        fail_idx = idx
                    max_retry = max(max_retry, wait_s)
            if max_retry > 0:
                return [0, max_retry, fail_idx]

            expires_at_ms = now_ms + max_ttl_ms
            meta: dict[str, str] = {
                "token": lease_id,
                "ttl_ms": str(max_ttl_ms),
                "expires_at_ms": str(expires_at_ms),
                "kcount": str(len(bucket_keys)),
            }
            for idx, bkey in enumerate(bucket_keys, start=1):
                meta[f"k_{idx}"] = bkey
            self.hashes[meta_key] = meta
            self._set_pexpire(meta_key, max_ttl_ms, now_ms)

            self.zsets.setdefault(global_key, {})[lease_id] = expires_at_ms
            self._set_pexpire(global_key, max_ttl_ms, now_ms)
            for bkey in bucket_keys:
                self.zsets.setdefault(bkey, {})[lease_id] = expires_at_ms
                self._set_pexpire(bkey, max_ttl_ms, now_ms)
            return [1, 0, -1]

        if script == LEASE_RENEW:
            global_key = keys[0]
            meta_key = keys[1]
            expected_token = str(args[0])
            self._prune_key_ttl(meta_key, now_ms)
            meta = self.hashes.get(meta_key)
            if not meta or meta.get("token") != expected_token:
                return 0
            expires_at_ms = int(meta["expires_at_ms"])
            ttl_ms = int(meta["ttl_ms"])
            kcount = int(meta.get("kcount", "0"))
            bkeys = [meta[f"k_{j}"] for j in range(1, kcount + 1) if f"k_{j}" in meta]
            if expires_at_ms <= now_ms:
                for bkey in bkeys:
                    bb = self.zsets.get(bkey)
                    if bb:
                        bb.pop(expected_token, None)
                gb = self.zsets.get(global_key)
                if gb:
                    gb.pop(expected_token, None)
                self.hashes.pop(meta_key, None)
                self.expires_at_ms.pop(meta_key, None)
                return 0

            new_exp = now_ms + ttl_ms
            meta["expires_at_ms"] = str(new_exp)
            self.expires_at_ms[meta_key] = new_exp
            self.zsets.setdefault(global_key, {})[expected_token] = new_exp
            self._set_pexpire(global_key, ttl_ms, now_ms)
            for bkey in bkeys:
                self.zsets.setdefault(bkey, {})[expected_token] = new_exp
                self._set_pexpire(bkey, ttl_ms, now_ms)
            return 1

        if script == LEASE_RELEASE:
            global_key = keys[0]
            meta_key = keys[1]
            expected_token = str(args[0])
            meta = self.hashes.get(meta_key)
            if not meta or meta.get("token") != expected_token:
                return 0
            kcount = int(meta.get("kcount", "0"))
            for j in range(1, kcount + 1):
                bkey = meta.get(f"k_{j}")
                if bkey and bkey in self.zsets:
                    self.zsets[bkey].pop(expected_token, None)
                    if not self.zsets[bkey]:
                        self.zsets.pop(bkey, None)
                        self.expires_at_ms.pop(bkey, None)
            if global_key in self.zsets:
                self.zsets[global_key].pop(expected_token, None)
                if not self.zsets[global_key]:
                    self.zsets.pop(global_key, None)
                    self.expires_at_ms.pop(global_key, None)
            self.hashes.pop(meta_key, None)
            self.expires_at_ms.pop(meta_key, None)
            return 1

        if script == LEASE_COUNT:
            target_key = keys[0]
            tb = self.zsets.get(target_key)
            if tb is not None:
                for m in [m for m, s in tb.items() if s <= now_ms]:
                    del tb[m]
                if not tb:
                    self.zsets.pop(target_key, None)
                    self.expires_at_ms.pop(target_key, None)
            return len(self.zsets.get(target_key, {}))

        if script == AUTH_LOCK_ACQUIRE:
            key = keys[0]
            token = str(args[0])
            ttl_ms = max(1, int(args[1]))
            if key in self.strings:
                return 0
            self.strings[key] = token
            self.expires_at_ms[key] = now_ms + ttl_ms
            return 1

        if script == AUTH_LOCK_RELEASE:
            key = keys[0]
            expected_token = str(args[0])
            current = self.strings.get(key)
            if current is not None and current == expected_token:
                self.strings.pop(key, None)
                self.expires_at_ms.pop(key, None)
                return 1
            return 0

        raise AssertionError("Unknown Lua script invoked")

    async def aclose(self) -> None:
        self.closed = True


def test_redis_limiter_protocol_compliance() -> None:
    """RedisSlidingWindowLimiter satisfies all methods on RateLimiterBackend."""
    fake = _FakeRedisClient()
    limiter = RedisSlidingWindowLimiter(client=fake, key_prefix="nexus:rl:test")
    assert isinstance(limiter, RateLimiterBackend)


@pytest.mark.asyncio
async def test_distributed_leases_cross_worker_concurrency_and_max_leases() -> None:
    """Simulated workers share Redis lease caps atomically and respect global max_leases."""
    clock = _FakeClock()
    shared_redis = _FakeRedisClient(clock)
    worker_a = RedisSlidingWindowLimiter(client=shared_redis, key_prefix="nexus:rl", max_leases=5)
    worker_b = RedisSlidingWindowLimiter(client=shared_redis, key_prefix="nexus:rl", max_leases=5)

    # Race 10 acquisitions across two workers for shared limit=3 -> strictly 3 win, 7 get 429.
    shared_rule = LeaseRule(key="ai:sse:user:u1", limit=3, ttl_seconds=30.0, error_message="SSE cap hit")
    results = await asyncio.gather(
        *[
            (worker_a if i % 2 == 0 else worker_b).acquire_lease((shared_rule,))
            for i in range(10)
        ],
        return_exceptions=True,
    )
    acquired = [r for r in results if not isinstance(r, BaseException)]
    rejected = [r for r in results if isinstance(r, RateLimitError)]
    assert len(acquired) == 3
    assert len(rejected) == 7
    assert all(int(err.headers["Retry-After"]) >= 1 for err in rejected)  # type: ignore[index]
    assert len({lease.lease_id for lease in acquired}) == 3
    assert await worker_a.active_lease_count("ai:sse:user:u1") == 3
    assert await worker_b.active_lease_count() == 3

    # Verify positive TTL on meta, global, and bucket keys.
    assert shared_redis.get_pttl_ms("nexus:rl:lease:global") > 0
    assert shared_redis.get_pttl_ms("nexus:rl:lease:bucket:ai:sse:user:u1") > 0
    for lease in acquired:
        assert shared_redis.get_pttl_ms(f"nexus:rl:lease:meta:{lease.lease_id}") > 0

    # Global max_leases=5 enforcement across distinct user keys.
    u2_rule = LeaseRule(key="ai:sse:user:u2", limit=5, ttl_seconds=30.0)
    l4 = await worker_b.acquire_lease((u2_rule,))
    l5 = await worker_a.acquire_lease((u2_rule,))
    assert await worker_a.active_lease_count() == 5

    with pytest.raises(RateLimitError, match="Service concurrency capacity reached"):
        await worker_b.acquire_lease((LeaseRule(key="ai:sse:user:u3", limit=5, ttl_seconds=30.0),))

    # Releasing idempotently frees slots across workers cleanly.
    await l4.release_async()
    await l4.release_async()
    assert await worker_b.release_lease(l4.lease_id or "") is False
    assert await worker_a.active_lease_count() == 4
    await l5.release_async()
    for lease in acquired:
        await lease.release_async()
    assert await worker_a.active_lease_count() == 0


@pytest.mark.asyncio
async def test_distributed_lease_expiry_renewal_and_token_ownership() -> None:
    """Verify TTL expiry pruning, valid renewal, no-resurrection, and wrong/stale token rejection."""
    clock = _FakeClock()
    shared_redis = _FakeRedisClient(clock)
    worker_a = RedisSlidingWindowLimiter(client=shared_redis, key_prefix="nexus:rl")
    worker_b = RedisSlidingWindowLimiter(client=shared_redis, key_prefix="nexus:rl")

    rule = LeaseRule(key="rag:upload:u1", limit=1, ttl_seconds=10.0)
    lease = await worker_a.acquire_lease((rule,))
    assert lease.lease_id is not None

    # Wrong/unknown tokens cannot renew or release the active lease.
    assert await worker_b.renew_lease("wrong-token") is False
    assert await worker_b.release_lease("wrong-token") is False
    assert await worker_b.active_lease_count("rag:upload:u1") == 1

    # Advance 6s and renew via worker_b -> extends expiry to t = 6 + 10 = 16s.
    clock.advance(6.0)
    assert await lease.renew_async() is True
    assert shared_redis.get_pttl_ms(f"nexus:rl:lease:meta:{lease.lease_id}") == 10_000

    # At t = 12s (past original 10s TTL), lease remains active and blocks new acquisitions.
    clock.advance(6.0)
    assert await worker_a.active_lease_count("rag:upload:u1") == 1
    with pytest.raises(RateLimitError):
        await worker_b.acquire_lease((rule,))

    # Advance past renewed 16s expiry -> expired lease pruned, renew returns False, never resurrects.
    clock.advance(5.0)
    assert await worker_a.renew_lease(lease.lease_id) is False
    assert await lease.renew_async() is False
    assert await worker_b.active_lease_count("rag:upload:u1") == 0

    # Stale token cannot interfere with a newly acquired lease on the same key.
    fresh_lease = await worker_b.acquire_lease((rule,))
    assert fresh_lease.lease_id != lease.lease_id
    assert await worker_a.release_lease(lease.lease_id) is False
    assert await worker_a.renew_lease(lease.lease_id) is False
    assert await worker_b.active_lease_count("rag:upload:u1") == 1
    await fresh_lease.release_async()
    assert await worker_a.active_lease_count("rag:upload:u1") == 0


@pytest.mark.asyncio
async def test_distributed_lease_heartbeat_errors_and_cancellation_safety() -> None:
    """Verify AcquiredLease heartbeat, outage resilience, fail-closed errors, and caller cancellation propagation."""
    wall_redis = _FakeRedisClient(_FakeClock())

    # Patch wall_redis clock to real monotonic time delta so heartbeat asyncio.sleep advances Redis TIME.
    start_wall = asyncio.get_running_loop().time()

    class _WallClock(_FakeClock):
        def now_ms(self) -> int:
            elapsed = asyncio.get_running_loop().time() - start_wall
            return int((1_700_000_000.0 + elapsed) * 1000)

    wall_redis.clock = _WallClock()
    limiter = RedisSlidingWindowLimiter(client=wall_redis, key_prefix="nexus:rl", fail_mode="closed")
    rule = LeaseRule(key="agent:run:hb", limit=1, ttl_seconds=0.15)

    lease = await limiter.acquire_lease((rule,), start_heartbeat=True)
    hb_task = lease.heartbeat_task
    assert hb_task is not None

    async with lease:
        await asyncio.sleep(0.28)
        assert await limiter.active_lease_count("agent:run:hb") == 1
        # Simulate brief transient Redis blip while heartbeat is running -> should NOT crash loop or fail async with.
        wall_redis.raise_on_command = RedisConnectionError("brief blip")
        await asyncio.sleep(0.07)
        wall_redis.raise_on_command = None

    assert lease.released is True
    assert hb_task.done() is True
    assert await limiter.active_lease_count("agent:run:hb") == 0

    # Production/closed mode raises ServiceUnavailableError on Redis lease failure (no silent memory fallback).
    closed_prod = RedisSlidingWindowLimiter(client=wall_redis, fail_mode="open", app_env="production")
    wall_redis.raise_on_command = RedisTimeoutError("redis timeout")
    with pytest.raises(ServiceUnavailableError):
        await closed_prod.acquire_lease((rule,))
    with pytest.raises(ServiceUnavailableError):
        await closed_prod.renew_lease("any-token")
    with pytest.raises(ServiceUnavailableError):
        await closed_prod.release_lease("any-token")
    with pytest.raises(ServiceUnavailableError):
        await closed_prod.active_lease_count()

    # Open dev mode degrades safely without falling back to in-memory leases.
    open_dev = RedisSlidingWindowLimiter(client=wall_redis, fail_mode="open", app_env="development")
    no_lease = await open_dev.acquire_lease((rule,))
    assert no_lease.lease_id is None and no_lease.released is True
    assert await open_dev.renew_lease("any-token") is False
    assert await open_dev.release_lease("any-token") is False
    assert await open_dev.active_lease_count() == 0

    # Verify outer caller cancellation during release_async() heartbeat cleanup is NOT swallowed.
    wall_redis.raise_on_command = None
    hang_lease = await limiter.acquire_lease((rule,), start_heartbeat=True)
    # Force release_async to block on awaiting heartbeat cancellation cleanup via a slow task stub.
    gate = asyncio.Event()

    async def _slow_hb() -> None:
        try:
            await gate.wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.2)

    hang_lease.heartbeat_task.cancel()  # type: ignore[union-attr]
    await asyncio.sleep(0)
    hang_lease._heartbeat_task = asyncio.create_task(_slow_hb())  # type: ignore[assignment]
    caller_task = asyncio.create_task(hang_lease.release_async())
    await asyncio.sleep(0.02)
    caller_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller_task
    gate.set()
    await asyncio.gather(hang_lease._heartbeat_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_atomic_concurrent_consumption_same_ms_uniqueness_and_ttl() -> None:
    """Concurrent same-ms requests never collide on members, reject excess atomically, and set PEXPIRE."""
    clock = _FakeClock()
    fake = _FakeRedisClient(clock)
    limiter = RedisSlidingWindowLimiter(client=fake, key_prefix="nexus:rl")

    # 1. Fire 15 concurrent consume_many calls at the exact same Redis TIME millisecond (limit=5).
    rule = RateLimitRule(key="ai:burst:u1", limit=5, window_seconds=60)
    results = await asyncio.gather(
        *[limiter.consume_many((rule,)) for _ in range(15)],
        return_exceptions=True,
    )
    ok_count = sum(1 for r in results if r is None)
    limited = [r for r in results if isinstance(r, RateLimitError)]
    assert ok_count == 5
    assert len(limited) == 10
    assert all(int(err.headers["Retry-After"]) == 60 for err in limited)  # type: ignore[index]

    # Exact Redis ZSET invariants: 5 unique members and positive PEXPIRE.
    stored_key = "nexus:rl:ai:burst:u1"
    assert len(fake.zsets[stored_key]) == 5
    assert 59_000 <= fake.get_pttl_ms(stored_key) <= 60_000

    # 2. Multi-rule atomicity: when rule B is full, rule A must NOT be mutated.
    rule_a = RateLimitRule(key="multi:a", limit=3, window_seconds=60)
    rule_b = RateLimitRule(key="multi:b", limit=1, window_seconds=60)
    await limiter.consume_many((rule_a, rule_b))
    assert len(fake.zsets["nexus:rl:multi:a"]) == 1

    with pytest.raises(RateLimitError):
        await limiter.consume_many((rule_a, rule_b))
    # rule_a stays at 1 because rule_b rejected in Pass 1 before Pass 2 ran!
    assert len(fake.zsets["nexus:rl:multi:a"]) == 1


@pytest.mark.asyncio
async def test_sliding_window_expiration_retry_after_and_record() -> None:
    """Verify Redis TIME sliding expiration, accurate Retry-After calculation, and SW_RECORD."""
    clock = _FakeClock(initial_seconds := 1_700_000_000.0)
    _ = initial_seconds
    fake = _FakeRedisClient(clock)
    limiter = RedisSlidingWindowLimiter(client=fake, key_prefix="nexus:rl")

    rule = RateLimitRule(key="auth:login:account:abc", limit=2, window_seconds=60)
    assert await limiter.record(rule) == 1
    clock.advance(10.0)
    assert await limiter.record(rule) == 2
    assert fake.get_pttl_ms("nexus:rl:auth:login:account:abc") > 0

    # Advance 37.2s total -> oldest (t=0) has 22.8s remaining -> Retry-After == 23.
    clock.advance(27.2)
    with pytest.raises(RateLimitError) as exc_info:
        await limiter.check_many((rule,))
    assert int(exc_info.value.headers["Retry-After"]) == 23  # type: ignore[index]

    # Advance past 60s -> oldest expires, count becomes 1 -> check passes!
    clock.advance(23.0)
    await limiter.check_many((rule,))
    assert await limiter.record(rule) == 2


@pytest.mark.asyncio
async def test_grouped_reservations_independent_consume_and_refund() -> None:
    """reserve_chat_quotas and reserve_agent_and_initial_gemini_quotas preserve atomic groups & error msgs."""
    clock = _FakeClock()
    fake = _FakeRedisClient(clock)
    limiter = RedisSlidingWindowLimiter(client=fake, key_prefix="nexus:rl")

    user_rules = (
        RateLimitRule(key="ai:chat:u1:min", limit=2, window_seconds=60),
        RateLimitRule(key="ai:chat:u1:day", limit=10, window_seconds=86400),
    )
    global_rule = RateLimitRule(key="ai:gemini:global", limit=1, window_seconds=60)

    u_res, g_res = await limiter.reserve_chat_quotas(
        user_rules=user_rules,
        global_rule=global_rule,
        user_error_message="User chat exhausted",
        global_error_message="Global Gemini exhausted",
    )

    # All 3 keys have active members and positive PEXPIRE (no TTL-less keys).
    for raw_k in ("nexus:rl:ai:chat:u1:min", "nexus:rl:ai:chat:u1:day", "nexus:rl:ai:gemini:global"):
        assert len(fake.zsets[raw_k]) == 1
        assert fake.get_pttl_ms(raw_k) > 0

    # Second call rejects on global rule with global_error_message without mutating user buckets!
    with pytest.raises(RateLimitError, match="Global Gemini exhausted"):
        await limiter.reserve_chat_quotas(
            user_rules=user_rules,
            global_rule=global_rule,
            user_error_message="User chat exhausted",
            global_error_message="Global Gemini exhausted",
        )
    assert len(fake.zsets["nexus:rl:ai:chat:u1:min"]) == 1

    # Consuming global reservation locks it, while user reservation can independently refund_async().
    assert g_res.consume_once() is True
    assert await g_res.refund_async() is False
    assert await u_res.refund_async() is True
    assert await u_res.refund_async() is False  # idempotent
    # Empty ZSET keys deleted cleanly after refund; global bucket still holds 1!
    assert "nexus:rl:ai:chat:u1:min" not in fake.zsets
    assert "nexus:rl:ai:chat:u1:day" not in fake.zsets
    assert len(fake.zsets["nexus:rl:ai:gemini:global"]) == 1

    # Now test reserve_agent_and_initial_gemini_quotas error discrimination on agent quota exhaustion.
    agent_rules = (RateLimitRule(key="ai:agent:u2:min", limit=1, window_seconds=60),)
    global_ok = RateLimitRule(key="ai:gemini:global2", limit=5, window_seconds=60)
    a1, g1 = await limiter.reserve_agent_and_initial_gemini_quotas(
        agent_rules=agent_rules,
        global_rule=global_ok,
        agent_error_message="Agent exhausted",
        global_error_message="Global exhausted",
    )
    with pytest.raises(RateLimitError, match="Agent exhausted"):
        await limiter.reserve_agent_and_initial_gemini_quotas(
            agent_rules=agent_rules,
            global_rule=global_ok,
            agent_error_message="Agent exhausted",
            global_error_message="Global exhausted",
        )
    assert await a1.refund_async() is True
    assert await g1.refund_async() is True
    assert fake.zsets.get("nexus:rl:ai:agent:u2:min") is None


@pytest.mark.asyncio
async def test_refund_retry_safety_on_redis_failure_and_cancellation() -> None:
    """DEF-3/C.2.2: Failed or cancelled remote refund must NOT permanently mark reservation refunded."""
    clock = _FakeClock()
    fake = _FakeRedisClient(clock)
    limiter = RedisSlidingWindowLimiter(client=fake, key_prefix="nexus:rl", fail_mode="closed")
    rule = RateLimitRule(key="refund:retry", limit=1, window_seconds=60)

    reservation = await limiter.reserve_many((rule,))
    assert len(fake.zsets["nexus:rl:refund:retry"]) == 1

    # 1. Transient Redis error during refund_async -> raises 503 and leaves reservation retryable!
    fake.raise_on_command = RedisConnectionError("transient drop")
    with pytest.raises(ServiceUnavailableError):
        await reservation.refund_async()

    # Still blocked because remote ZREM failed, and consume_once must NOT falsely block or double-free:
    fake.raise_on_command = None
    assert await reservation.refund_async() is True  # Retry succeeds!
    assert "nexus:rl:refund:retry" not in fake.zsets

    # 2. Cancellation during slow remote refund propagates CancelledError and stays retry-safe.
    res2 = await limiter.reserve_many((rule,))
    fake.delay_seconds = 0.25
    fake.raise_on_command = RedisConnectionError("late network failure after cancel")
    task = asyncio.create_task(res2.refund_async())
    await asyncio.sleep(0.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Wait briefly so background shielded task settles cleanly with zero warnings, then retry.
    await asyncio.sleep(0.25)
    fake.delay_seconds = 0.0
    fake.raise_on_command = None
    assert await res2.refund_async() is True
    assert "nexus:rl:refund:retry" not in fake.zsets


@pytest.mark.asyncio
async def test_redis_fail_modes_credential_redaction_and_aclose(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outages respect RATE_LIMIT_FAIL_MODE, enforce closed in prod, and never leak credentials."""
    import app.core.rate_limit_redis as rl_redis_mod

    logged_warnings: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        rl_redis_mod.logger,
        "warning",
        lambda msg, *args, **kwargs: logged_warnings.append((str(msg), dict(kwargs))),
    )

    fake = _FakeRedisClient()
    fake.raise_on_command = RedisTimeoutError(
        "Timeout connecting to redis://user:topsecret-pw@internal-redis:6379/0"
    )
    rule = RateLimitRule(key="outage:test", limit=5, window_seconds=60)

    # 1. Closed mode raises generic 503 ServiceUnavailableError without leaking URL/credentials.
    closed_limiter = RedisSlidingWindowLimiter(client=fake, fail_mode="closed", app_env="development")
    with pytest.raises(ServiceUnavailableError) as exc_info:
        await closed_limiter.consume_many((rule,))
    assert "topsecret-pw" not in str(exc_info.value)
    assert "internal-redis" not in str(exc_info.value)
    assert "topsecret-pw" not in repr(logged_warnings)
    assert "internal-redis" not in repr(logged_warnings)
    assert "TimeoutError" in repr(logged_warnings)

    # 2. Production/staging ALWAYS enforces closed even if 'open' is passed directly.
    prod_limiter = RedisSlidingWindowLimiter(client=fake, fail_mode="open", app_env="production")
    assert prod_limiter.fail_mode == "closed"
    with pytest.raises(ServiceUnavailableError):
        await prod_limiter.check_many((rule,))

    # 3. Development with fail_mode="open" degrades safely without raising.
    open_dev = RedisSlidingWindowLimiter(client=fake, fail_mode="open", app_env="development")
    await open_dev.check_many((rule,))
    await open_dev.consume_many((rule,))
    empty_res = await open_dev.reserve_many((rule,))
    assert await open_dev.record(rule) == 0
    assert await empty_res.refund_async() is True

    # 4. Settings construction builds ConnectionPool lazily (no network) without storing raw URL, and aclose works cleanly.
    settings = Settings(
        APP_ENV="production",
        DEBUG=False,
        JWT_SECRET_KEY="x9K2mP8qR4vT7wZ1bN5cF3hJ6lM0pS2uV8yA4dE7gI1k",
        DATABASE_URL="postgresql+psycopg://u:p@db:5432/nexus",
        BI_READONLY_DATABASE_URL="postgresql+psycopg://ro_u:ro_p@db:5432/nexus",
        GEMINI_API_KEY="m3N7pQ2rS6tV9xZ1bD4fH8jK0lM5nP7rT2vW6yA9cE3g",
        BACKEND_CORS_ORIGINS=["https://nexus.example.com"],
        ALLOWED_HOSTS=["api.example.com"],
        RATE_LIMIT_BACKEND="redis",
        RATE_LIMIT_REDIS_URL="rediss://:supersecret-redis@redis.example.com:6380/1",
        RATE_LIMIT_REDIS_MAX_CONNECTIONS=25,
        RATE_LIMIT_REDIS_CONNECT_TIMEOUT_SECONDS=1.5,
        RATE_LIMIT_REDIS_SOCKET_TIMEOUT_SECONDS=2.5,
        UVICORN_WORKERS=2,
        _env_file=None,
    )
    pool_limiter = RedisSlidingWindowLimiter.from_settings(settings)
    assert "supersecret-redis" not in repr(pool_limiter.__dict__)
    assert pool_limiter._pool is not None
    assert pool_limiter._pool.max_connections == 25
    await pool_limiter.aclose()
    await pool_limiter.aclose()  # idempotent


@pytest.mark.asyncio
async def test_noscript_registration_and_automatic_recovery() -> None:
    """AsyncScript handles initial cold-cache NoScriptError and mid-run SCRIPT FLUSH recovery."""
    fake = _FakeRedisClient()
    limiter = RedisSlidingWindowLimiter(client=fake, key_prefix="nexus:rl")
    rule = RateLimitRule(key="lua:noscript", limit=3, window_seconds=60)

    # First call hits NoScriptError -> SCRIPT LOAD -> EVALSHA succeeds.
    await limiter.consume_many((rule,))
    assert fake.script_load_calls == 1
    assert fake.noscript_recoveries == 1

    # Second call reuses cached SHA cleanly without reloading.
    await limiter.consume_many((rule,))
    assert fake.script_load_calls == 1

    # Simulate Redis server restart / SCRIPT FLUSH mid-run -> seamless recovery.
    fake.flush_scripts()
    await limiter.consume_many((rule,))
    assert fake.script_load_calls == 2
    assert fake.noscript_recoveries == 2


@pytest.mark.asyncio
async def test_distributed_auth_guard_serializes_same_account_and_allows_distinct_accounts() -> None:
    """Same-account checks serialize across workers with zero PII keys, while distinct accounts run concurrently."""
    shared_redis = _FakeRedisClient()
    worker_a = RedisSlidingWindowLimiter(
        client=shared_redis,
        key_prefix="nexus:rl",
        auth_lock_ttl_seconds=5.0,
        auth_lock_wait_timeout_seconds=2.0,
        auth_lock_retry_interval_seconds=0.01,
    )
    worker_b = RedisSlidingWindowLimiter(
        client=shared_redis,
        key_prefix="nexus:rl",
        auth_lock_ttl_seconds=5.0,
        auth_lock_wait_timeout_seconds=2.0,
        auth_lock_retry_interval_seconds=0.01,
    )

    same_account_active = 0
    same_account_max_overlap = 0
    seen_order: list[str] = []

    async def _attempt_same(worker: RedisSlidingWindowLimiter, label: str) -> None:
        nonlocal same_account_active, same_account_max_overlap
        async with worker.account_auth_guard("alice.secret@example.com"):
            # Verify Redis stores only hashed lock key (no raw email PII) with positive TTL.
            assert shared_redis.strings
            for redis_key in shared_redis.strings:
                assert "alice.secret@example.com" not in redis_key
                assert shared_redis.get_pttl_ms(redis_key) > 0
            same_account_active += 1
            same_account_max_overlap = max(same_account_max_overlap, same_account_active)
            seen_order.append(f"enter:{label}")
            await asyncio.sleep(0.03)
            seen_order.append(f"exit:{label}")
            same_account_active -= 1

    await asyncio.gather(
        _attempt_same(worker_a, "A1"),
        _attempt_same(worker_b, "B1"),
        _attempt_same(worker_a, "A2"),
        _attempt_same(worker_b, "B2"),
    )
    assert same_account_max_overlap == 1
    assert len(seen_order) == 8
    assert shared_redis.strings == {}

    # Different accounts must run concurrently without blocking one another.
    entered_both = asyncio.Event()
    active_distinct = 0
    max_distinct_overlap = 0

    async def _attempt_distinct(worker: RedisSlidingWindowLimiter, email: str) -> None:
        nonlocal active_distinct, max_distinct_overlap
        async with worker.account_auth_guard(email):
            active_distinct += 1
            max_distinct_overlap = max(max_distinct_overlap, active_distinct)
            if active_distinct >= 2:
                entered_both.set()
            await asyncio.wait_for(entered_both.wait(), timeout=1.0)
            active_distinct -= 1

    await asyncio.gather(
        _attempt_distinct(worker_a, "alice@example.com"),
        _attempt_distinct(worker_b, "bob@example.com"),
    )
    assert max_distinct_overlap == 2
    assert shared_redis.strings == {}


@pytest.mark.asyncio
async def test_distributed_auth_guard_exceptions_cancellation_expiry_and_token_safety() -> None:
    """Verify release on exception/cancel, wait timeout 429, wrong-token & stale-owner safety."""
    clock = _FakeClock()
    shared_redis = _FakeRedisClient(clock)
    worker_a = RedisSlidingWindowLimiter(
        client=shared_redis,
        key_prefix="nexus:rl",
        auth_lock_ttl_seconds=2.0,
        auth_lock_wait_timeout_seconds=0.08,
        auth_lock_retry_interval_seconds=0.01,
    )
    worker_b = RedisSlidingWindowLimiter(
        client=shared_redis,
        key_prefix="nexus:rl",
        auth_lock_ttl_seconds=2.0,
        auth_lock_wait_timeout_seconds=0.08,
        auth_lock_retry_interval_seconds=0.01,
    )

    # 1. Release after exception.
    with pytest.raises(RuntimeError, match="boom"):
        async with worker_a.account_auth_guard("acct-1"):
            assert len(shared_redis.strings) == 1
            raise RuntimeError("boom")
    assert shared_redis.strings == {}

    # 2. Release after caller cancellation inside guard body.
    entered = asyncio.Event()

    async def _cancel_holder() -> None:
        async with worker_a.account_auth_guard("acct-2"):
            entered.set()
            await asyncio.sleep(2.0)

    holder_task = asyncio.create_task(_cancel_holder())
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    holder_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await holder_task
    assert shared_redis.strings == {}

    # 3. Contended wait timeout returns RateLimitError (429), and wrong token cannot release owner's lock.
    gate = asyncio.Event()
    holder_locked = asyncio.Event()

    async def _hold_lock() -> None:
        async with worker_a.account_auth_guard("acct-3"):
            holder_locked.set()
            await gate.wait()

    hold_task = asyncio.create_task(_hold_lock())
    try:
        await asyncio.wait_for(holder_locked.wait(), timeout=1.0)
        assert len(shared_redis.strings) == 1

        # Wrong token must never delete worker_a's active lock.
        assert await worker_b.release_auth_lock_token(key="acct-3", token="wrong-token") is False
        assert len(shared_redis.strings) == 1

        # Contended waiter times out cleanly with RateLimitError (429).
        with pytest.raises(RateLimitError) as exc_info:
            async with worker_b.account_auth_guard("acct-3"):
                pass  # pragma: no cover
        assert exc_info.value.status_code == 429

        # Cancelled waiter must NOT delete worker_a's active lock.
        worker_waiter = RedisSlidingWindowLimiter(
            client=shared_redis,
            key_prefix="nexus:rl",
            auth_lock_ttl_seconds=2.0,
            auth_lock_wait_timeout_seconds=2.0,
            auth_lock_retry_interval_seconds=0.05,
        )

        async def _waiting_worker() -> None:
            async with worker_waiter.account_auth_guard("acct-3"):
                pass  # pragma: no cover

        waiter_task = asyncio.create_task(_waiting_worker())
        await asyncio.sleep(0.02)
        waiter_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter_task
        assert len(shared_redis.strings) == 1
    finally:
        gate.set()
        await hold_task
    assert shared_redis.strings == {}

    # 4. Stale owner after TTL expiry must NEVER delete the new owner's lock.
    stale_entered = asyncio.Event()
    stale_proceed = asyncio.Event()

    async def _stalled_owner() -> None:
        async with worker_a.account_auth_guard("acct-stale"):
            stale_entered.set()
            await stale_proceed.wait()

    stale_task = asyncio.create_task(_stalled_owner())
    await asyncio.wait_for(stale_entered.wait(), timeout=1.0)
    assert len(shared_redis.strings) == 1
    first_token = next(iter(shared_redis.strings.values()))

    # Advance Redis clock past 2s lock TTL -> stale lock expires, worker_b acquires fresh token.
    clock.advance(3.0)
    fresh_entered = asyncio.Event()
    fresh_done = asyncio.Event()

    async def _fresh_owner() -> None:
        async with worker_b.account_auth_guard("acct-stale"):
            fresh_entered.set()
            await fresh_done.wait()

    fresh_task = asyncio.create_task(_fresh_owner())
    await asyncio.wait_for(fresh_entered.wait(), timeout=1.0)
    new_token = next(iter(shared_redis.strings.values()))
    assert new_token != first_token

    # Now stalled worker_a finishes and runs finally release -> must NOT delete worker_b's lock!
    stale_proceed.set()
    await stale_task
    assert next(iter(shared_redis.strings.values())) == new_token

    fresh_done.set()
    await fresh_task
    assert shared_redis.strings == {}


@pytest.mark.asyncio
async def test_distributed_auth_guard_fail_modes_and_no_sensitive_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outages respect fail_mode (prod closed 503 vs dev open), never leak PII/credentials in logs."""
    import app.core.rate_limit_redis as rl_redis_mod

    logged_warnings: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        rl_redis_mod.logger,
        "warning",
        lambda msg, *args, **kwargs: logged_warnings.append((str(msg), dict(kwargs))),
    )

    fake = _FakeRedisClient()
    fake.raise_on_command = RedisConnectionError(
        "Failed connecting to redis://user:supersecret@redis.internal:6379/0 for user@secret.com"
    )

    prod_limiter = RedisSlidingWindowLimiter(client=fake, fail_mode="open", app_env="production")
    with pytest.raises(ServiceUnavailableError) as exc_info:
        async with prod_limiter.account_auth_guard("sensitive.user@example.com"):
            pass  # pragma: no cover

    err_str = str(exc_info.value)
    log_str = repr(logged_warnings)
    for forbidden in ("supersecret", "redis.internal", "sensitive.user@example.com", "user@secret.com"):
        assert forbidden not in err_str
        assert forbidden not in log_str

    # Dev fail_mode="open" allows proceeding without silently falling back to in-memory lock.
    open_dev = RedisSlidingWindowLimiter(client=fake, fail_mode="open", app_env="development")
    ran = False
    async with open_dev.account_auth_guard("sensitive.user@example.com"):
        ran = True
    assert ran is True


def test_create_rate_limiter_factory_wiring_and_no_silent_fallback() -> None:
    """Stage 1: create_rate_limiter selects configured backend strictly without silent fallback."""
    mem_settings = Settings(APP_ENV="development", RATE_LIMIT_BACKEND="memory", _env_file=None)
    mem_limiter = create_rate_limiter(mem_settings)
    assert isinstance(mem_limiter, InMemorySlidingWindowLimiter)

    redis_settings = Settings(
        APP_ENV="production",
        DEBUG=False,
        JWT_SECRET_KEY="x9K2mP8qR4vT7wZ1bN5cF3hJ6lM0pS2uV8yA4dE7gI1k",
        DATABASE_URL="postgresql+psycopg://u:p@db:5432/nexus",
        BI_READONLY_DATABASE_URL="postgresql+psycopg://ro_u:ro_p@db:5432/nexus",
        GEMINI_API_KEY="m3N7pQ2rS6tV9xZ1bD4fH8jK0lM5nP7rT2vW6yA9cE3g",
        BACKEND_CORS_ORIGINS=["https://nexus.example.com"],
        ALLOWED_HOSTS=["api.example.com"],
        RATE_LIMIT_BACKEND="redis",
        RATE_LIMIT_REDIS_URL="rediss://:factory-secret@redis.example.com:6380/0",
        UVICORN_WORKERS=2,
        _env_file=None,
    )
    redis_limiter = create_rate_limiter(redis_settings)
    assert isinstance(redis_limiter, RedisSlidingWindowLimiter)
    assert isinstance(redis_limiter, RateLimiterBackend)

    bypassed_bad_backend = Settings.model_construct(RATE_LIMIT_BACKEND="invalid_backend")
    with pytest.raises(ConfigurationError, match="Unsupported RATE_LIMIT_BACKEND"):
        create_rate_limiter(bypassed_bad_backend)

    bypassed_missing_url = Settings.model_construct(
        RATE_LIMIT_BACKEND="redis",
        RATE_LIMIT_REDIS_URL=None,
        RATE_LIMIT_REDIS_KEY_PREFIX="nexus:rl",
        RATE_LIMIT_REDIS_CONNECT_TIMEOUT_SECONDS=2.0,
        RATE_LIMIT_REDIS_SOCKET_TIMEOUT_SECONDS=2.0,
        RATE_LIMIT_REDIS_MAX_CONNECTIONS=10,
        RATE_LIMIT_MAX_LEASES=100,
        RATE_LIMIT_FAIL_MODE="closed",
        APP_ENV="production",
        RATE_LIMIT_TRUSTED_PROXIES=[],
    )
    with pytest.raises(ConfigurationError, match="RATE_LIMIT_REDIS_URL"):
        create_rate_limiter(bypassed_missing_url)


def test_app_lifespan_initializes_and_closes_redis_rate_limiter() -> None:
    """FastAPI lifespan initializes RedisSlidingWindowLimiter and marks pool closed cleanly on shutdown."""
    settings = Settings(
        APP_ENV="development",
        RATE_LIMIT_BACKEND="redis",
        RATE_LIMIT_REDIS_URL="redis://localhost:6379/15",
        _env_file=None,
    )
    app = create_app(settings_override=settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        limiter = app.state.rate_limiter
        assert isinstance(limiter, RedisSlidingWindowLimiter)
        assert client.get("/api/v1/health").status_code == 200
        assert limiter._closed is False
    assert limiter._closed is True
