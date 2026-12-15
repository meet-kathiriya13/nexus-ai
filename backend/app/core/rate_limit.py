"""Bounded, app-scoped rate limiter, trusted proxy IP resolver, and auth rate-limit guards."""

import asyncio
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable, Sequence
import contextlib
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
import hashlib
import ipaddress
import math
import threading
import time
from typing import Any, Protocol, Union, runtime_checkable
import uuid

from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError, RateLimitError, ServiceUnavailableError
from app.core.logging import get_logger

logger = get_logger(__name__)

IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]
IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]


@dataclass
class _AccountLockEntry:
    """Ref-counted per-account async lock used to serialize auth verification without charging valid logins."""

    lock: asyncio.Lock
    waiters: int = 0


@dataclass(frozen=True)
class RateLimitRule:
    """Single sliding-window rate-limit policy for a normalized key."""

    key: str
    limit: int
    window_seconds: int


@dataclass
class _SlidingBucket:
    """Internal timestamp window state tracked per key."""

    timestamps: deque[float]
    ttl_seconds: float
    last_updated: float


@dataclass
class _AccountLockEntry:
    """Ref-counted per-account async lock used to serialize auth verification without charging valid logins."""

    lock: asyncio.Lock
    waiters: int = 0


@dataclass(frozen=True)
class LeaseRule:
    """Concurrency cap policy applied to a shared or per-user resource key."""

    key: str
    limit: int
    ttl_seconds: float
    error_message: str = "Too many concurrent requests in progress. Please try again later."


@dataclass
class _LeaseRecord:
    """Active lease tracked until explicitly released or TTL-expired."""

    lease_id: str
    keys: tuple[str, ...]
    ttl_seconds: float
    expires_at: float


@runtime_checkable
class RateLimiterBackend(Protocol):
    """Async-first rate limiter and concurrency-lease backend protocol."""

    @property
    def trusted_networks(self) -> tuple[IPNetwork, ...]: ...

    async def check_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None: ...

    async def consume_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None: ...

    async def reserve_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> "RateLimitReservation": ...

    async def reserve_chat_quotas(
        self,
        *,
        user_rules: Sequence[RateLimitRule],
        global_rule: RateLimitRule,
        user_error_message: str = "Chat rate limit exceeded. Please wait before sending more messages.",
        global_error_message: str = "AI service is experiencing high demand. Please retry shortly.",
    ) -> tuple["RateLimitReservation", "RateLimitReservation"]: ...

    async def reserve_agent_and_initial_gemini_quotas(
        self,
        *,
        agent_rules: Sequence[RateLimitRule],
        global_rule: RateLimitRule,
        agent_error_message: str = "Agent execution rate limit exceeded. Please try again later.",
        global_error_message: str = "AI service is experiencing high demand. Please retry shortly.",
    ) -> tuple["RateLimitReservation", "RateLimitReservation"]: ...

    async def refund_entries(self, entries: Sequence[tuple[str, Any]]) -> None: ...

    async def record(self, rule: RateLimitRule) -> int: ...

    def account_auth_guard(self, key: str) -> AbstractAsyncContextManager[None]: ...

    async def acquire_lease(
        self,
        rules: Sequence[LeaseRule],
        *,
        start_heartbeat: bool = False,
    ) -> "AcquiredLease": ...

    async def renew_lease(self, lease_id: str) -> bool: ...

    async def release_lease(self, lease_id: str) -> bool: ...

    async def active_lease_count(self, key: str | None = None) -> int: ...

    async def aclose(self) -> None: ...


class AcquiredLease:
    """Cancellation-safe, idempotent concurrency lease handle with optional atomic heartbeat."""

    def __init__(
        self,
        *,
        limiter: RateLimiterBackend | None,
        lease_id: str | None,
        ttl_seconds: float = 0.0,
    ) -> None:
        self._limiter = limiter
        self._lease_id = lease_id
        self._ttl_seconds = float(ttl_seconds)
        self._released = lease_id is None
        self._state_lock = threading.Lock()
        self._heartbeat_task: asyncio.Task[None] | None = None

    @property
    def lease_id(self) -> str | None:
        return self._lease_id

    @property
    def released(self) -> bool:
        with self._state_lock:
            return self._released

    @property
    def heartbeat_task(self) -> asyncio.Task[None] | None:
        with self._state_lock:
            return self._heartbeat_task

    def renew(self) -> bool:
        """Synchronously renew this lease when backed by an in-memory sync-capable limiter."""
        with self._state_lock:
            if self._released or self._limiter is None or self._lease_id is None:
                return False
            limiter = self._limiter
            lease_id = self._lease_id
        renew_sync = getattr(limiter, "renew_lease_sync", None)
        if callable(renew_sync):
            return bool(renew_sync(lease_id))
        return False

    async def renew_async(self) -> bool:
        """Atomically renew this lease asynchronously if active and unexpired."""
        with self._state_lock:
            if self._released or self._limiter is None or self._lease_id is None:
                return False
            limiter = self._limiter
            lease_id = self._lease_id
        renewed = await limiter.renew_lease(lease_id)
        if not renewed:
            return False
        with self._state_lock:
            return not self._released

    def start_heartbeat(self) -> None:
        """Start a single bounded background renewal task tied to this lease lifetime."""
        with self._state_lock:
            if (
                self._released
                or self._limiter is None
                or self._lease_id is None
                or self._ttl_seconds <= 0
                or self._heartbeat_task is not None
            ):
                return
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._heartbeat_task = loop.create_task(self._heartbeat_loop())

    async def _heartbeat_loop(self) -> None:
        interval = max(0.01, min(self._ttl_seconds / 3.0, 60.0))
        try:
            while True:
                await asyncio.sleep(interval)
                with self._state_lock:
                    if self._released:
                        return
                try:
                    if not await self.renew_async():
                        return
                except ServiceUnavailableError:
                    # Brief backend unavailability during heartbeat retries until TTL expires.
                    continue
        except asyncio.CancelledError:
            return

    def _mark_released_and_pop_heartbeat(
        self,
    ) -> tuple[RateLimiterBackend | None, str | None, asyncio.Task[None] | None]:
        with self._state_lock:
            if self._released:
                task = self._heartbeat_task
                if task is not None and not task.done():
                    task.cancel()
                return None, None, task
            self._released = True
            task = self._heartbeat_task
            if task is not None and not task.done():
                task.cancel()
            return self._limiter, self._lease_id, task

    def release(self) -> None:
        """Idempotently release this concurrency slot synchronously when supported by backend."""
        limiter, lease_id, _ = self._mark_released_and_pop_heartbeat()
        if limiter is not None and lease_id is not None:
            release_sync = getattr(limiter, "release_lease_sync", None)
            if callable(release_sync):
                release_sync(lease_id)

    async def release_async(self) -> None:
        """Idempotently release this lease asynchronously and await heartbeat task cleanup."""
        limiter, lease_id, task = self._mark_released_and_pop_heartbeat()
        try:
            if limiter is not None and lease_id is not None:
                await limiter.release_lease(lease_id)
        finally:
            if task is not None and not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    # With asyncio.shield, outer caller cancellation triggers while `task` is still running.
                    if not task.done():
                        task.add_done_callback(
                            lambda t: t.exception() if not t.cancelled() else None
                        )
                        raise
                except Exception:
                    pass

    async def __aenter__(self) -> "AcquiredLease":
        return self

    async def __aexit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        await self.release_async()


class RateLimitReservation:
    """Atomic, single-use quota reservation supporting pre-operation consume or clean rollback."""

    def __init__(
        self,
        *,
        limiter: RateLimiterBackend | None,
        entries: tuple[tuple[str, Any], ...],
    ) -> None:
        self._limiter = limiter
        self._entries = entries
        self._lock = threading.Lock()
        self._consumed = False
        self._refunded = False
        self._refund_in_progress = False

    def consume_once(self) -> bool:
        """Claim this reservation for an actual operation once; returns False if used, refunding, or refunded."""
        with self._lock:
            if self._consumed or self._refunded or self._refund_in_progress:
                return False
            self._consumed = True
            return True

    def refund(self) -> bool:
        """Synchronously roll back unused reserved slots when backed by a sync-capable backend."""
        with self._lock:
            if self._consumed or self._refunded or self._refund_in_progress:
                return False
            self._refunded = True
            limiter = self._limiter
            entries = self._entries
        if limiter is not None and entries:
            refund_sync = getattr(limiter, "refund_entries_sync", None)
            if callable(refund_sync):
                refund_sync(entries)
        return True

    async def refund_async(self) -> bool:
        """Roll back unused reserved slots asynchronously; retry-safe on remote failure or cancellation."""
        with self._lock:
            if self._consumed or self._refunded or self._refund_in_progress:
                return False
            limiter = self._limiter
            entries = self._entries
            if limiter is None or not entries:
                self._refunded = True
                return True
            self._refund_in_progress = True

        succeeded = False
        task = asyncio.ensure_future(limiter.refund_entries(entries))
        try:
            await asyncio.shield(task)
            succeeded = True
            return True
        except BaseException:
            # Consume late background exceptions if caller cancelled to avoid unretrieved-task warnings.
            task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
            raise
        finally:
            with self._lock:
                self._refund_in_progress = False
                if succeeded:
                    self._refunded = True


def _normalize_ip_address(raw_value: str) -> IPAddress | None:
    """Parse an IP literal cleanly, unwrapping IPv4-mapped IPv6 addresses to IPv4."""
    cleaned = raw_value.strip()
    if not cleaned or "%" in cleaned or any(ch.isspace() for ch in cleaned):
        return None
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    try:
        parsed = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        return parsed.ipv4_mapped
    return parsed


def compile_trusted_proxy_networks(entries: Sequence[str]) -> tuple[IPNetwork, ...]:
    """Compile validated CIDR strings into IPv4/IPv6 network objects."""
    networks: list[IPNetwork] = []
    for entry in entries:
        net = ipaddress.ip_network(entry, strict=False)
        if net.prefixlen == 0:
            continue
        networks.append(net)
    return tuple(networks)


def _is_in_networks(ip_obj: IPAddress, networks: Sequence[IPNetwork]) -> bool:
    """Return True if an IP matches any configured trusted network (same IP family)."""
    for net in networks:
        if ip_obj.version == net.version and ip_obj in net:
            return True
    return False


def extract_client_ip(
    request: Request,
    trusted_networks: Sequence[IPNetwork],
) -> str:
    """Resolve client IP safely, trusting forwarded headers only when the immediate peer is trusted."""
    peer_raw = (request.client.host if request.client and request.client.host else "").strip()
    if not peer_raw:
        return "unknown"

    peer_ip = _normalize_ip_address(peer_raw)
    if peer_ip is None:
        # Non-IP test host identifiers (e.g. Starlette "testclient") never trust forwarded headers.
        return peer_raw[:128]

    if not trusted_networks or not _is_in_networks(peer_ip, trusted_networks):
        return peer_ip.compressed

    raw_xff_headers = request.headers.getlist("x-forwarded-for")
    if raw_xff_headers:
        raw_hops = [
            part.strip()
            for header_val in raw_xff_headers
            for part in header_val.split(",")
            if part.strip()
        ]
        if raw_hops:
            parsed_hops: list[IPAddress] = []
            for hop in reversed(raw_hops):
                hop_ip = _normalize_ip_address(hop)
                if hop_ip is None:
                    # Reject spoofed/malformed X-Forwarded-For chains cleanly by falling back to peer IP.
                    return peer_ip.compressed
                if not _is_in_networks(hop_ip, trusted_networks):
                    return hop_ip.compressed
                parsed_hops.append(hop_ip)
            # Every hop in the chain belonged to a trusted proxy; pick the leftmost valid proxy hop.
            return parsed_hops[-1].compressed

    raw_real_ip = request.headers.get("x-real-ip", "").strip()
    if raw_real_ip:
        real_ip = _normalize_ip_address(raw_real_ip)
        if real_ip is not None:
            return real_ip.compressed

    return peer_ip.compressed


def hash_account_identifier(email: str) -> str:
    """Hash a normalized email address into a fixed-length key suffix to avoid storing PII in buckets."""
    normalized = email.strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


class InMemorySlidingWindowLimiter:
    """Thread-safe and async-safe bounded sliding-window rate limiter stored per FastAPI app."""

    def __init__(
        self,
        *,
        max_keys: int = 10000,
        max_leases: int = 10000,
        trusted_proxies: Sequence[str] = (),
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_keys = max(1, int(max_keys))
        self._max_leases = max(1, int(max_leases))
        self._trusted_networks = compile_trusted_proxy_networks(trusted_proxies)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, _SlidingBucket] = OrderedDict()
        self._active_leases: dict[str, _LeaseRecord] = {}
        self._lease_buckets: dict[str, set[str]] = {}
        self._account_locks: dict[str, _AccountLockEntry] = {}

    @property
    def trusted_networks(self) -> tuple[IPNetwork, ...]:
        return self._trusted_networks

    @property
    def max_keys(self) -> int:
        return self._max_keys

    def active_key_count(self) -> int:
        """Return number of tracked buckets after purging expired entries."""
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            return len(self._buckets)

    @staticmethod
    def _trim_bucket(bucket: _SlidingBucket, now: float, window_seconds: int) -> None:
        cutoff = now - window_seconds
        while bucket.timestamps and bucket.timestamps[0] <= cutoff:
            bucket.timestamps.popleft()

    def _prune_expired_locked(self, now: float) -> None:
        expired_keys = [
            key
            for key, bucket in self._buckets.items()
            if not bucket.timestamps or (bucket.timestamps[-1] <= now - bucket.ttl_seconds)
        ]
        for key in expired_keys:
            del self._buckets[key]

    def _ensure_capacity_locked(self, additional_keys: int, now: float) -> None:
        if additional_keys <= 0 or len(self._buckets) + additional_keys <= self._max_keys:
            return
        self._prune_expired_locked(now)
        if len(self._buckets) + additional_keys <= self._max_keys:
            return
        logger.warning(
            "In-memory rate limiter key capacity reached",
            extra={"active_keys": len(self._buckets), "max_keys": self._max_keys},
        )
        raise RateLimitError(
            "Service is currently busy. Please try again later.",
            retry_after=5,
        )

    def check_many_sync(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None:
        """Check whether all rules currently allow another event without mutating any bucket."""
        with self._lock:
            now = self._clock()
            max_retry_after = 0
            for rule in rules:
                bucket = self._buckets.get(rule.key)
                if bucket is None:
                    continue
                self._trim_bucket(bucket, now, rule.window_seconds)
                if len(bucket.timestamps) >= rule.limit:
                    wait_seconds = math.ceil(bucket.timestamps[0] + rule.window_seconds - now)
                    max_retry_after = max(max_retry_after, max(1, wait_seconds))
            if max_retry_after > 0:
                raise RateLimitError(error_message, retry_after=max_retry_after)

    def consume_many_sync(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None:
        """Atomically verify all rules and record one event per rule only when every rule passes."""
        self.reserve_many_sync(rules, error_message=error_message)

    def _reserve_rule_groups_sync(
        self,
        rule_groups: Sequence[tuple[Sequence[RateLimitRule], str]],
    ) -> tuple[RateLimitReservation, ...]:
        """Atomically verify and reserve multiple rule groups under one lock acquisition."""
        if not any(rules for rules, _ in rule_groups):
            return tuple(RateLimitReservation(limiter=None, entries=()) for _ in rule_groups)

        with self._lock:
            now = self._clock()
            max_retry_after = 0
            failing_msg = ""
            unique_new_keys: set[str] = set()

            for rules, err_msg in rule_groups:
                for rule in rules:
                    bucket = self._buckets.get(rule.key)
                    if bucket is None:
                        unique_new_keys.add(rule.key)
                        continue
                    self._trim_bucket(bucket, now, rule.window_seconds)
                    if len(bucket.timestamps) >= rule.limit:
                        wait_seconds = math.ceil(bucket.timestamps[0] + rule.window_seconds - now)
                        if not failing_msg:
                            failing_msg = err_msg
                        max_retry_after = max(max_retry_after, max(1, wait_seconds))

            if max_retry_after > 0:
                raise RateLimitError(failing_msg, retry_after=max_retry_after)

            self._ensure_capacity_locked(len(unique_new_keys), now)

            reservations: list[RateLimitReservation] = []
            for rules, _ in rule_groups:
                reserved: list[tuple[str, float]] = []
                for rule in rules:
                    bucket = self._buckets.get(rule.key)
                    if bucket is None:
                        bucket = _SlidingBucket(
                            timestamps=deque(),
                            ttl_seconds=float(rule.window_seconds),
                            last_updated=now,
                        )
                        self._buckets[rule.key] = bucket
                    else:
                        bucket.ttl_seconds = max(bucket.ttl_seconds, float(rule.window_seconds))
                        bucket.last_updated = now
                        self._buckets.move_to_end(rule.key)
                    bucket.timestamps.append(now)
                    reserved.append((rule.key, now))
                reservations.append(
                    RateLimitReservation(
                        limiter=self if reserved else None,
                        entries=tuple(reserved),
                    )
                )
            return tuple(reservations)

    def reserve_many_sync(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> RateLimitReservation:
        """Atomically verify and reserve all rules, returning a single-use RateLimitReservation."""
        return self._reserve_rule_groups_sync(((rules, error_message),))[0]

    def refund_entries_sync(self, entries: Sequence[tuple[str, float]]) -> None:
        """Remove one reserved timestamp per (key, ts) entry if still tracked in its bucket."""
        with self._lock:
            for key, ts in entries:
                bucket = self._buckets.get(key)
                if bucket is None:
                    continue
                try:
                    bucket.timestamps.remove(ts)
                except ValueError:
                    continue
                if not bucket.timestamps:
                    del self._buckets[key]

    def record_sync(self, rule: RateLimitRule) -> int:
        """Record one event unconditionally (used after failed auth) within bounded key capacity."""
        with self._lock:
            now = self._clock()
            bucket = self._buckets.get(rule.key)
            if bucket is None:
                self._ensure_capacity_locked(1, now)
                bucket = _SlidingBucket(
                    timestamps=deque(),
                    ttl_seconds=float(rule.window_seconds),
                    last_updated=now,
                )
                self._buckets[rule.key] = bucket
            else:
                self._trim_bucket(bucket, now, rule.window_seconds)
                bucket.ttl_seconds = max(bucket.ttl_seconds, float(rule.window_seconds))
                bucket.last_updated = now
                self._buckets.move_to_end(rule.key)
            bucket.timestamps.append(now)
            return len(bucket.timestamps)

    async def check_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None:
        """Async wrapper for non-mutating multi-rule check."""
        self.check_many_sync(rules, error_message=error_message)

    async def consume_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> None:
        """Async wrapper for atomic multi-rule consume."""
        self.consume_many_sync(rules, error_message=error_message)

    async def reserve_many(
        self,
        rules: Sequence[RateLimitRule],
        *,
        error_message: str = "Too many requests. Please try again later.",
    ) -> RateLimitReservation:
        """Async wrapper for atomic multi-rule reservation."""
        return self.reserve_many_sync(rules, error_message=error_message)

    async def reserve_chat_quotas(
        self,
        *,
        user_rules: Sequence[RateLimitRule],
        global_rule: RateLimitRule,
        user_error_message: str = "Chat rate limit exceeded. Please wait before sending more messages.",
        global_error_message: str = "AI service is experiencing high demand. Please retry shortly.",
    ) -> tuple[RateLimitReservation, RateLimitReservation]:
        """Atomically reserve user chat quotas and global Gemini slot under one lock acquisition."""
        user_res, gemini_res = self._reserve_rule_groups_sync(
            ((user_rules, user_error_message), ((global_rule,), global_error_message))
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
        agent_res, gemini_res = self._reserve_rule_groups_sync(
            ((agent_rules, agent_error_message), ((global_rule,), global_error_message))
        )
        return agent_res, gemini_res

    async def refund_entries(self, entries: Sequence[tuple[str, Any]]) -> None:
        """Async wrapper for rolling back reserved timestamp entries."""
        self.refund_entries_sync(entries)

    async def record(self, rule: RateLimitRule) -> int:
        """Async wrapper for recording an event."""
        return self.record_sync(rule)

    @contextlib.asynccontextmanager
    async def account_auth_guard(self, key: str) -> AsyncIterator[None]:
        """Serialize same-account credential verification so failed-login checks stay race-free without charging valid logins."""
        with self._lock:
            entry = self._account_locks.get(key)
            if entry is None:
                if len(self._account_locks) >= self._max_keys:
                    logger.warning(
                        "In-memory account auth lock capacity reached",
                        extra={"active_auth_locks": len(self._account_locks), "max_keys": self._max_keys},
                    )
                    raise RateLimitError(
                        "Service is currently busy. Please try again later.",
                        retry_after=5,
                    )
                entry = _AccountLockEntry(lock=asyncio.Lock(), waiters=0)
                self._account_locks[key] = entry
            entry.waiters += 1
        acquired = False
        try:
            await entry.lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                entry.lock.release()
            with self._lock:
                current = self._account_locks.get(key)
                if current is entry:
                    entry.waiters -= 1
                    if entry.waiters <= 0:
                        del self._account_locks[key]

    def _prune_expired_leases_locked(self, now: float) -> None:
        expired_ids = [
            lease_id
            for lease_id, record in self._active_leases.items()
            if record.expires_at <= now
        ]
        for lease_id in expired_ids:
            self._remove_lease_locked(lease_id)

    def _remove_lease_locked(self, lease_id: str) -> bool:
        record = self._active_leases.pop(lease_id, None)
        if record is None:
            return False
        for key in record.keys:
            holders = self._lease_buckets.get(key)
            if holders is not None:
                holders.discard(lease_id)
                if not holders:
                    del self._lease_buckets[key]
        return True

    def active_lease_count_sync(self, key: str | None = None) -> int:
        """Return currently held leases (globally or for one key) after pruning expired TTLs."""
        with self._lock:
            now = self._clock()
            self._prune_expired_leases_locked(now)
            if key is None:
                return len(self._active_leases)
            return len(self._lease_buckets.get(key, ()))

    async def active_lease_count(self, key: str | None = None) -> int:
        """Async protocol method returning currently held leases after pruning expired TTLs."""
        return self.active_lease_count_sync(key)

    def acquire_lease_sync(self, rules: Sequence[LeaseRule]) -> AcquiredLease:
        """Non-blockingly acquire one atomic concurrency lease across all specified rules."""
        if not rules:
            return AcquiredLease(limiter=None, lease_id=None)

        with self._lock:
            now = self._clock()
            self._prune_expired_leases_locked(now)

            if len(self._active_leases) >= self._max_leases:
                logger.warning(
                    "In-memory concurrency lease capacity reached",
                    extra={"active_leases": len(self._active_leases), "max_leases": self._max_leases},
                )
                raise RateLimitError(
                    "Service concurrency capacity reached. Please try again later.",
                    retry_after=5,
                )

            for rule in rules:
                holders = self._lease_buckets.get(rule.key, set())
                if len(holders) >= rule.limit:
                    earliest = min(
                        (
                            self._active_leases[lid].expires_at
                            for lid in holders
                            if lid in self._active_leases
                        ),
                        default=now + 5.0,
                    )
                    retry_after = max(1, min(30, math.ceil(earliest - now)))
                    raise RateLimitError(rule.error_message, retry_after=retry_after)

            lease_id = uuid.uuid4().hex
            max_ttl = max(float(r.ttl_seconds) for r in rules)
            keys = tuple(dict.fromkeys(r.key for r in rules))
            self._active_leases[lease_id] = _LeaseRecord(
                lease_id=lease_id,
                keys=keys,
                ttl_seconds=max_ttl,
                expires_at=now + max_ttl,
            )
            for key in keys:
                self._lease_buckets.setdefault(key, set()).add(lease_id)
            return AcquiredLease(limiter=self, lease_id=lease_id, ttl_seconds=max_ttl)

    def renew_lease_sync(self, lease_id: str) -> bool:
        """Atomically extend lease expiration if still active and unexpired; never resurrects."""
        with self._lock:
            now = self._clock()
            record = self._active_leases.get(lease_id)
            if record is None:
                return False
            if record.expires_at <= now:
                self._remove_lease_locked(lease_id)
                return False
            record.expires_at = now + record.ttl_seconds
            return True

    def release_lease_sync(self, lease_id: str) -> bool:
        """Idempotently release an active concurrency lease by ID."""
        with self._lock:
            return self._remove_lease_locked(lease_id)

    async def acquire_lease(
        self,
        rules: Sequence[LeaseRule],
        *,
        start_heartbeat: bool = False,
    ) -> AcquiredLease:
        """Async wrapper for non-blocking concurrency lease acquisition."""
        lease = self.acquire_lease_sync(rules)
        if start_heartbeat:
            lease.start_heartbeat()
        return lease

    async def renew_lease(self, lease_id: str) -> bool:
        """Async protocol wrapper for atomic lease extension."""
        return self.renew_lease_sync(lease_id)

    async def release_lease(self, lease_id: str) -> bool:
        """Async protocol wrapper for idempotent lease release."""
        return self.release_lease_sync(lease_id)

    async def ping(self) -> bool:
        """Return True cleanly for in-memory rate-limiter readiness probes."""
        return True

    async def aclose(self) -> None:
        """Cleanly close any backend resources (no-op for in-memory limiter)."""
        return None


def create_rate_limiter(settings: Settings) -> RateLimiterBackend:
    """Create the configured app-scoped rate limiter backend without silent fallback."""
    backend = str(settings.RATE_LIMIT_BACKEND).strip().lower()
    if backend == "memory":
        return InMemorySlidingWindowLimiter(
            max_keys=settings.RATE_LIMIT_MAX_KEYS,
            max_leases=settings.RATE_LIMIT_MAX_LEASES,
            trusted_proxies=settings.RATE_LIMIT_TRUSTED_PROXIES,
        )
    if backend == "redis":
        from app.core.rate_limit_redis import RedisSlidingWindowLimiter

        return RedisSlidingWindowLimiter.from_settings(settings)
    raise ConfigurationError(f"Unsupported RATE_LIMIT_BACKEND: '{settings.RATE_LIMIT_BACKEND}'.")


def get_rate_limiter(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> RateLimiterBackend:
    """Return the app-scoped rate limiter instance (lazily created on app.state if needed)."""
    limiter: RateLimiterBackend | None = getattr(
        request.app.state, "rate_limiter", None
    )
    if limiter is None:
        limiter = create_rate_limiter(settings)
        request.app.state.rate_limiter = limiter
    return limiter


def get_trusted_client_ip(
    request: Request,
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
) -> str:
    """Resolve the normalized client IP for the current request using trusted proxy settings."""
    return extract_client_ip(request, limiter.trusted_networks)


async def enforce_register_rate_limit(
    client_ip: str = Depends(get_trusted_client_ip),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce hourly and 10-minute burst IP rate limits on registration before hashing."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.consume_many(
        (
            RateLimitRule(
                key=f"auth:register:ip:burst:{client_ip}",
                limit=settings.RATE_LIMIT_AUTH_REGISTER_IP_BURST,
                window_seconds=settings.RATE_LIMIT_AUTH_REGISTER_IP_BURST_WINDOW_SECONDS,
            ),
            RateLimitRule(
                key=f"auth:register:ip:hour:{client_ip}",
                limit=settings.RATE_LIMIT_AUTH_REGISTER_IP,
                window_seconds=settings.RATE_LIMIT_AUTH_REGISTER_IP_WINDOW_SECONDS,
            ),
        ),
        error_message="Too many registration attempts. Please try again later.",
    )


async def enforce_login_ip_rate_limit(
    client_ip: str = Depends(get_trusted_client_ip),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce per-IP login request limit before credential verification."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.consume_many(
        (
            RateLimitRule(
                key=f"auth:login:ip:{client_ip}",
                limit=settings.RATE_LIMIT_AUTH_LOGIN_IP,
                window_seconds=settings.RATE_LIMIT_AUTH_LOGIN_IP_WINDOW_SECONDS,
            ),
        ),
        error_message="Too many login attempts from this network. Please try again later.",
    )


def build_login_account_rule(email: str, settings: Settings) -> RateLimitRule:
    """Build the account-level failed-login rule for a normalized email identifier."""
    digest = hash_account_identifier(email)
    return RateLimitRule(
        key=f"auth:login:account:{digest}",
        limit=settings.RATE_LIMIT_AUTH_LOGIN_ACCOUNT,
        window_seconds=settings.RATE_LIMIT_AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS,
    )


def login_account_guard(
    *,
    email: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> AbstractAsyncContextManager[None]:
    """Return an account-scoped async guard serializing login verification when rate limiting is enabled."""
    if not settings.RATE_LIMIT_ENABLED:
        return contextlib.nullcontext()
    rule = build_login_account_rule(email, settings)
    return limiter.account_auth_guard(rule.key)


def global_gemini_rule(settings: Settings) -> RateLimitRule:
    """Global Gemini API operation ceiling across chat, agent, BI, and RAG calls."""
    return RateLimitRule(
        key="ai:gemini:global",
        limit=settings.RATE_LIMIT_GLOBAL_GEMINI_RPM,
        window_seconds=60,
    )


async def check_global_gemini_quota(
    limiter: RateLimiterBackend | None,
    settings: Settings,
) -> None:
    """Non-mutating async pre-flight check verifying the global Gemini RPM budget is not exhausted."""
    if limiter is None or not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.check_many(
        (global_gemini_rule(settings),),
        error_message="AI service is experiencing high demand. Please retry shortly.",
    )


async def consume_global_gemini_quota(
    limiter: RateLimiterBackend | None,
    settings: Settings,
) -> None:
    """Asynchronously charge one actual Gemini operation against the global ceiling."""
    if limiter is None or not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.consume_many(
        (global_gemini_rule(settings),),
        error_message="AI service is experiencing high demand. Please retry shortly.",
    )


async def enforce_chat_user_limits(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> None:
    """Enforce per-user chat RPM/daily budgets and non-mutating global Gemini pre-check."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.consume_many(
        (
            RateLimitRule(
                key=f"ai:chat:user:min:{user_id}",
                limit=settings.RATE_LIMIT_CHAT_USER_RPM,
                window_seconds=60,
            ),
            RateLimitRule(
                key=f"ai:chat:user:day:{user_id}",
                limit=settings.RATE_LIMIT_CHAT_USER_DAILY,
                window_seconds=86400,
            ),
        ),
        error_message="Chat rate limit exceeded. Please wait before sending more messages.",
    )
    await check_global_gemini_quota(limiter, settings)


async def reserve_chat_quotas(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> tuple[RateLimitReservation, RateLimitReservation]:
    """Atomically reserve per-user chat RPM/daily slots AND one global Gemini slot together."""
    if not settings.RATE_LIMIT_ENABLED:
        empty = RateLimitReservation(limiter=None, entries=())
        return empty, empty

    user_rules = (
        RateLimitRule(
            key=f"ai:chat:user:min:{user_id}",
            limit=settings.RATE_LIMIT_CHAT_USER_RPM,
            window_seconds=60,
        ),
        RateLimitRule(
            key=f"ai:chat:user:day:{user_id}",
            limit=settings.RATE_LIMIT_CHAT_USER_DAILY,
            window_seconds=86400,
        ),
    )
    global_rule = global_gemini_rule(settings)
    return await limiter.reserve_chat_quotas(
        user_rules=user_rules,
        global_rule=global_rule,
        user_error_message="Chat rate limit exceeded. Please wait before sending more messages.",
        global_error_message="AI service is experiencing high demand. Please retry shortly.",
    )


async def acquire_sse_stream_lease(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> AcquiredLease:
    """Acquire a concurrent SSE stream slot with automatic heartbeat renewal."""
    if not settings.RATE_LIMIT_ENABLED:
        return AcquiredLease(limiter=None, lease_id=None)
    return await limiter.acquire_lease(
        (
            LeaseRule(
                key=f"ai:sse:user:{user_id}",
                limit=settings.RATE_LIMIT_CHAT_MAX_CONCURRENT_STREAMS,
                ttl_seconds=settings.RATE_LIMIT_LEASE_TTL_SECONDS,
                error_message="Too many concurrent streaming responses open for your account.",
            ),
        ),
        start_heartbeat=True,
    )


async def check_agent_execution_limits(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> None:
    """Non-mutating check of per-user Agent rate limits and global Gemini quota."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.check_many(
        (
            RateLimitRule(
                key=f"ai:agent:user:min:{user_id}",
                limit=settings.RATE_LIMIT_AGENT_USER_RPM,
                window_seconds=60,
            ),
            RateLimitRule(
                key=f"ai:agent:user:day:{user_id}",
                limit=settings.RATE_LIMIT_AGENT_USER_DAILY,
                window_seconds=86400,
            ),
        ),
        error_message="Agent execution rate limit exceeded. Please try again later.",
    )
    await check_global_gemini_quota(limiter, settings)


async def consume_agent_execution_limits(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> None:
    """Consume per-user Agent RPM/daily quota and verify global Gemini pre-check."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.consume_many(
        (
            RateLimitRule(
                key=f"ai:agent:user:min:{user_id}",
                limit=settings.RATE_LIMIT_AGENT_USER_RPM,
                window_seconds=60,
            ),
            RateLimitRule(
                key=f"ai:agent:user:day:{user_id}",
                limit=settings.RATE_LIMIT_AGENT_USER_DAILY,
                window_seconds=86400,
            ),
        ),
        error_message="Agent execution rate limit exceeded. Please try again later.",
    )
    await check_global_gemini_quota(limiter, settings)


async def reserve_agent_and_initial_gemini_quotas(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> tuple[RateLimitReservation, RateLimitReservation]:
    """Atomically reserve per-user Agent RPM/daily slots + 1 initial global Gemini slot for approval resume."""
    if not settings.RATE_LIMIT_ENABLED:
        empty = RateLimitReservation(limiter=None, entries=())
        return empty, empty

    agent_rules = (
        RateLimitRule(
            key=f"ai:agent:user:min:{user_id}",
            limit=settings.RATE_LIMIT_AGENT_USER_RPM,
            window_seconds=60,
        ),
        RateLimitRule(
            key=f"ai:agent:user:day:{user_id}",
            limit=settings.RATE_LIMIT_AGENT_USER_DAILY,
            window_seconds=86400,
        ),
    )
    global_rule = global_gemini_rule(settings)
    return await limiter.reserve_agent_and_initial_gemini_quotas(
        agent_rules=agent_rules,
        global_rule=global_rule,
        agent_error_message="Agent execution rate limit exceeded. Please try again later.",
        global_error_message="AI service is experiencing high demand. Please retry shortly.",
    )


async def acquire_agent_run_lease(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> AcquiredLease:
    """Acquire an in-flight LangGraph execution lease with automatic heartbeat renewal."""
    if not settings.RATE_LIMIT_ENABLED:
        return AcquiredLease(limiter=None, lease_id=None)
    return await limiter.acquire_lease(
        (
            LeaseRule(
                key=f"ai:agent:concurrent:user:{user_id}",
                limit=settings.RATE_LIMIT_AGENT_MAX_CONCURRENT_RUNS,
                ttl_seconds=settings.RATE_LIMIT_LEASE_TTL_SECONDS,
                error_message="Maximum concurrent agent executions reached for your account.",
            ),
        ),
        start_heartbeat=True,
    )


async def enforce_upload_rate_limits(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> None:
    """Enforce per-user document upload frequency limits and global Gemini pre-check."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.consume_many(
        (
            RateLimitRule(
                key=f"rag:upload:user:min:{user_id}",
                limit=settings.RATE_LIMIT_UPLOAD_USER_RPM,
                window_seconds=60,
            ),
            RateLimitRule(
                key=f"rag:upload:user:hour:{user_id}",
                limit=settings.RATE_LIMIT_UPLOAD_USER_HOURLY,
                window_seconds=3600,
            ),
        ),
        error_message="Document upload rate limit exceeded. Please try again later.",
    )
    await check_global_gemini_quota(limiter, settings)


async def acquire_upload_ingestion_lease(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> AcquiredLease:
    """Atomically acquire per-user and global document ingestion concurrency slots with heartbeat."""
    if not settings.RATE_LIMIT_ENABLED:
        return AcquiredLease(limiter=None, lease_id=None)
    return await limiter.acquire_lease(
        (
            LeaseRule(
                key=f"rag:upload:concurrent:user:{user_id}",
                limit=settings.RATE_LIMIT_UPLOAD_MAX_CONCURRENT_USER,
                ttl_seconds=settings.RATE_LIMIT_LEASE_TTL_SECONDS,
                error_message="A document ingestion is already in progress for your account.",
            ),
            LeaseRule(
                key="rag:upload:concurrent:global",
                limit=settings.RATE_LIMIT_UPLOAD_MAX_CONCURRENT_GLOBAL,
                ttl_seconds=settings.RATE_LIMIT_LEASE_TTL_SECONDS,
                error_message="Document processing capacity is currently full. Please retry shortly.",
            ),
        ),
        start_heartbeat=True,
    )


async def enforce_rag_search_limits(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> None:
    """Enforce per-user RAG semantic search rate limit and global Gemini pre-check."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.consume_many(
        (
            RateLimitRule(
                key=f"rag:search:user:min:{user_id}",
                limit=settings.RATE_LIMIT_RAG_SEARCH_USER_RPM,
                window_seconds=60,
            ),
        ),
        error_message="Document search rate limit exceeded. Please try again later.",
    )
    await check_global_gemini_quota(limiter, settings)


async def enforce_mcp_limits(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> None:
    """Enforce per-user MCP discovery and health check rate limit."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.consume_many(
        (
            RateLimitRule(
                key=f"mcp:ops:user:min:{user_id}",
                limit=settings.RATE_LIMIT_MCP_USER_RPM,
                window_seconds=60,
            ),
        ),
        error_message="MCP inspection rate limit exceeded. Please wait before retrying.",
    )


async def enforce_crud_limits(
    *,
    user_id: str,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> None:
    """Enforce standard authenticated API CRUD rate limit per user."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    await limiter.consume_many(
        (
            RateLimitRule(
                key=f"api:crud:user:min:{user_id}",
                limit=settings.RATE_LIMIT_CRUD_USER_RPM,
                window_seconds=60,
            ),
        ),
        error_message="API request rate limit exceeded. Please slow down.",
    )
