"""Application configuration loaded strictly from environment variables."""

from functools import lru_cache
import ipaddress
import json
import re
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ALLOWED_JWT_ALGORITHMS = ("HS256", "HS384", "HS512")
ALLOWED_REDIS_SCHEMES = frozenset({"redis", "rediss"})
_PRODUCTION_ENVS = frozenset({"production", "staging"})
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_REDIS_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,63}$")
_OBFUSCATED_IP_RE = re.compile(
    r"^(?:0x[0-9a-f]+|0[0-7]*|[0-9]+)(?:\.(?:0x[0-9a-f]+|0[0-7]*|[0-9]+)){0,3}$"
)
_LOCALHOST_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
_SPECIAL_NON_GLOBAL_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("100.64.0.0/10"),   # CGNAT (RFC 6598)
    ipaddress.ip_network("192.0.0.0/24"),    # IETF Protocol Assignments
    ipaddress.ip_network("192.0.2.0/24"),    # TEST-NET-1
    ipaddress.ip_network("198.18.0.0/15"),   # Benchmarking
    ipaddress.ip_network("198.51.100.0/24"), # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),  # TEST-NET-3
    ipaddress.ip_network("224.0.0.0/4"),     # IPv4 Multicast
    ipaddress.ip_network("240.0.0.0/4"),     # Future use / Broadcast
    ipaddress.ip_network("2001:db8::/32"),   # IPv6 Documentation
    ipaddress.ip_network("ff00::/8"),        # IPv6 Multicast
)


def is_obfuscated_ip_host(host: str) -> bool:
    """Return True if host looks like a non-canonical decimal, octal, hex, or short IPv4 literal."""
    cleaned = host.strip().lower().rstrip(".")
    if not cleaned:
        return False
    try:
        ipaddress.ip_address(cleaned)
        return False
    except ValueError:
        pass
    return bool(_OBFUSCATED_IP_RE.match(cleaned))


def check_globally_routable_ip(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> str | None:
    """Return an error reason if IP is private, loopback, link-local, CGNAT, multicast, or non-global."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            mapped_err = check_globally_routable_ip(ip_obj.ipv4_mapped)
            if mapped_err is not None:
                return f"IPv4-mapped address rejected ({mapped_err})"
        if ip_obj.sixtofour is not None:
            six_err = check_globally_routable_ip(ip_obj.sixtofour)
            if six_err is not None:
                return f"6to4 address rejected ({six_err})"
        if ip_obj.teredo is not None:
            for inner in ip_obj.teredo:
                teredo_err = check_globally_routable_ip(inner)
                if teredo_err is not None:
                    return f"Teredo address rejected ({teredo_err})"

    if ip_obj.is_loopback:
        return "loopback address"
    if ip_obj.is_link_local:
        return "link-local address"
    if ip_obj.is_private:
        return "private address"
    if ip_obj.is_multicast:
        return "multicast address"
    if ip_obj.is_reserved:
        return "reserved address"
    if ip_obj.is_unspecified:
        return "unspecified address"
    if not ip_obj.is_global:
        return "non-global address"
    if any(ip_obj in net for net in _SPECIAL_NON_GLOBAL_NETWORKS):
        return "special-purpose non-public range"
    return None
_PLACEHOLDER_MARKERS = (
    "change_me",
    "changeme",
    "replace_me",
    "replaceme",
    "placeholder",
    "your_gemini_api_key",
    "your-secret",
)


def is_placeholder_secret(value: str) -> bool:
    """Return True if a secret value contains obvious template/placeholder text or zero entropy."""
    cleaned = value.strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    if len(cleaned) >= 8 and len(set(cleaned)) == 1:
        return True
    return False


def _normalize_pg_or_sqlite_scheme(scheme: str) -> str:
    return scheme.strip().lower()


def _validate_bi_readonly_distinct(
    *,
    ro_secret: SecretStr,
    db_secret: SecretStr,
    env_name: str,
) -> None:
    """Ensure BI_READONLY_DATABASE_URL does not reuse primary DATABASE_URL or its PostgreSQL role."""
    ro_raw = ro_secret.get_secret_value().strip()
    db_raw = db_secret.get_secret_value().strip()
    if ro_raw == db_raw:
        raise ValueError(
            f"BI_READONLY_DATABASE_URL must not reuse primary DATABASE_URL when APP_ENV is '{env_name}'."
        )
    parsed_ro = urlsplit(ro_raw)
    parsed_db = urlsplit(db_raw)
    if (
        parsed_ro.scheme.lower().startswith("postgresql")
        and parsed_db.scheme.lower().startswith("postgresql")
        and (parsed_ro.username or "") == (parsed_db.username or "")
    ):
        raise ValueError(
            f"BI_READONLY_DATABASE_URL must use a dedicated read-only role distinct from DATABASE_URL when APP_ENV is '{env_name}'."
        )


def normalize_http_domain_pattern(raw_entry: str) -> str:
    """Normalize and validate an exact hostname, public IP, or `*.domain.tld` allowlist entry."""
    cleaned = raw_entry.strip().lower().rstrip(".")
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("MCP_ALLOWED_HTTP_DOMAINS entries must not be empty or contain whitespace.")
    if "%" in cleaned:
        raise ValueError("MCP_ALLOWED_HTTP_DOMAINS entries must not contain IPv6 zone IDs.")
    if any(sep in cleaned for sep in ("://", "/", "?", "#", "@")):
        raise ValueError(
            "MCP_ALLOWED_HTTP_DOMAINS entries must contain hostnames only (no scheme or path)."
        )

    is_wildcard = cleaned.startswith("*.")
    if "*" in (cleaned[2:] if is_wildcard else cleaned):
        raise ValueError(
            "MCP_ALLOWED_HTTP_DOMAINS wildcards must only use leading '*.' subdomain form."
        )

    host_part = cleaned[2:] if is_wildcard else cleaned
    unbracketed = host_part[1:-1] if host_part.startswith("[") and host_part.endswith("]") else host_part
    if not is_wildcard:
        try:
            ip_obj = ipaddress.ip_address(unbracketed)
        except ValueError:
            ip_obj = None
        if ip_obj is not None:
            reason = check_globally_routable_ip(ip_obj)
            if reason is not None:
                raise ValueError(
                    f"MCP_ALLOWED_HTTP_DOMAINS cannot allow non-global IP ({reason})."
                )
            return ip_obj.compressed

    if ":" in cleaned:
        raise ValueError("MCP_ALLOWED_HTTP_DOMAINS entries must not contain ports.")
    if is_obfuscated_ip_host(host_part):
        raise ValueError("MCP_ALLOWED_HTTP_DOMAINS entries must not use obfuscated IP literals.")

    try:
        ascii_host = host_part.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise ValueError("MCP_ALLOWED_HTTP_DOMAINS contains an invalid IDNA domain.") from exc

    if len(ascii_host) > 253 or ".." in ascii_host:
        raise ValueError("MCP_ALLOWED_HTTP_DOMAINS contains a malformed domain.")

    labels = ascii_host.split(".")
    if is_wildcard:
        if len(labels) < 2:
            raise ValueError(
                "MCP_ALLOWED_HTTP_DOMAINS wildcard entries must include at least two domain labels (e.g., '*.example.com')."
            )
        if all(label.isdigit() for label in labels):
            raise ValueError("MCP_ALLOWED_HTTP_DOMAINS wildcard entries must use domain names, not IPs.")
    if not all(_DNS_LABEL_RE.match(label) for label in labels):
        raise ValueError("MCP_ALLOWED_HTTP_DOMAINS contains invalid hostname labels.")

    return f"*.{ascii_host}" if is_wildcard else ascii_host


def _validate_required_secret(
    secret: SecretStr | None,
    *,
    field_name: str,
    env_name: str,
    min_length: int = 1,
) -> None:
    """Validate secret presence, non-placeholder content, and minimum length without echoing values."""
    if secret is None:
        raise ValueError(f"{field_name} is required when APP_ENV is '{env_name}'.")
    raw = secret.get_secret_value().strip()
    if not raw:
        raise ValueError(f"{field_name} must not be empty when APP_ENV is '{env_name}'.")
    if is_placeholder_secret(raw):
        raise ValueError(f"{field_name} must not use a placeholder value.")
    if min_length > 1 and len(raw) < min_length:
        raise ValueError(
            f"{field_name} must be at least {min_length} characters when APP_ENV is '{env_name}'."
        )


def _parse_string_list(value: object, *, field_name: str, strip_trailing_slash: bool = False) -> list[str]:
    """Parse either a JSON string list or comma-separated string into a clean list."""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            if not isinstance(parsed, list):
                raise ValueError(f"{field_name} JSON must be a list of strings.")
            items = [str(item).strip() for item in parsed if str(item).strip()]
        else:
            items = [item.strip() for item in stripped.split(",") if item.strip()]
    elif isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        raise ValueError(f"Invalid {field_name} format.")

    if strip_trailing_slash:
        return [item.rstrip("/") for item in items]
    return items


class Settings(BaseSettings):
    """Central application settings backed by environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        hide_input_in_errors=True,
    )

    # --- Application Settings ---
    APP_NAME: str = Field(default="NEXUS AI", description="Display name of the service.")
    APP_VERSION: str = Field(default="0.1.0", description="Semantic version of the API.")
    APP_ENV: Literal["development", "staging", "production", "test"] = Field(
        default="development",
        description="Runtime environment identifier.",
    )
    DEBUG: bool = Field(
        default=False,
        description="Enable debug mode (never enable in production).",
    )
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Root logging verbosity level.",
    )
    API_V1_PREFIX: str = Field(
        default="/api/v1",
        description="URL prefix for v1 API endpoints.",
    )
    BACKEND_CORS_ORIGINS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"],
        description="Allowed CORS origins for frontend clients.",
    )
    ALLOWED_HOSTS: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="Allowed HTTP Host headers (defaults to localhost/Docker internal hosts in dev/test; required without wildcards in staging/production).",
    )
    ENABLE_HSTS: bool = Field(
        default=False,
        description="Emit Strict-Transport-Security header when HTTPS is configured/terminated at the edge.",
    )
    HSTS_MAX_AGE_SECONDS: int = Field(
        default=31536000,
        ge=60,
        le=63072000,
        description="Max-Age in seconds for Strict-Transport-Security when ENABLE_HSTS is true.",
    )
    MAX_JSON_BODY_BYTES: int = Field(
        default=1_048_576,
        ge=1024,
        le=52_428_800,
        description="Maximum allowed request body size in bytes for non-multipart API requests.",
    )

    # --- Security & Authentication (populated via environment in Phase 3) ---
    JWT_SECRET_KEY: SecretStr | None = Field(
        default=None,
        description="Secret key for signing JWT access tokens.",
    )
    JWT_ALGORITHM: Literal["HS256", "HS384", "HS512"] = Field(default="HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=60, ge=1, le=10080)

    # --- PostgreSQL Database (Phase 3 / Phase 6) ---
    DATABASE_URL: SecretStr | None = Field(default=None)
    BI_READONLY_DATABASE_URL: SecretStr | None = Field(default=None)
    DB_POOL_SIZE: int = Field(default=5, ge=1, le=50)
    DB_MAX_OVERFLOW: int = Field(default=10, ge=0, le=100)
    BI_DB_POOL_SIZE: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Base SQLAlchemy pool size for dedicated BI read-only engine.",
    )
    BI_DB_MAX_OVERFLOW: int = Field(
        default=4,
        ge=0,
        le=50,
        description="Overflow connection cap for dedicated BI read-only engine.",
    )
    CHECKPOINT_DB_POOL_MIN_SIZE: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Minimum psycopg pool size for LangGraph PostgreSQL checkpointer.",
    )
    CHECKPOINT_DB_POOL_MAX_SIZE: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum psycopg pool size for LangGraph PostgreSQL checkpointer.",
    )
    DB_POOL_TIMEOUT_SECONDS: float = Field(
        default=15.0,
        ge=1.0,
        le=120.0,
        description="Maximum wait time in seconds when checking out a pooled DB connection.",
    )
    DB_POOL_RECYCLE_SECONDS: int = Field(
        default=1800,
        ge=60,
        le=86400,
        description="Recycle pooled PostgreSQL connections after this many seconds.",
    )
    READINESS_CHECK_TIMEOUT_SECONDS: float = Field(
        default=2.0,
        ge=0.5,
        le=15.0,
        description="Bounded timeout in seconds for /api/v1/ready dependency probes.",
    )
    DB_ECHO: bool = Field(default=False)

    # --- Google Gemini API (Phase 4 / Phase 7) ---
    GEMINI_API_KEY: SecretStr | None = Field(default=None)
    GEMINI_MODEL: str = Field(default="gemini-2.5-flash")
    GEMINI_EMBEDDING_MODEL: str = Field(default="models/gemini-embedding-001")
    GEMINI_TIMEOUT_SECONDS: float = Field(default=30.0, ge=1.0, le=300.0)
    GEMINI_TEMPERATURE: float = Field(default=0.3, ge=0.0, le=2.0)
    GEMINI_MAX_OUTPUT_TOKENS: int = Field(default=2048, ge=1, le=65536)
    GEMINI_SYSTEM_INSTRUCTION: str = Field(
        default=(
            "You are NEXUS AI, a concise, accurate enterprise business operations assistant. "
            "Never fabricate facts or metrics when context is missing."
        )
    )
    CHAT_CONTEXT_MAX_MESSAGES: int = Field(default=20, ge=2, le=100)
    CHAT_CONTEXT_MAX_CONVERSATIONS: int = Field(default=1000, ge=10, le=100000)
    CHAT_CONTEXT_TTL_SECONDS: int = Field(default=3600, ge=60, le=86400)

    # --- RAG & ChromaDB Settings (Phase 7) ---
    CHROMA_PERSIST_DIRECTORY: str = Field(default="./data/chroma")
    CHROMA_COLLECTION_NAME: str = Field(default="nexus_knowledge_base")
    UPLOAD_DIR: str = Field(default="./data/uploads")
    MAX_UPLOAD_SIZE_MB: int = Field(default=20, ge=1, le=200)
    RAG_CHUNK_SIZE: int = Field(default=1000, ge=100, le=8000)
    RAG_CHUNK_OVERLAP: int = Field(default=200, ge=0, le=2000)
    RAG_MAX_PDF_PAGES: int = Field(default=100, ge=1, le=1000)
    RAG_MAX_EXTRACTED_CHARS: int = Field(default=500_000, ge=1000, le=5_000_000)
    RAG_DEFAULT_TOP_K: int = Field(default=5, ge=1, le=20)
    RAG_MAX_TOP_K: int = Field(default=15, ge=1, le=50)
    RAG_DEFAULT_MIN_SCORE: float | None = Field(default=0.25, ge=0.0, le=1.0)

    # --- Agent & Tool Safety Safeguards (Phase 5/6/9) ---
    AGENT_MAX_ITERATIONS: int = Field(default=10, ge=1, le=50)
    SQL_QUERY_ROW_LIMIT: int = Field(default=100, ge=1, le=1000)
    SQL_QUERY_TIMEOUT_SECONDS: int = Field(default=10, ge=1, le=60)
    APPROVAL_EXPIRY_MINUTES: int = Field(default=60, ge=1, le=10080)
    CONVERSATION_MESSAGE_PAGE_LIMIT: int = Field(default=50, ge=1, le=200)
    CONVERSATION_SUMMARY_AFTER_MESSAGES: int = Field(default=20, ge=6, le=200)
    LONG_TERM_MEMORY_MAX_ITEMS: int = Field(default=50, ge=1, le=500)
    LONG_TERM_MEMORY_RETRIEVAL_LIMIT: int = Field(default=5, ge=1, le=20)
    DEMO_APPROVAL_TOOL_ENABLED: bool = Field(
        default=False,
        description="Opt-in flag registering the harmless simulated HITL approval demo tool.",
    )
    BI_ALLOWED_TABLES: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["customers", "products", "orders", "order_items"],
        description="Explicit allowlist of business tables/views exposed to BI analytics tools.",
    )
    BI_ALLOWED_SCHEMAS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["public"],
        description="Explicit allowlist of database schemas exposed to BI analytics tools.",
    )

    # --- API Rate Limiting & Abuse Protection (H-1 Stage A) ---
    RATE_LIMIT_ENABLED: bool = Field(
        default=True,
        description="Enable API rate limiting and authentication brute-force protection.",
    )
    RATE_LIMIT_BACKEND: Literal["memory", "redis"] = Field(
        default="memory",
        description="Rate limiter storage backend ('memory' for single-worker dev/test, 'redis' for multi-worker/distributed deployments).",
    )
    RATE_LIMIT_REDIS_URL: SecretStr | None = Field(
        default=None,
        description="Redis connection URL using redis:// or rediss:// when RATE_LIMIT_BACKEND='redis'.",
    )
    RATE_LIMIT_REDIS_KEY_PREFIX: str = Field(
        default="nexus:rl",
        min_length=1,
        max_length=64,
        description="Namespace prefix applied to all Redis rate-limiter keys.",
    )
    RATE_LIMIT_REDIS_CONNECT_TIMEOUT_SECONDS: float = Field(
        default=2.0,
        gt=0.0,
        le=60.0,
        description="TCP/TLS connect timeout in seconds for Redis rate-limiter connections.",
    )
    RATE_LIMIT_REDIS_SOCKET_TIMEOUT_SECONDS: float = Field(
        default=2.0,
        gt=0.0,
        le=60.0,
        description="Socket read/write command timeout in seconds for Redis rate-limiter operations.",
    )
    RATE_LIMIT_REDIS_MAX_CONNECTIONS: int = Field(
        default=50,
        ge=1,
        le=10000,
        description="Maximum pooled async connections for the Redis rate-limiter client.",
    )
    RATE_LIMIT_FAIL_MODE: Literal["closed", "open"] = Field(
        default="closed",
        description="Behavior when the rate-limiter backend is unavailable ('closed' required in production/staging).",
    )
    UVICORN_WORKERS: int = Field(
        default=1,
        ge=1,
        le=256,
        description="Configured ASGI worker count; values > 1 require Redis rate limiting in production/staging.",
    )
    RATE_LIMIT_TRUSTED_PROXIES: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="Explicit allowlist of trusted reverse-proxy IPs or CIDRs for X-Forwarded-For parsing.",
    )
    RATE_LIMIT_AUTH_LOGIN_IP: int = Field(
        default=15,
        ge=1,
        le=10000,
        description="Maximum login requests per minute from a single client IP.",
    )
    RATE_LIMIT_AUTH_LOGIN_IP_WINDOW_SECONDS: int = Field(
        default=60,
        ge=1,
        le=86400,
        description="Sliding window duration in seconds for IP-based login rate limits.",
    )
    RATE_LIMIT_AUTH_LOGIN_ACCOUNT: int = Field(
        default=5,
        ge=1,
        le=1000,
        description="Maximum failed login attempts permitted per normalized account identifier within the window.",
    )
    RATE_LIMIT_AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS: int = Field(
        default=900,
        ge=1,
        le=86400,
        description="Sliding window duration in seconds for account-level failed login tracking (15 minutes).",
    )
    RATE_LIMIT_AUTH_REGISTER_IP: int = Field(
        default=5,
        ge=1,
        le=10000,
        description="Maximum registration attempts per hour from a single client IP.",
    )
    RATE_LIMIT_AUTH_REGISTER_IP_WINDOW_SECONDS: int = Field(
        default=3600,
        ge=1,
        le=86400,
        description="Sliding window duration in seconds for hourly IP registration limits.",
    )
    RATE_LIMIT_AUTH_REGISTER_IP_BURST: int = Field(
        default=3,
        ge=1,
        le=1000,
        description="Burst registration limit per client IP within the short burst window.",
    )
    RATE_LIMIT_AUTH_REGISTER_IP_BURST_WINDOW_SECONDS: int = Field(
        default=600,
        ge=1,
        le=86400,
        description="Burst sliding window duration in seconds for IP registration limits (10 minutes).",
    )
    RATE_LIMIT_MAX_KEYS: int = Field(
        default=10000,
        ge=10,
        le=1_000_000,
        description="Maximum active tracked buckets in the bounded in-memory rate limiter.",
    )
    RATE_LIMIT_MAX_LEASES: int = Field(
        default=10000,
        ge=10,
        le=1_000_000,
        description="Maximum active concurrency leases tracked in the in-memory limiter.",
    )
    RATE_LIMIT_LEASE_TTL_SECONDS: float = Field(
        default=300.0,
        ge=10.0,
        le=3600.0,
        description="Safety expiration TTL in seconds for orphaned concurrency leases.",
    )
    RATE_LIMIT_CHAT_USER_RPM: int = Field(
        default=20,
        ge=1,
        le=10000,
        description="Maximum chat requests per minute per authenticated user.",
    )
    RATE_LIMIT_CHAT_USER_DAILY: int = Field(
        default=300,
        ge=1,
        le=100000,
        description="Maximum chat requests per day (86400s) per authenticated user.",
    )
    RATE_LIMIT_CHAT_MAX_CONCURRENT_STREAMS: int = Field(
        default=3,
        ge=1,
        le=100,
        description="Maximum concurrent active SSE chat streams per authenticated user.",
    )
    RATE_LIMIT_AGENT_USER_RPM: int = Field(
        default=10,
        ge=1,
        le=10000,
        description="Maximum LangGraph agent runs per minute per authenticated user.",
    )
    RATE_LIMIT_AGENT_USER_DAILY: int = Field(
        default=100,
        ge=1,
        le=100000,
        description="Maximum LangGraph agent runs per day per authenticated user.",
    )
    RATE_LIMIT_AGENT_MAX_CONCURRENT_RUNS: int = Field(
        default=2,
        ge=1,
        le=100,
        description="Maximum simultaneous in-flight LangGraph agent executions per user.",
    )
    RATE_LIMIT_UPLOAD_USER_RPM: int = Field(
        default=6,
        ge=1,
        le=1000,
        description="Maximum document upload requests per minute per authenticated user.",
    )
    RATE_LIMIT_UPLOAD_USER_HOURLY: int = Field(
        default=30,
        ge=1,
        le=10000,
        description="Maximum document upload requests per hour per authenticated user.",
    )
    RATE_LIMIT_UPLOAD_MAX_CONCURRENT_USER: int = Field(
        default=1,
        ge=1,
        le=50,
        description="Maximum concurrent document ingestions per authenticated user.",
    )
    RATE_LIMIT_UPLOAD_MAX_CONCURRENT_GLOBAL: int = Field(
        default=4,
        ge=1,
        le=100,
        description="Maximum concurrent document ingestions across the backend instance.",
    )
    RATE_LIMIT_RAG_SEARCH_USER_RPM: int = Field(
        default=30,
        ge=1,
        le=10000,
        description="Maximum RAG document search requests per minute per user.",
    )
    RATE_LIMIT_MCP_USER_RPM: int = Field(
        default=10,
        ge=1,
        le=10000,
        description="Maximum MCP discovery and live health check requests per minute per user.",
    )
    RATE_LIMIT_CRUD_USER_RPM: int = Field(
        default=60,
        ge=1,
        le=10000,
        description="Maximum standard authenticated CRUD requests per minute per user.",
    )
    RATE_LIMIT_GLOBAL_GEMINI_RPM: int = Field(
        default=120,
        ge=1,
        le=100000,
        description="Global Gemini API operation ceiling per minute across all users.",
    )

    # --- MCP Integrations (Phase 8) ---
    MCP_ENABLED: bool = Field(default=True)
    MCP_SERVER_NAME: str = Field(default="nexus-business-mcp")
    MCP_INTERNAL_SERVER_ENABLED: bool = Field(default=True)
    MCP_TOOL_TIMEOUT_SECONDS: float = Field(default=15.0, ge=1.0, le=120.0)
    MCP_CONNECT_TIMEOUT_SECONDS: float = Field(default=10.0, ge=1.0, le=60.0)
    MCP_MAX_RESULT_CHARS: int = Field(default=16000, ge=500, le=100000)
    MCP_ALLOWED_SERVERS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["nexus-business-mcp"],
        description="Explicit allowlist of permitted MCP server identifiers.",
    )
    MCP_APPROVED_EXTERNAL_SERVERS: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="Explicitly approved external MCP server IDs (disabled unless listed here).",
    )
    MCP_ALLOWED_HTTP_DOMAINS: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="Explicit allowlist of permitted remote MCP HTTP hostnames or '*.domain.tld' wildcards.",
    )
    MCP_ALLOWED_HTTP_PORTS: Annotated[list[int], NoDecode] = Field(
        default_factory=lambda: [443],
        description="Explicit allowlist of permitted TCP ports for MCP Streamable HTTP endpoints.",
    )
    MCP_ALLOW_LOCALHOST_HTTP_IN_DEV: bool = Field(
        default=False,
        description="Permit plaintext HTTP localhost MCP endpoints in development/test only.",
    )
    MCP_EXTERNAL_SERVERS_JSON: str = Field(
        default="[]",
        description="JSON list of external MCP server descriptors.",
    )
    GITHUB_MCP_ENABLED: bool = Field(default=False)
    GITHUB_PERSONAL_ACCESS_TOKEN: SecretStr | None = Field(default=None)

    @field_validator("API_V1_PREFIX")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        """Ensure API prefix always starts with a leading slash and has no trailing slash."""
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            cleaned = f"/{cleaned}"
        return cleaned.rstrip("/") or "/api/v1"

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> list[str]:
        """Support both JSON-encoded lists and comma-separated origin strings."""
        return _parse_string_list(
            value,
            field_name="BACKEND_CORS_ORIGINS",
            strip_trailing_slash=True,
        )

    @field_validator("ALLOWED_HOSTS", mode="before")
    @classmethod
    def parse_allowed_hosts(cls, value: object) -> list[str]:
        """Normalize and validate TrustedHostMiddleware host patterns safely."""
        if isinstance(value, list) and any(not str(item).strip() for item in value):
            raise ValueError("ALLOWED_HOSTS entries must not be empty.")
        if isinstance(value, str) and value.strip().startswith("["):
            parsed_raw = json.loads(value.strip())
            if isinstance(parsed_raw, list) and any(not str(item).strip() for item in parsed_raw):
                raise ValueError("ALLOWED_HOSTS entries must not be empty.")

        items = _parse_string_list(value, field_name="ALLOWED_HOSTS")
        normalized: list[str] = []
        seen: set[str] = set()
        for raw_item in items:
            cleaned = raw_item.strip().lower()
            if cleaned != "*":
                cleaned = cleaned.rstrip(".")
            if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
                raise ValueError("ALLOWED_HOSTS entries must not be empty or contain whitespace.")
            if any(sep in cleaned for sep in ("://", "/", "?", "#", "@", ":")):
                raise ValueError(
                    "ALLOWED_HOSTS entries must contain hostnames only (no scheme, port, or path)."
                )
            if "*" in cleaned:
                if "*" in cleaned[1:] or (cleaned != "*" and not cleaned.startswith("*.")):
                    raise ValueError(
                        "ALLOWED_HOSTS wildcard entries must be '*' or '*.example.com'."
                    )
                if cleaned.startswith("*.") and len(cleaned) <= 2:
                    raise ValueError("ALLOWED_HOSTS wildcard domain must not be empty.")
            if cleaned not in seen:
                seen.add(cleaned)
                normalized.append(cleaned)
        return normalized

    @property
    def effective_allowed_hosts(self) -> list[str]:
        """Return configured hosts, falling back to local dev/Docker hosts only outside prod/staging."""
        if self.ALLOWED_HOSTS:
            return list(self.ALLOWED_HOSTS)
        if self.APP_ENV in _PRODUCTION_ENVS:
            return []
        return ["localhost", "127.0.0.1", "backend", "testserver"]

    @property
    def max_pg_connections_per_worker(self) -> int:
        """Maximum theoretical PostgreSQL connections opened by one worker across all pools."""
        primary = self.DB_POOL_SIZE + self.DB_MAX_OVERFLOW
        bi = self.BI_DB_POOL_SIZE + self.BI_DB_MAX_OVERFLOW
        checkpoint = self.CHECKPOINT_DB_POOL_MAX_SIZE
        return primary + bi + checkpoint

    @property
    def estimated_max_pg_connections(self) -> int:
        """Worst-case PostgreSQL connection count across all configured ASGI workers."""
        return self.UVICORN_WORKERS * self.max_pg_connections_per_worker

    @field_validator("BI_ALLOWED_TABLES", mode="before")
    @classmethod
    def parse_bi_allowed_tables(cls, value: object) -> list[str]:
        """Normalize allowlisted analytics table names."""
        items = _parse_string_list(value, field_name="BI_ALLOWED_TABLES")
        return [item.lower() for item in items]

    @field_validator("BI_ALLOWED_SCHEMAS", mode="before")
    @classmethod
    def parse_bi_allowed_schemas(cls, value: object) -> list[str]:
        """Normalize allowlisted analytics schema names."""
        items = _parse_string_list(value, field_name="BI_ALLOWED_SCHEMAS")
        return [item.lower() for item in items]

    @field_validator("JWT_ALGORITHM", mode="before")
    @classmethod
    def validate_jwt_algorithm(cls, value: object) -> str:
        """Restrict JWT signing algorithm to explicit HMAC SHA-2 variants."""
        if not isinstance(value, str):
            raise ValueError("JWT_ALGORITHM must be one of: HS256, HS384, HS512.")
        cleaned = value.strip()
        if cleaned not in ALLOWED_JWT_ALGORITHMS:
            raise ValueError("JWT_ALGORITHM must be one of: HS256, HS384, HS512.")
        return cleaned

    @field_validator("BI_READONLY_DATABASE_URL", mode="after")
    @classmethod
    def validate_bi_readonly_database_url(cls, value: SecretStr | None) -> SecretStr | None:
        """Validate BI read-only database URL syntax safely without leaking credentials."""
        if value is None:
            return None
        raw = value.get_secret_value().strip()
        if not raw:
            return None
        if any(ch.isspace() or ord(ch) < 32 for ch in raw):
            raise ValueError(
                "BI_READONLY_DATABASE_URL must not contain whitespace or control characters."
            )
        parsed = urlsplit(raw)
        scheme = _normalize_pg_or_sqlite_scheme(parsed.scheme)
        if not (scheme.startswith("postgresql") or scheme == "sqlite"):
            raise ValueError(
                "BI_READONLY_DATABASE_URL must use a PostgreSQL (or SQLite in test/dev) scheme."
            )
        if scheme.startswith("postgresql"):
            if not parsed.hostname:
                raise ValueError("BI_READONLY_DATABASE_URL must include a valid host.")
            if not parsed.path or not parsed.path.lstrip("/"):
                raise ValueError("BI_READONLY_DATABASE_URL must include a target database name.")
        return SecretStr(raw)

    @field_validator("RATE_LIMIT_BACKEND", mode="before")
    @classmethod
    def validate_rate_limit_backend(cls, value: object) -> str:
        """Normalize rate-limit backend selection cleanly."""
        if not isinstance(value, str):
            raise ValueError("RATE_LIMIT_BACKEND must be 'memory' or 'redis'.")
        cleaned = value.strip().lower()
        if cleaned not in {"memory", "redis"}:
            raise ValueError("RATE_LIMIT_BACKEND must be 'memory' or 'redis'.")
        return cleaned

    @field_validator("RATE_LIMIT_FAIL_MODE", mode="before")
    @classmethod
    def validate_rate_limit_fail_mode(cls, value: object) -> str:
        """Normalize rate-limit fail mode selection cleanly."""
        if not isinstance(value, str):
            raise ValueError("RATE_LIMIT_FAIL_MODE must be 'closed' or 'open'.")
        cleaned = value.strip().lower()
        if cleaned not in {"closed", "open"}:
            raise ValueError("RATE_LIMIT_FAIL_MODE must be 'closed' or 'open'.")
        return cleaned

    @field_validator("RATE_LIMIT_REDIS_KEY_PREFIX", mode="before")
    @classmethod
    def validate_redis_key_prefix(cls, value: object) -> str:
        """Restrict Redis key prefix to safe ASCII namespace characters without wildcards."""
        if not isinstance(value, str):
            raise ValueError("RATE_LIMIT_REDIS_KEY_PREFIX must be a non-empty string.")
        cleaned = value.strip()
        if not _REDIS_PREFIX_RE.match(cleaned):
            raise ValueError(
                "RATE_LIMIT_REDIS_KEY_PREFIX must match [A-Za-z0-9][A-Za-z0-9:._-]{0,63}."
            )
        return cleaned

    @field_validator("RATE_LIMIT_REDIS_URL", mode="after")
    @classmethod
    def validate_redis_url(cls, value: SecretStr | None) -> SecretStr | None:
        """Validate Redis URL scheme and structure without ever echoing secrets in error messages."""
        if value is None:
            return None
        raw = value.get_secret_value().strip()
        if not raw:
            return None
        if any(ch.isspace() or ord(ch) < 32 for ch in raw):
            raise ValueError("RATE_LIMIT_REDIS_URL must not contain whitespace or control characters.")

        parsed = urlsplit(raw)
        scheme = parsed.scheme.lower()
        if scheme not in ALLOWED_REDIS_SCHEMES:
            raise ValueError("RATE_LIMIT_REDIS_URL must use the 'redis://' or 'rediss://' scheme.")
        if not parsed.hostname:
            raise ValueError("RATE_LIMIT_REDIS_URL must include a valid host.")
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError("RATE_LIMIT_REDIS_URL contains an invalid port.") from exc
        if port is not None and (port < 1 or port > 65535):
            raise ValueError("RATE_LIMIT_REDIS_URL port must be between 1 and 65535.")

        db_segment = parsed.path.lstrip("/")
        if db_segment and (not db_segment.isdigit() or "/" in db_segment):
            raise ValueError("RATE_LIMIT_REDIS_URL database index path must be a non-negative integer.")
        if parsed.fragment:
            raise ValueError("RATE_LIMIT_REDIS_URL must not contain URL fragments.")
        return SecretStr(raw)

    @field_validator("RATE_LIMIT_TRUSTED_PROXIES", mode="before")
    @classmethod
    def parse_trusted_proxies(cls, value: object) -> list[str]:
        """Validate and canonicalize trusted reverse-proxy IPs/CIDRs; reject wildcards."""
        items = _parse_string_list(value, field_name="RATE_LIMIT_TRUSTED_PROXIES")
        normalized: list[str] = []
        seen: set[str] = set()
        for item in items:
            if "%" in item:
                raise ValueError("RATE_LIMIT_TRUSTED_PROXIES must not include IPv6 zone IDs.")
            try:
                net = ipaddress.ip_network(item, strict=False)
            except ValueError as exc:
                raise ValueError(
                    f"RATE_LIMIT_TRUSTED_PROXIES contains invalid IP/CIDR entry '{item}'."
                ) from exc
            if net.prefixlen == 0:
                raise ValueError(
                    "RATE_LIMIT_TRUSTED_PROXIES must not include catch-all /0 networks."
                )
            cidr = str(net)
            if cidr not in seen:
                seen.add(cidr)
                normalized.append(cidr)
        return normalized

    @field_validator("MCP_ALLOWED_SERVERS", "MCP_APPROVED_EXTERNAL_SERVERS", mode="before")
    @classmethod
    def parse_mcp_server_lists(cls, value: object) -> list[str]:
        """Normalize allowlisted and approved MCP server IDs."""
        items = _parse_string_list(value, field_name="MCP_SERVER_LIST")
        return [item.lower() for item in items]

    @field_validator("MCP_ALLOWED_HTTP_DOMAINS", mode="before")
    @classmethod
    def parse_mcp_http_domains(cls, value: object) -> list[str]:
        """Normalize and strictly validate remote MCP HTTP domain allowlist entries."""
        if isinstance(value, list) and any(not str(item).strip() for item in value):
            raise ValueError("MCP_ALLOWED_HTTP_DOMAINS entries must not be empty.")
        if isinstance(value, str) and value.strip().startswith("["):
            parsed_raw = json.loads(value.strip())
            if isinstance(parsed_raw, list) and any(not str(item).strip() for item in parsed_raw):
                raise ValueError("MCP_ALLOWED_HTTP_DOMAINS entries must not be empty.")

        items = _parse_string_list(value, field_name="MCP_ALLOWED_HTTP_DOMAINS")
        normalized: list[str] = []
        seen: set[str] = set()
        for item in items:
            entry = normalize_http_domain_pattern(item)
            if entry not in seen:
                seen.add(entry)
                normalized.append(entry)
        return normalized

    @field_validator("MCP_ALLOWED_HTTP_PORTS", mode="before")
    @classmethod
    def parse_mcp_http_ports(cls, value: object) -> list[int]:
        """Validate allowed TCP ports (1-65535) for MCP Streamable HTTP connections."""
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("MCP_ALLOWED_HTTP_PORTS must not be empty.")
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if not isinstance(parsed, list):
                    raise ValueError("MCP_ALLOWED_HTTP_PORTS JSON must be a list of integers.")
                raw_items = parsed
            else:
                raw_items = [item.strip() for item in stripped.split(",") if item.strip()]
        elif isinstance(value, list):
            raw_items = value
        else:
            raise ValueError("Invalid MCP_ALLOWED_HTTP_PORTS format.")

        if not raw_items:
            raise ValueError("MCP_ALLOWED_HTTP_PORTS must contain at least one valid port.")

        ports: list[int] = []
        seen: set[int] = set()
        for item in raw_items:
            if isinstance(item, bool):
                raise ValueError("MCP_ALLOWED_HTTP_PORTS entries must be integers.")
            try:
                port = int(item)
            except (TypeError, ValueError) as exc:
                raise ValueError("MCP_ALLOWED_HTTP_PORTS entries must be integers.") from exc
            if port < 1 or port > 65535:
                raise ValueError("MCP_ALLOWED_HTTP_PORTS ports must be between 1 and 65535.")
            if port not in seen:
                seen.add(port)
                ports.append(port)
        return ports

    @model_validator(mode="after")
    def validate_production_settings(self) -> "Settings":
        """Enforce pool invariants, rate-limiter backend invariants, and strict prod/staging invariants."""
        if self.CHECKPOINT_DB_POOL_MAX_SIZE < self.CHECKPOINT_DB_POOL_MIN_SIZE:
            raise ValueError(
                "CHECKPOINT_DB_POOL_MAX_SIZE must be greater than or equal to CHECKPOINT_DB_POOL_MIN_SIZE."
            )

        if self.RATE_LIMIT_BACKEND == "redis":
            if self.RATE_LIMIT_REDIS_URL is None:
                raise ValueError(
                    "RATE_LIMIT_REDIS_URL is required when RATE_LIMIT_BACKEND is 'redis'."
                )
            raw_redis = self.RATE_LIMIT_REDIS_URL.get_secret_value().strip()
            parsed_redis = urlsplit(raw_redis)
            if is_placeholder_secret(raw_redis) or (
                parsed_redis.password is not None and is_placeholder_secret(parsed_redis.password)
            ):
                raise ValueError("RATE_LIMIT_REDIS_URL must not use a placeholder value.")

        if self.APP_ENV not in _PRODUCTION_ENVS:
            return self

        if self.DEBUG:
            raise ValueError(
                f"DEBUG must be false when APP_ENV is '{self.APP_ENV}'."
            )

        if not self.RATE_LIMIT_ENABLED:
            raise ValueError(
                f"RATE_LIMIT_ENABLED must be true when APP_ENV is '{self.APP_ENV}'."
            )

        if self.RATE_LIMIT_FAIL_MODE != "closed":
            raise ValueError(
                f"RATE_LIMIT_FAIL_MODE must be 'closed' when APP_ENV is '{self.APP_ENV}'."
            )

        if self.UVICORN_WORKERS > 1 and self.RATE_LIMIT_BACKEND != "redis":
            raise ValueError(
                f"Multi-worker deployment (UVICORN_WORKERS={self.UVICORN_WORKERS}) requires RATE_LIMIT_BACKEND='redis' when APP_ENV is '{self.APP_ENV}'."
            )

        if any("*" in origin for origin in self.BACKEND_CORS_ORIGINS):
            raise ValueError(
                f"Wildcard CORS origins are not permitted when APP_ENV is '{self.APP_ENV}'."
            )

        if not self.ALLOWED_HOSTS:
            raise ValueError(
                f"ALLOWED_HOSTS must be explicitly configured when APP_ENV is '{self.APP_ENV}'."
            )
        if any("*" in host for host in self.ALLOWED_HOSTS):
            raise ValueError(
                f"Wildcard ALLOWED_HOSTS entries are not permitted when APP_ENV is '{self.APP_ENV}'."
            )

        _validate_required_secret(
            self.JWT_SECRET_KEY,
            field_name="JWT_SECRET_KEY",
            env_name=self.APP_ENV,
            min_length=32,
        )
        _validate_required_secret(
            self.DATABASE_URL,
            field_name="DATABASE_URL",
            env_name=self.APP_ENV,
        )
        _validate_required_secret(
            self.BI_READONLY_DATABASE_URL,
            field_name="BI_READONLY_DATABASE_URL",
            env_name=self.APP_ENV,
        )
        assert self.BI_READONLY_DATABASE_URL is not None and self.DATABASE_URL is not None
        _validate_bi_readonly_distinct(
            ro_secret=self.BI_READONLY_DATABASE_URL,
            db_secret=self.DATABASE_URL,
            env_name=self.APP_ENV,
        )
        _validate_required_secret(
            self.GEMINI_API_KEY,
            field_name="GEMINI_API_KEY",
            env_name=self.APP_ENV,
        )

        if self.MCP_ALLOW_LOCALHOST_HTTP_IN_DEV:
            raise ValueError(
                f"MCP_ALLOW_LOCALHOST_HTTP_IN_DEV must be false when APP_ENV is '{self.APP_ENV}'."
            )

        for domain in self.MCP_ALLOWED_HTTP_DOMAINS:
            bare = domain[2:] if domain.startswith("*.") else domain
            if bare in _LOCALHOST_NAMES or bare.endswith(".localhost"):
                raise ValueError(
                    f"Localhost domains are not permitted in MCP_ALLOWED_HTTP_DOMAINS when APP_ENV is '{self.APP_ENV}'."
                )

        if self.MCP_ENABLED and self.MCP_EXTERNAL_SERVERS_JSON.strip() not in {"", "[]"}:
            try:
                parsed_mcp = json.loads(self.MCP_EXTERNAL_SERVERS_JSON)
            except json.JSONDecodeError as exc:
                raise ValueError("MCP_EXTERNAL_SERVERS_JSON contains invalid JSON.") from exc
            if not isinstance(parsed_mcp, list):
                raise ValueError("MCP_EXTERNAL_SERVERS_JSON must be a JSON array.")
            has_enabled_http = any(
                isinstance(item, dict)
                and bool(item.get("enabled", True))
                and str(item.get("transport", "")).strip().lower() == "streamable_http"
                for item in parsed_mcp
            )
            if has_enabled_http and not self.MCP_ALLOWED_HTTP_DOMAINS:
                raise ValueError(
                    f"MCP_ALLOWED_HTTP_DOMAINS is required when external Streamable HTTP MCP servers are enabled in '{self.APP_ENV}'."
                )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from environment variables."""
    return Settings()

