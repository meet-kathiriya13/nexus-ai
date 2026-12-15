"""Unit tests for H-5 production and staging Settings security validation."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.core.security import create_access_token
from app.main import create_app


def _valid_prod_kwargs(**overrides: object) -> dict[str, object]:
    """Build synthetic non-secret production-like Settings kwargs for unit tests."""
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


@pytest.mark.parametrize("env_name", ["production", "staging"])
@pytest.mark.parametrize("algorithm", ["HS256", "HS384", "HS512"])
def test_valid_production_and_staging_configuration(env_name: str, algorithm: str) -> None:
    """Valid production and staging settings with strong secrets and explicit CORS should load cleanly."""
    cfg = Settings(**_valid_prod_kwargs(APP_ENV=env_name, JWT_ALGORITHM=algorithm))  # type: ignore[arg-type]
    assert cfg.APP_ENV == env_name
    assert cfg.DEBUG is False
    assert cfg.JWT_ALGORITHM == algorithm

    app = create_app(settings_override=cfg)
    assert app.docs_url is None
    assert app.redoc_url is None


@pytest.mark.parametrize("env_name", ["production", "staging"])
@pytest.mark.parametrize("bad_secret", [None, "", "   "])
def test_missing_or_blank_jwt_secret_rejected(env_name: str, bad_secret: str | None) -> None:
    """Missing or whitespace-only JWT_SECRET_KEY must fail fast in production and staging."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(**_valid_prod_kwargs(APP_ENV=env_name, JWT_SECRET_KEY=bad_secret))  # type: ignore[arg-type]
    assert "JWT_SECRET_KEY" in str(exc_info.value)


@pytest.mark.parametrize("env_name", ["production", "staging"])
def test_weak_jwt_secret_rejected_without_leaking_value(env_name: str) -> None:
    """JWT secrets shorter than 32 characters must fail without echoing the secret in errors."""
    weak_value = "short-weak-key-123"
    with pytest.raises(ValidationError) as exc_info:
        Settings(**_valid_prod_kwargs(APP_ENV=env_name, JWT_SECRET_KEY=weak_value))  # type: ignore[arg-type]
    msg = str(exc_info.value)
    assert "at least 32 characters" in msg
    assert weak_value not in msg


@pytest.mark.parametrize("env_name", ["production", "staging"])
@pytest.mark.parametrize(
    "field_name,placeholder_val",
    [
        ("JWT_SECRET_KEY", "CHANGE_ME_TO_A_LONG_RANDOM_SECRET_VALUE_HERE"),
        ("JWT_SECRET_KEY", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        ("DATABASE_URL", "postgresql+psycopg://nexus:CHANGE_ME_URL_ENCODED@localhost:5432/nexus"),
        ("GEMINI_API_KEY", "CHANGE_ME_YOUR_GEMINI_API_KEY"),
    ],
)
def test_placeholder_secrets_rejected(
    env_name: str,
    field_name: str,
    placeholder_val: str,
) -> None:
    """Template placeholder or zero-entropy secrets must be rejected in production and staging."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(**_valid_prod_kwargs(APP_ENV=env_name, **{field_name: placeholder_val}))  # type: ignore[arg-type]
    msg = str(exc_info.value)
    assert field_name in msg
    assert placeholder_val not in msg


@pytest.mark.parametrize("bad_alg", ["none", "None", "RS256", "HS1", ""])
def test_invalid_jwt_algorithm_rejected(bad_alg: str) -> None:
    """Unsupported or insecure JWT algorithms must be rejected in all environments."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(APP_ENV="development", JWT_ALGORITHM=bad_alg, _env_file=None)  # type: ignore[arg-type]
    assert "JWT_ALGORITHM" in str(exc_info.value)


@pytest.mark.parametrize("env_name", ["production", "staging"])
def test_debug_enabled_in_production_and_staging_rejected(env_name: str) -> None:
    """DEBUG=true must be rejected when APP_ENV is production or staging."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(**_valid_prod_kwargs(APP_ENV=env_name, DEBUG=True))  # type: ignore[arg-type]
    assert "DEBUG must be false" in str(exc_info.value)


@pytest.mark.parametrize("env_name", ["production", "staging"])
@pytest.mark.parametrize(
    "cors_origins",
    [["*"], "*", ["https://app.example.com", "https://*.example.com"]],
)
def test_wildcard_cors_in_production_and_staging_rejected(
    env_name: str,
    cors_origins: object,
) -> None:
    """Wildcard CORS origins must be rejected when APP_ENV is production or staging."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(**_valid_prod_kwargs(APP_ENV=env_name, BACKEND_CORS_ORIGINS=cors_origins))  # type: ignore[arg-type]
    assert "Wildcard CORS origins" in str(exc_info.value)


@pytest.mark.parametrize("env_name", ["production", "staging"])
@pytest.mark.parametrize("bad_db_url", [None, "", "   "])
def test_missing_database_url_in_production_rejected(
    env_name: str,
    bad_db_url: str | None,
) -> None:
    """Missing or blank DATABASE_URL must fail fast in production and staging."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(**_valid_prod_kwargs(APP_ENV=env_name, DATABASE_URL=bad_db_url))  # type: ignore[arg-type]
    assert "DATABASE_URL" in str(exc_info.value)


@pytest.mark.parametrize("env_name", ["production", "staging"])
@pytest.mark.parametrize("bad_gemini_key", [None, "", "   "])
def test_missing_gemini_api_key_in_production_rejected(
    env_name: str,
    bad_gemini_key: str | None,
) -> None:
    """Missing or blank GEMINI_API_KEY must fail fast in production and staging."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(**_valid_prod_kwargs(APP_ENV=env_name, GEMINI_API_KEY=bad_gemini_key))  # type: ignore[arg-type]
    assert "GEMINI_API_KEY" in str(exc_info.value)


def test_valid_development_configuration_preserved() -> None:
    """Local development defaults remain usable without requiring production secrets."""
    dev_defaults = Settings(APP_ENV="development", _env_file=None)
    assert dev_defaults.APP_ENV == "development"
    assert dev_defaults.JWT_ALGORITHM == "HS256"
    assert dev_defaults.JWT_SECRET_KEY is None
    assert dev_defaults.DATABASE_URL is None
    assert dev_defaults.GEMINI_API_KEY is None

    dev_debug = Settings(
        APP_ENV="development",
        DEBUG=True,
        BACKEND_CORS_ORIGINS=["*"],
        JWT_SECRET_KEY="short-dev-only-key",
        _env_file=None,
    )
    assert dev_debug.DEBUG is True
    assert dev_debug.BACKEND_CORS_ORIGINS == ["*"]


def test_runtime_jwt_secret_guard_blocks_bypassed_settings() -> None:
    """Defense-in-depth runtime helper rejects placeholder or weak secrets in production."""
    bypassed = Settings.model_construct(
        APP_ENV="production",
        JWT_ALGORITHM="HS256",
        JWT_SECRET_KEY=Settings(**_valid_prod_kwargs(JWT_SECRET_KEY="short-key", APP_ENV="development")).JWT_SECRET_KEY,
    )
    with pytest.raises(ConfigurationError):
        create_access_token(subject="user-1", settings=bypassed)


def test_redis_dependency_pinned_and_supports_redis_asyncio() -> None:
    """Phase C.2.1: pinned redis dependency supports redis.asyncio cleanly without connecting."""
    from pathlib import Path
    import importlib
    import redis

    requirements_path = Path(__file__).resolve().parents[1] / "requirements.txt"
    req_lines = [
        line.strip()
        for line in requirements_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert f"redis=={redis.__version__}" in req_lines

    aioredis = importlib.import_module("redis.asyncio")
    assert hasattr(aioredis, "Redis")
    assert hasattr(aioredis, "ConnectionPool")


def test_redis_rate_limit_configuration_defaults_and_valid_urls() -> None:
    """Validate defaults plus accepted redis:// and rediss:// schemes."""
    defaults = Settings(APP_ENV="development", _env_file=None)
    assert defaults.RATE_LIMIT_BACKEND == "memory"
    assert defaults.RATE_LIMIT_REDIS_URL is None
    assert defaults.RATE_LIMIT_REDIS_KEY_PREFIX == "nexus:rl"
    assert defaults.RATE_LIMIT_REDIS_CONNECT_TIMEOUT_SECONDS == 2.0
    assert defaults.RATE_LIMIT_REDIS_SOCKET_TIMEOUT_SECONDS == 2.0
    assert defaults.RATE_LIMIT_REDIS_MAX_CONNECTIONS == 50
    assert defaults.RATE_LIMIT_FAIL_MODE == "closed"
    assert defaults.UVICORN_WORKERS == 1

    for url in ("redis://localhost:6379/0", "rediss://:s3cr3t-pass@redis.example.com:6380/2"):
        cfg = Settings(
            **_valid_prod_kwargs(
                APP_ENV="production",
                RATE_LIMIT_BACKEND="redis",
                RATE_LIMIT_REDIS_URL=url,
                RATE_LIMIT_REDIS_KEY_PREFIX="nexus:prod_rl-1",
                UVICORN_WORKERS=4,
            )
        )
        assert cfg.RATE_LIMIT_BACKEND == "redis"
        assert cfg.UVICORN_WORKERS == 4
        assert cfg.RATE_LIMIT_REDIS_KEY_PREFIX == "nexus:prod_rl-1"


@pytest.mark.parametrize("bad_url", [None, "", "   "])
def test_redis_backend_requires_non_empty_redis_url(bad_url: str | None) -> None:
    """RATE_LIMIT_BACKEND='redis' must reject missing or blank RATE_LIMIT_REDIS_URL."""
    with pytest.raises(ValidationError, match="RATE_LIMIT_REDIS_URL"):
        Settings(
            APP_ENV="development",
            RATE_LIMIT_BACKEND="redis",
            RATE_LIMIT_REDIS_URL=bad_url,  # type: ignore[arg-type]
            _env_file=None,
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://user:supersecret-leak@redis.internal:6379/0",
        "https://user:supersecret-leak@redis.internal:6379/0",
        "postgresql://user:supersecret-leak@redis.internal:5432/db",
        "redis://user:supersecret-leak@/0",
        "redis://user:supersecret-leak@redis.internal:99999/0",
        "redis://user:supersecret-leak@redis.internal:6379/notanint",
        "redis://user:supersecret-leak@redis.internal:6379/0#frag",
        "redis://user:supersecret-leak@redis.internal:6379/0 bad",
        "redis://:CHANGE_ME_REDIS_PASSWORD@redis.internal:6379/0",
        "rediss://:aaaaaaaaaaaa@redis.internal:6379/0",
    ],
)
def test_invalid_or_placeholder_redis_urls_rejected_without_leaking_credentials(bad_url: str) -> None:
    """Invalid schemes, malformed Redis URLs, and placeholder secrets fail without echoing credentials."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(
            APP_ENV="development",
            RATE_LIMIT_BACKEND="redis",
            RATE_LIMIT_REDIS_URL=bad_url,
            _env_file=None,
        )
    err_text = str(exc_info.value)
    assert "supersecret" not in err_text
    assert "supersecret-leak" not in err_text
    assert "redis.internal" not in err_text
    assert "CHANGE_ME_REDIS_PASSWORD" not in err_text
    assert "aaaaaaaaaaaa" not in err_text


@pytest.mark.parametrize("env_name", ["production", "staging"])
def test_production_and_staging_enforce_redis_for_multiworker_and_fail_closed(env_name: str) -> None:
    """Production/staging must reject multi-worker memory backend and open fail mode."""
    with pytest.raises(ValidationError, match="UVICORN_WORKERS"):
        Settings(
            **_valid_prod_kwargs(
                APP_ENV=env_name,
                RATE_LIMIT_BACKEND="memory",
                UVICORN_WORKERS=2,
            )  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError, match="RATE_LIMIT_FAIL_MODE"):
        Settings(
            **_valid_prod_kwargs(
                APP_ENV=env_name,
                RATE_LIMIT_FAIL_MODE="open",
            )  # type: ignore[arg-type]
        )

    # Multi-worker staging/production with redis:// + fail-closed validates cleanly.
    multi = Settings(
        **_valid_prod_kwargs(
            APP_ENV=env_name,
            RATE_LIMIT_BACKEND="redis",
            RATE_LIMIT_REDIS_URL="redis://:unit-test-redis-token@redis:6379/0",
            RATE_LIMIT_FAIL_MODE="closed",
            UVICORN_WORKERS=4,
        )  # type: ignore[arg-type]
    )
    assert multi.RATE_LIMIT_BACKEND == "redis"
    assert multi.UVICORN_WORKERS == 4


def test_redis_bounds_key_prefix_and_dev_fail_open_allowed() -> None:
    """Validate prefix characters, numeric bounds, and development fail-open allowance."""
    dev_open = Settings(APP_ENV="development", RATE_LIMIT_FAIL_MODE="open", _env_file=None)
    assert dev_open.RATE_LIMIT_FAIL_MODE == "open"

    for bad_prefix in ("", "   ", "bad prefix", "nexus:*", "../bad"):
        with pytest.raises(ValidationError):
            Settings(RATE_LIMIT_REDIS_KEY_PREFIX=bad_prefix, _env_file=None)

    for bad_kwargs in (
        {"RATE_LIMIT_REDIS_CONNECT_TIMEOUT_SECONDS": 0},
        {"RATE_LIMIT_REDIS_SOCKET_TIMEOUT_SECONDS": -1},
        {"RATE_LIMIT_REDIS_MAX_CONNECTIONS": 0},
        {"UVICORN_WORKERS": 0},
        {"RATE_LIMIT_FAIL_MODE": "invalid"},
        {"RATE_LIMIT_BACKEND": "memcached"},
    ):
        with pytest.raises(ValidationError):
            Settings(APP_ENV="development", _env_file=None, **bad_kwargs)  # type: ignore[arg-type]
