"""Security tests for Phase 12.2 dedicated BI read-only role, config enforcement, and DB denial."""

import logging
from pathlib import Path
import sqlite3
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import DatabaseError, OperationalError

from app.core.config import Settings
from app.core.exceptions import BadRequestError, ConfigurationError, ServiceUnavailableError
from app.database.bi_role import (
    DEFAULT_BI_ANALYTICS_TABLES,
    provision_bi_readonly_role,
    validate_pg_identifier,
)
from app.database.session import init_bi_database
from app.main import create_app
from app.services.analytics_db_service import AnalyticsDBService


def _valid_prod_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "APP_ENV": "production",
        "DEBUG": False,
        "BACKEND_CORS_ORIGINS": ["https://app.example.com"],
        "ALLOWED_HOSTS": ["api.example.com"],
        "JWT_ALGORITHM": "HS256",
        "JWT_SECRET_KEY": "synthetic-unit-test-only-jwt-signing-secret-key",
        "DATABASE_URL": "postgresql+psycopg://nexus_admin:admin_synthetic_pw@db.example.com:5432/nexus_ai",
        "BI_READONLY_DATABASE_URL": "postgresql+psycopg://nexus_readonly:ro_synthetic_pw@db.example.com:5432/nexus_ai",
        "GEMINI_API_KEY": "synthetic-unit-test-gemini-credential",
        "_env_file": None,
    }
    base.update(overrides)
    return base


# --- 1. Production & Staging Configuration Enforcement ---


@pytest.mark.parametrize("env_name", ["production", "staging"])
@pytest.mark.parametrize(
    "bad_ro_url",
    [
        None,
        "",
        "   ",
        "postgresql+psycopg://nexus_readonly:CHANGE_ME_URL_ENCODED@db.example.com:5432/nexus_ai",
    ],
)
def test_missing_or_placeholder_bi_readonly_url_rejected_in_prod_staging(
    env_name: str,
    bad_ro_url: str | None,
) -> None:
    """Missing, blank, or placeholder BI_READONLY_DATABASE_URL must fail validation in staging/prod."""
    with pytest.raises(ValidationError, match="BI_READONLY_DATABASE_URL"):
        Settings(**_valid_prod_kwargs(APP_ENV=env_name, BI_READONLY_DATABASE_URL=bad_ro_url))  # type: ignore[arg-type]


@pytest.mark.parametrize("env_name", ["production", "staging"])
def test_primary_database_credentials_cannot_be_reused_for_bi_in_prod_staging(env_name: str) -> None:
    """BI_READONLY_DATABASE_URL must not reuse primary DATABASE_URL or its PostgreSQL role."""
    same_url = "postgresql+psycopg://nexus_admin:admin_synthetic_pw@db.example.com:5432/nexus_ai"
    with pytest.raises(ValidationError, match="BI_READONLY_DATABASE_URL") as exc1:
        Settings(**_valid_prod_kwargs(APP_ENV=env_name, BI_READONLY_DATABASE_URL=same_url))  # type: ignore[arg-type]
    assert "admin_synthetic_pw" not in str(exc1.value)

    same_role_diff_params = (
        "postgresql+psycopg://nexus_admin:other_pw@db.example.com:5432/nexus_ai?sslmode=require"
    )
    with pytest.raises(ValidationError, match="distinct") as exc2:
        Settings(
            **_valid_prod_kwargs(
                APP_ENV=env_name,
                BI_READONLY_DATABASE_URL=same_role_diff_params,
            )  # type: ignore[arg-type]
        )
    assert "other_pw" not in str(exc2.value)


def test_init_bi_database_never_falls_back_in_production_and_fails_startup() -> None:
    """Runtime init_bi_database and FastAPI startup must fail closed if BI_READONLY_DATABASE_URL is absent."""
    bypassed = Settings.model_construct(
        APP_ENV="production",
        DEBUG=False,
        RATE_LIMIT_ENABLED=False,
        BACKEND_CORS_ORIGINS=["https://app.example.com"],
        ALLOWED_HOSTS=["api.example.com"],
        JWT_ALGORITHM="HS256",
        JWT_SECRET_KEY=Settings(**_valid_prod_kwargs()).JWT_SECRET_KEY,
        DATABASE_URL=Settings(**_valid_prod_kwargs()).DATABASE_URL,
        BI_READONLY_DATABASE_URL=None,
        GEMINI_API_KEY=Settings(**_valid_prod_kwargs()).GEMINI_API_KEY,
    )
    primary = create_engine("sqlite:///:memory:")
    with pytest.raises(ConfigurationError, match="BI_READONLY_DATABASE_URL"):
        init_bi_database(bypassed, primary_engine=primary)

    # Also fail when reusing primary role via model_construct
    reused_role_bypass = Settings.model_construct(
        APP_ENV="production",
        DATABASE_URL=Settings(**_valid_prod_kwargs()).DATABASE_URL,
        BI_READONLY_DATABASE_URL=Settings(**_valid_prod_kwargs()).DATABASE_URL,
    )
    with pytest.raises(ConfigurationError, match="distinct"):
        init_bi_database(reused_role_bypass, primary_engine=primary)

    # Startup lifespan must fail immediately if BI_READONLY_DATABASE_URL is missing in production
    app = create_app(settings_override=bypassed)
    with pytest.raises(ConfigurationError, match="BI_READONLY_DATABASE_URL"):
        with TestClient(app):
            pass


def test_dev_fallback_preserves_functionality_with_warning_and_no_secret_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Development allows omitting BI_READONLY_DATABASE_URL with an explicit warning and no secret leaks."""
    dev_settings = Settings(
        APP_ENV="development",
        DATABASE_URL="postgresql+psycopg://dev_user:SuperSecretDevPW@localhost:5432/nexus_dev",
        BI_READONLY_DATABASE_URL=None,
        _env_file=None,
    )
    primary = create_engine("sqlite:///:memory:")
    with caplog.at_level(logging.WARNING):
        bi_engine, is_dedicated = init_bi_database(dev_settings, primary_engine=primary)

    assert is_dedicated is False
    assert bi_engine is primary
    assert "SuperSecretDevPW" not in caplog.text


# --- 2. Invalid Credentials Fail Safely Without Exposure ---


def test_invalid_credentials_fail_safely_without_leaking_dsn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid BI DB credentials fail cleanly with ServiceUnavailableError and zero credential leakage."""
    secret_pw = "UltraSecretReadOnlyPass99"
    bad_url = f"postgresql+psycopg://nexus_readonly:{secret_pw}@127.0.0.1:59999/nexus_ai"
    settings = Settings(**_valid_prod_kwargs(BI_READONLY_DATABASE_URL=bad_url))  # type: ignore[arg-type]

    # Point to an unreachable/bad-auth engine and force OperationalError from connect/inspect
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _reject_auth(*_args: Any, **_kwargs: Any) -> None:
        raise OperationalError(
            "SELECT 1",
            {},
            Exception(f"password authentication failed for user nexus_readonly ({secret_pw})"),
        )

    analytics = AnalyticsDBService(engine=engine, settings=settings)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(ServiceUnavailableError) as exc_list:
            analytics.list_permitted_tables()
        with pytest.raises(ServiceUnavailableError) as exc_inspect:
            analytics.inspect_table_schema("orders")
        with pytest.raises(ServiceUnavailableError) as exc_exec:
            analytics.execute_readonly_sql("SELECT COUNT(*) FROM orders")

    for err in (exc_list.value, exc_inspect.value, exc_exec.value):
        assert secret_pw not in err.message
        assert "59999" not in err.message
    assert secret_pw not in caplog.text


# --- 3. Database-Level Privilege Isolation Verification (Simulated Driver Authorizer) ---


def test_db_level_readonly_authorizer_allows_select_and_denies_writes_and_internal_tables(
    tmp_path: Path,
) -> None:
    """Verify DB engine itself permits BI SELECTs and denies INSERT/UPDATE/DELETE and internal table access."""
    db_file = tmp_path / "bi_priv_sim.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    allowed_bi_tables = set(DEFAULT_BI_ANALYTICS_TABLES)
    ro_engine = create_engine(db_url, connect_args={"check_same_thread": False})

    def _sqlite_ro_authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        _dbname: str | None,
        _source: str | None,
    ) -> int:
        if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE):
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            if arg1 and arg1.lower() not in allowed_bi_tables and not arg1.lower().startswith("sqlite_"):
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    @event.listens_for(ro_engine, "connect")
    def _install_authorizer(dbapi_conn: Any, _rec: Any) -> None:
        dbapi_conn.set_authorizer(_sqlite_ro_authorizer)

    settings = Settings(
        APP_ENV="test",
        DATABASE_URL=db_url,
        BI_READONLY_DATABASE_URL=db_url,
        SQL_QUERY_ROW_LIMIT=50,
        SQL_QUERY_TIMEOUT_SECONDS=5,
        _env_file=None,
    )
    analytics = AnalyticsDBService(engine=ro_engine, settings=settings)

    # 1. BI SELECT queries succeed
    res = analytics.execute_readonly_sql("SELECT COUNT(*) AS cnt FROM orders")
    assert res.row_count == 1
    assert res.rows[0]["cnt"] >= 12

    # 2–4. Direct INSERT / UPDATE / DELETE denied by DB engine even without SQLValidator
    with ro_engine.connect() as conn:
        for dml in (
            "INSERT INTO customers (company_name, segment, region, industry) VALUES ('X', 'SMB', 'US', 'Tech')",
            "UPDATE products SET unit_price = 1.00",
            "DELETE FROM order_items",
        ):
            with pytest.raises(DatabaseError):
                conn.execute(text(dml))

        # 5. Protected application tables denied at DB layer
        for internal_table in (
            "users",
            "alembic_version",
            "documents",
            "conversations",
            "approval_requests",
            "user_memories",
        ):
            with pytest.raises(DatabaseError):
                conn.execute(text(f"SELECT COUNT(*) FROM {internal_table}"))

    # App layer also continues rejecting writes & internal tables cleanly
    with pytest.raises(BadRequestError):
        analytics.execute_readonly_sql("DELETE FROM orders")
    with pytest.raises(BadRequestError):
        analytics.execute_readonly_sql("SELECT * FROM users")


# --- 4. PostgreSQL Role Provisioner Unit Tests ---


def test_provision_bi_readonly_role_generates_least_privilege_ddl_and_rejects_bad_inputs() -> None:
    """Verify provision_bi_readonly_role issues least-privilege DDL and rejects invalid identifiers/secrets."""
    with pytest.raises(ValueError, match="Invalid PostgreSQL role"):
        validate_pg_identifier("bad-role; DROP TABLE users", kind="role")

    executed_sql: list[str] = []

    class _FakeCursor:
        def __init__(self) -> None:
            self._last_mode = ""

        def __enter__(self) -> "_FakeCursor":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def execute(self, query: Any, params: Any = None) -> None:
            rendered = query.as_string(None) if hasattr(query, "as_string") else str(query)
            executed_sql.append(rendered)
            if "FROM pg_roles" in rendered:
                self._last_mode = "role_exists"
            elif "FROM information_schema.tables" in rendered:
                self._last_mode = "tables"
            else:
                self._last_mode = ""

        def fetchone(self) -> Any:
            if self._last_mode == "role_exists":
                return None
            return None

        def fetchall(self) -> list[tuple[str]]:
            if self._last_mode == "tables":
                return [("customers",), ("products",), ("orders",), ("order_items",), ("users",), ("approval_requests",)]
            return []

    class _FakeConn:
        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

    with pytest.raises(ValueError, match="placeholder"):
        provision_bi_readonly_role(
            _FakeConn(),  # type: ignore[arg-type]
            role_password="CHANGE_ME_PASSWORD",
            database_name="nexus_ai",
        )

    from app.database import bi_role as bi_role_module

    captured_records: list[logging.LogRecord] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_records.append(record)

    capture_handler = _CaptureHandler(level=logging.INFO)
    bi_logger = bi_role_module.logger
    previous_level = bi_logger.level
    previous_disabled = bi_logger.disabled
    bi_logger.addHandler(capture_handler)
    bi_logger.disabled = False
    if bi_logger.level == logging.NOTSET or bi_logger.level > logging.INFO:
        bi_logger.setLevel(logging.INFO)
    try:
        result = provision_bi_readonly_role(
            _FakeConn(),  # type: ignore[arg-type]
            role_name="nexus_readonly",
            role_password="StrongSyntheticRoPass!2026",
            database_name="nexus_ai",
            owner_role="nexus",
        )
    finally:
        bi_logger.removeHandler(capture_handler)
        bi_logger.setLevel(previous_level)
        bi_logger.disabled = previous_disabled

    assert any(
        getattr(rec, "role_created", None) is True
        and "Provisioned least-privilege BI read-only role" in rec.getMessage()
        for rec in captured_records
    )
    assert result.created is True
    assert result.granted_tables == ("customers", "products", "orders", "order_items")
    assert result.missing_tables == ()

    joined = "\n".join(executed_sql)
    assert "NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS" in joined
    assert "default_transaction_read_only = on" in joined
    assert 'ALTER DEFAULT PRIVILEGES FOR ROLE "nexus" IN SCHEMA "public" REVOKE ALL ON TABLES FROM "nexus_readonly"' in joined
    assert 'GRANT SELECT ON TABLE "public"."customers"' in joined
    assert 'GRANT SELECT ON TABLE "public"."order_items"' in joined
    assert 'GRANT SELECT ON TABLE "public"."users"' not in joined
