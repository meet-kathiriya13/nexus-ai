"""Live PostgreSQL integration test verifying Phase 12.2 BI read-only role least privilege."""

import os
import secrets

import psycopg
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import InternalError, OperationalError, ProgrammingError

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.database.bi_role import (
    inspect_bi_role_privileges,
    normalize_psycopg_dsn,
    provision_bi_readonly_role,
)
from app.services.analytics_db_service import AnalyticsDBService

_ADMIN_URL = os.environ.get("NEXUS_TEST_PG_ADMIN_URL", "").strip()


@pytest.mark.skipif(
    not _ADMIN_URL,
    reason="Set NEXUS_TEST_PG_ADMIN_URL to run live PostgreSQL BI role privilege verification.",
)
def test_live_postgres_bi_readonly_role_enforces_least_privilege() -> None:
    """Provision a temporary BI read-only role on live PostgreSQL and verify all allow/deny boundaries."""
    from urllib.parse import quote, unquote, urlsplit

    parsed = urlsplit(_ADMIN_URL)
    db_name = unquote(parsed.path.lstrip("/")) or "nexus_ai"
    owner_role = unquote(parsed.username) if parsed.username else None
    temp_role = f"nexus_ro_verify_{secrets.token_hex(4)}"
    temp_password = secrets.token_urlsafe(24)

    host_port = f"{parsed.hostname}:{parsed.port or 5432}"
    ro_sqlalchemy_url = (
        f"postgresql+psycopg://{temp_role}:{quote(temp_password, safe='')}@{host_port}/{db_name}"
    )
    bad_pw_url = f"postgresql+psycopg://{temp_role}:WrongPassword!123@{host_port}/{db_name}"

    admin_dsn = normalize_psycopg_dsn(_ADMIN_URL)
    ro_engine = None
    bad_engine = None

    try:
        with psycopg.connect(admin_dsn, autocommit=True) as admin_conn:
            provision_res = provision_bi_readonly_role(
                admin_conn,
                role_name=temp_role,
                role_password=temp_password,
                database_name=db_name,
                owner_role=owner_role,
            )
            assert provision_res.granted_tables == (
                "customers",
                "products",
                "orders",
                "order_items",
            )

            report = inspect_bi_role_privileges(admin_conn, role_name=temp_role)
            assert report.exists is True
            assert report.can_login is True
            assert report.is_superuser is False
            assert report.can_create_db is False
            assert report.can_create_role is False
            assert report.bypass_rls is False
            assert sorted(report.table_privileges.keys()) == [
                "customers",
                "order_items",
                "orders",
                "products",
            ]
            for table, privs in report.table_privileges.items():
                assert privs == ("SELECT",), f"Unexpected grants on {table}: {privs}"

        settings = Settings(
            APP_ENV="test",
            DATABASE_URL=_ADMIN_URL,
            BI_READONLY_DATABASE_URL=ro_sqlalchemy_url,
            SQL_QUERY_ROW_LIMIT=50,
            SQL_QUERY_TIMEOUT_SECONDS=5,
            _env_file=None,
        )
        ro_engine = create_engine(ro_sqlalchemy_url)
        analytics = AnalyticsDBService(engine=ro_engine, settings=settings)

        # 1. BI SELECT queries succeed
        res = analytics.execute_readonly_sql("SELECT COUNT(*) AS cnt FROM orders")
        assert res.row_count == 1
        assert int(res.rows[0]["cnt"]) >= 12

        # 2–5. Direct PostgreSQL engine rejects writes and restricted internal tables
        write_statements = (
            "INSERT INTO customers (company_name, segment, region, industry) "
            "VALUES ('BlockedCo', 'SMB', 'US', 'Tech')",
            "UPDATE products SET unit_price = 0.01",
            "DELETE FROM order_items",
        )
        with ro_engine.connect() as conn:
            # Default role setting enforces read-only transactions first (ReadOnlySqlTransaction).
            for write_sql in write_statements:
                with pytest.raises(InternalError) as ro_exc:
                    conn.execute(text(write_sql))
                assert isinstance(ro_exc.value.orig, psycopg.errors.ReadOnlySqlTransaction)
                conn.rollback()

            # Even in an explicit READ WRITE transaction, table ACLs independently deny writes.
            for write_sql in write_statements:
                conn.execute(text("SET TRANSACTION READ WRITE"))
                with pytest.raises(ProgrammingError) as priv_exc:
                    conn.execute(text(write_sql))
                assert isinstance(priv_exc.value.orig, psycopg.errors.InsufficientPrivilege)
                conn.rollback()

            for blocked_table in (
                "users",
                "alembic_version",
                "documents",
                "conversations",
                "approval_requests",
                "user_memories",
            ):
                with pytest.raises(ProgrammingError):
                    conn.execute(text(f"SELECT COUNT(*) FROM {blocked_table}"))
                conn.rollback()

        # 6. Invalid credentials fail safely without exposing secrets
        bad_engine = create_engine(bad_pw_url)
        bad_analytics = AnalyticsDBService(engine=bad_engine, settings=settings)
        with pytest.raises(ServiceUnavailableError) as bad_exc:
            bad_analytics.execute_readonly_sql("SELECT COUNT(*) FROM orders")
        assert "WrongPassword!123" not in bad_exc.value.message
    finally:
        if ro_engine is not None:
            ro_engine.dispose()
        if bad_engine is not None:
            bad_engine.dispose()
        with psycopg.connect(admin_dsn, autocommit=True) as admin_conn:
            with admin_conn.cursor() as cur:
                cur.execute(f'REASSIGN OWNED BY "{temp_role}" TO "{owner_role or "nexus"}"')
                cur.execute(f'DROP OWNED BY "{temp_role}"')
                cur.execute(f'DROP ROLE IF EXISTS "{temp_role}"')
