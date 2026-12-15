"""Idempotent PostgreSQL least-privilege BI read-only role provisioning and inspection."""

from collections.abc import Sequence
from dataclasses import dataclass
import os
import re
import sys
from urllib.parse import unquote, urlsplit

import psycopg
from psycopg import sql

from app.core.config import is_placeholder_secret
from app.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_BI_READONLY_ROLE = "nexus_readonly"
DEFAULT_BI_ANALYTICS_TABLES: tuple[str, ...] = (
    "customers",
    "products",
    "orders",
    "order_items",
)
_PG_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


@dataclass(frozen=True)
class BIRoleProvisionResult:
    """Summary of an idempotent PostgreSQL BI read-only role provisioning run."""

    role_name: str
    database_name: str
    schema_name: str
    created: bool
    granted_tables: tuple[str, ...]
    missing_tables: tuple[str, ...]


@dataclass(frozen=True)
class BIRolePrivilegeReport:
    """Actual PostgreSQL catalog privileges observed for a BI read-only role."""

    role_name: str
    exists: bool
    can_login: bool
    is_superuser: bool
    can_create_db: bool
    can_create_role: bool
    bypass_rls: bool
    inherit: bool
    table_privileges: dict[str, tuple[str, ...]]


def validate_pg_identifier(value: str, *, kind: str) -> str:
    """Validate and normalize a PostgreSQL identifier to prevent DDL injection."""
    cleaned = value.strip().lower()
    if not _PG_IDENTIFIER_RE.match(cleaned):
        raise ValueError(
            f"Invalid PostgreSQL {kind} identifier '{value}'. Must match ^[a-z_][a-z0-9_]{{0,62}}$."
        )
    return cleaned


def normalize_psycopg_dsn(database_url: str) -> str:
    """Convert SQLAlchemy psycopg URL into standard libpq/psycopg3 DSN without exposing secrets."""
    raw = database_url.strip()
    if raw.startswith("postgresql+psycopg://"):
        return "postgresql://" + raw[len("postgresql+psycopg://") :]
    if raw.startswith("postgresql+psycopg2://"):
        return "postgresql://" + raw[len("postgresql+psycopg2://") :]
    return raw


def _parse_database_name_from_url(database_url: str) -> str:
    parsed = urlsplit(database_url.strip())
    db_name = unquote(parsed.path.lstrip("/"))
    if not db_name:
        raise ValueError("Database name could not be determined from DATABASE_URL.")
    return validate_pg_identifier(db_name, kind="database")


def provision_bi_readonly_role(
    conn: psycopg.Connection[object],
    *,
    role_name: str = DEFAULT_BI_READONLY_ROLE,
    role_password: str,
    database_name: str,
    schema_name: str = "public",
    allowed_tables: Sequence[str] = DEFAULT_BI_ANALYTICS_TABLES,
    owner_role: str | None = None,
    statement_timeout_ms: int = 10000,
) -> BIRoleProvisionResult:
    """Provision or reconcile a least-privilege PostgreSQL BI read-only role idempotently."""
    safe_role = validate_pg_identifier(role_name, kind="role")
    safe_db = validate_pg_identifier(database_name, kind="database")
    safe_schema = validate_pg_identifier(schema_name, kind="schema")
    safe_tables = tuple(validate_pg_identifier(t, kind="table") for t in allowed_tables)
    safe_owner = validate_pg_identifier(owner_role, kind="owner role") if owner_role else None
    timeout_ms = max(1000, int(statement_timeout_ms))

    cleaned_pw = role_password.strip()
    if not cleaned_pw or is_placeholder_secret(cleaned_pw):
        raise ValueError("BI read-only role password must be a non-empty, non-placeholder value.")

    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (safe_role,))
        existed = cur.fetchone() is not None

        role_ident = sql.Identifier(safe_role)
        db_ident = sql.Identifier(safe_db)
        schema_ident = sql.Identifier(safe_schema)

        # Explicitly strip all privileged attributes and enforce LOGIN.
        role_stmt = (
            sql.SQL(
                "ALTER ROLE {role} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE "
                "NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD {pw}"
            )
            if existed
            else sql.SQL(
                "CREATE ROLE {role} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE "
                "NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD {pw}"
            )
        ).format(role=role_ident, pw=sql.Literal(cleaned_pw))
        cur.execute(role_stmt)

        # Defense-in-depth: role defaults to read-only transactions and bounded statement timeout.
        cur.execute(
            sql.SQL("ALTER ROLE {role} SET default_transaction_read_only = on").format(
                role=role_ident
            )
        )
        cur.execute(
            sql.SQL("ALTER ROLE {role} SET statement_timeout = {timeout_val}").format(
                role=role_ident,
                timeout_val=sql.Literal(f"{timeout_ms}ms"),
            )
        )

        # Clear broad privileges before re-granting explicit least-privilege permissions.
        cur.execute(
            sql.SQL("REVOKE ALL PRIVILEGES ON DATABASE {db} FROM {role}").format(
                db=db_ident, role=role_ident
            )
        )
        cur.execute(
            sql.SQL("REVOKE ALL ON SCHEMA {schema} FROM {role}").format(
                schema=schema_ident, role=role_ident
            )
        )
        cur.execute(
            sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA {schema} FROM {role}").format(
                schema=schema_ident, role=role_ident
            )
        )
        cur.execute(
            sql.SQL("REVOKE ALL ON ALL SEQUENCES IN SCHEMA {schema} FROM {role}").format(
                schema=schema_ident, role=role_ident
            )
        )
        cur.execute(
            sql.SQL("REVOKE ALL ON ALL FUNCTIONS IN SCHEMA {schema} FROM {role}").format(
                schema=schema_ident, role=role_ident
            )
        )

        # Ensure future tables created by owner_role require explicit GRANT SELECT.
        if safe_owner and safe_owner != safe_role:
            owner_ident = sql.Identifier(safe_owner)
            cur.execute(
                sql.SQL(
                    "ALTER DEFAULT PRIVILEGES FOR ROLE {owner} IN SCHEMA {schema} "
                    "REVOKE ALL ON TABLES FROM {role}"
                ).format(owner=owner_ident, schema=schema_ident, role=role_ident)
            )
            cur.execute(
                sql.SQL(
                    "ALTER DEFAULT PRIVILEGES FOR ROLE {owner} IN SCHEMA {schema} "
                    "REVOKE ALL ON SEQUENCES FROM {role}"
                ).format(owner=owner_ident, schema=schema_ident, role=role_ident)
            )

        cur.execute(
            sql.SQL("GRANT CONNECT ON DATABASE {db} TO {role}").format(
                db=db_ident, role=role_ident
            )
        )
        cur.execute(
            sql.SQL("GRANT USAGE ON SCHEMA {schema} TO {role}").format(
                schema=schema_ident, role=role_ident
            )
        )

        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = %s
              AND table_type IN ('BASE TABLE', 'VIEW')
            """,
            (safe_schema,),
        )
        existing_tables = {str(row[0]).lower() for row in cur.fetchall()}

        granted: list[str] = []
        missing: list[str] = []
        for tbl in safe_tables:
            if tbl in existing_tables:
                cur.execute(
                    sql.SQL("GRANT SELECT ON TABLE {schema}.{table} TO {role}").format(
                        schema=schema_ident,
                        table=sql.Identifier(tbl),
                        role=role_ident,
                    )
                )
                granted.append(tbl)
            else:
                missing.append(tbl)

    logger.info(
        "Provisioned least-privilege BI read-only role",
        extra={
            "role": safe_role,
            "database": safe_db,
            "schema": safe_schema,
            "role_created": not existed,
            "granted_tables": granted,
            "missing_tables": missing,
        },
    )
    return BIRoleProvisionResult(
        role_name=safe_role,
        database_name=safe_db,
        schema_name=safe_schema,
        created=not existed,
        granted_tables=tuple(granted),
        missing_tables=tuple(missing),
    )


def inspect_bi_role_privileges(
    conn: psycopg.Connection[object],
    *,
    role_name: str = DEFAULT_BI_READONLY_ROLE,
    schema_name: str = "public",
) -> BIRolePrivilegeReport:
    """Query PostgreSQL system catalogs for exact role attributes and table privileges."""
    safe_role = validate_pg_identifier(role_name, kind="role")
    safe_schema = validate_pg_identifier(schema_name, kind="schema")

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolbypassrls, rolinherit
            FROM pg_roles
            WHERE rolname = %s
            """,
            (safe_role,),
        )
        row = cur.fetchone()
        if row is None:
            return BIRolePrivilegeReport(
                role_name=safe_role,
                exists=False,
                can_login=False,
                is_superuser=False,
                can_create_db=False,
                can_create_role=False,
                bypass_rls=False,
                inherit=False,
                table_privileges={},
            )

        cur.execute(
            """
            SELECT table_name, privilege_type
            FROM information_schema.role_table_grants
            WHERE grantee = %s
              AND table_schema = %s
            ORDER BY table_name, privilege_type
            """,
            (safe_role, safe_schema),
        )
        privs: dict[str, list[str]] = {}
        for tbl_name, priv_type in cur.fetchall():
            privs.setdefault(str(tbl_name), []).append(str(priv_type))

    return BIRolePrivilegeReport(
        role_name=safe_role,
        exists=True,
        can_login=bool(row[0]),
        is_superuser=bool(row[1]),
        can_create_db=bool(row[2]),
        can_create_role=bool(row[3]),
        bypass_rls=bool(row[4]),
        inherit=bool(row[5]),
        table_privileges={k: tuple(v) for k, v in privs.items()},
    )


def _extract_ro_credentials_from_env() -> tuple[str, str] | None:
    """Resolve BI read-only role and password from BI_READONLY_* or BI_READONLY_DATABASE_URL without logging secrets."""
    explicit_pw = os.environ.get("BI_READONLY_PASSWORD", "").strip()
    explicit_user = os.environ.get("BI_READONLY_USER", DEFAULT_BI_READONLY_ROLE).strip()
    if explicit_pw and not is_placeholder_secret(explicit_pw):
        return explicit_user, explicit_pw

    ro_url = os.environ.get("BI_READONLY_DATABASE_URL", "").strip()
    if ro_url and not is_placeholder_secret(ro_url):
        parsed = urlsplit(ro_url)
        if parsed.username and parsed.password:
            decoded_pw = unquote(parsed.password)
            if not is_placeholder_secret(decoded_pw):
                return unquote(parsed.username), decoded_pw
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for idempotently provisioning the BI read-only PostgreSQL role."""
    args = list(argv if argv is not None else sys.argv[1:])
    if_configured = "--if-configured" in args

    admin_url = os.environ.get("DATABASE_URL", "").strip()
    if not admin_url or not admin_url.startswith("postgresql"):
        if if_configured:
            logger.info("BI role provisioning skipped: primary DATABASE_URL is not PostgreSQL")
            return 0
        print("Error: DATABASE_URL must point to a PostgreSQL instance.", file=sys.stderr)
        return 1

    creds = _extract_ro_credentials_from_env()
    if creds is None:
        if if_configured:
            logger.info(
                "BI role provisioning skipped: BI_READONLY_PASSWORD/BI_READONLY_DATABASE_URL not configured"
            )
            return 0
        print(
            "Error: Configure BI_READONLY_PASSWORD (or BI_READONLY_DATABASE_URL) before provisioning.",
            file=sys.stderr,
        )
        return 1

    role_name, role_password = creds
    parsed_admin = urlsplit(admin_url)
    owner_role = unquote(parsed_admin.username) if parsed_admin.username else None
    db_name = _parse_database_name_from_url(admin_url)

    with psycopg.connect(normalize_psycopg_dsn(admin_url), autocommit=True) as conn:
        result = provision_bi_readonly_role(
            conn,
            role_name=role_name,
            role_password=role_password,
            database_name=db_name,
            owner_role=owner_role,
        )
    print(
        f"Provisioned role '{result.role_name}' on database '{result.database_name}' "
        f"(granted={list(result.granted_tables)}, missing={list(result.missing_tables)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
