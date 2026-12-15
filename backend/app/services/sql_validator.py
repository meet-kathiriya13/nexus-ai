"""AST-based read-only SQL validation for NEXUS AI Business Intelligence."""

from collections.abc import Sequence
from dataclasses import dataclass
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.tokens import TokenType

from app.core.exceptions import BadRequestError

_MAX_SQL_LENGTH = 4000
_PARAM_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")

_HARD_BLOCKED_TABLES = frozenset(
    {
        "users",
        "alembic_version",
        "documents",
        "conversations",
        "conversation_messages",
        "approval_requests",
        "approval_audit_events",
        "user_memories",
        "agent_checkpoints",
        "agent_checkpoint_writes",
        "checkpoints",
        "checkpoint_blobs",
        "checkpoint_writes",
        "checkpoint_migrations",
        "pg_stat_activity",
        "pg_roles",
        "pg_user",
        "pg_shadow",
        "pg_authid",
        "pg_tables",
        "pg_class",
        "pg_namespace",
        "sqlite_master",
        "sqlite_schema",
    }
)

_BLOCKED_SCHEMAS = frozenset({"pg_catalog", "information_schema", "pg_toast", "pg_temp"})

_BLOCKED_PREFIXES = ("pg_", "sqlite_", "lo_", "dblink")

_DISALLOWED_AST_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Commit,
    exp.Rollback,
    exp.Grant,
    exp.Merge,
    exp.Copy,
    exp.Into,
    exp.Lock,
    exp.Set,
    exp.Use,
    exp.Pragma,
    exp.Transaction,
    exp.TruncateTable,
)

_DISALLOWED_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "dblink",
        "dblink_exec",
        "lo_import",
        "lo_export",
        "query_to_xml",
        "current_setting",
        "set_config",
        "inet_server_addr",
        "inet_client_addr",
    }
)


class SQLValidationError(BadRequestError):
    """Raised when a SQL query violates read-only or allowlist security policies."""

    def __init__(self, message: str) -> None:
        super().__init__(message=message)
        self.error_code = "sql_validation_error"


@dataclass(frozen=True)
class ValidatedSQL:
    """Normalized, validated read-only SQL query ready for execution."""

    sql: str
    original_sql: str
    tables_accessed: tuple[str, ...]
    row_limit: int
    had_cte: bool


def validate_query_parameters(params: dict[str, object] | None) -> dict[str, object]:
    """Validate SQL bind parameter names and return a clean parameter dictionary."""
    if not params:
        return {}
    cleaned: dict[str, object] = {}
    for key, value in params.items():
        if not isinstance(key, str) or not _PARAM_NAME_RE.match(key):
            raise SQLValidationError(f"Invalid SQL parameter name: '{key}'.")
        cleaned[key] = value
    return cleaned


class SQLValidator:
    """Enforces read-only SELECT/CTE queries, table allowlists, and row limits via AST."""

    def __init__(
        self,
        *,
        allowed_tables: Sequence[str],
        allowed_schemas: Sequence[str] = ("public",),
        max_rows: int = 100,
    ) -> None:
        self._allowed_tables = {
            t.strip().lower()
            for t in allowed_tables
            if t.strip()
            and t.strip().lower() not in _HARD_BLOCKED_TABLES
            and not t.strip().lower().startswith(_BLOCKED_PREFIXES)
        }
        self._allowed_schemas = {
            s.strip().lower()
            for s in allowed_schemas
            if s.strip() and s.strip().lower() not in _BLOCKED_SCHEMAS
        }
        self._max_rows = max(1, min(int(max_rows), 1000))

    @property
    def allowed_tables(self) -> frozenset[str]:
        """Return normalized allowlisted table names."""
        return frozenset(self._allowed_tables)

    @property
    def allowed_schemas(self) -> frozenset[str]:
        """Return normalized allowlisted schema names."""
        return frozenset(self._allowed_schemas)

    def validate(self, raw_sql: str) -> ValidatedSQL:
        """Validate a SQL string and return a normalized query capped to `max_rows`."""
        if not isinstance(raw_sql, str) or not raw_sql.strip():
            raise SQLValidationError("SQL query must not be empty.")

        cleaned = raw_sql.strip()
        if len(cleaned) > _MAX_SQL_LENGTH:
            raise SQLValidationError(f"SQL query exceeds {_MAX_SQL_LENGTH} characters.")

        self._check_single_statement_tokens(cleaned)

        stripped_semi = cleaned.rstrip(";").strip()
        if not stripped_semi:
            raise SQLValidationError("SQL query must not be empty.")

        try:
            statements = sqlglot.parse(stripped_semi, read="postgres")
        except ParseError as exc:
            raise SQLValidationError("Invalid SQL syntax.") from exc

        if len(statements) != 1 or statements[0] is None:
            raise SQLValidationError("Exactly one SQL statement is allowed.")

        root = statements[0]
        if not isinstance(root, (exp.Select, exp.Union)):
            raise SQLValidationError(
                "Only read-only SELECT queries and read-only CTEs are permitted."
            )

        self._validate_ast_nodes(root)
        tables_accessed = self._validate_table_references(root)
        had_cte = bool(root.find(exp.With))

        bounded = self._enforce_row_limit(root)
        normalized_sql = bounded.sql(dialect="postgres")

        return ValidatedSQL(
            sql=normalized_sql,
            original_sql=cleaned,
            tables_accessed=tables_accessed,
            row_limit=self._max_rows,
            had_cte=had_cte,
        )

    @staticmethod
    def _check_single_statement_tokens(sql: str) -> None:
        """Reject embedded semicolons that attempt multi-statement execution."""
        try:
            tokens = sqlglot.tokenize(sql, read="postgres")
        except Exception as exc:
            raise SQLValidationError("Invalid SQL token stream.") from exc

        semicolon_indices = [
            idx for idx, tok in enumerate(tokens) if tok.token_type == TokenType.SEMICOLON
        ]
        if not semicolon_indices:
            return
        if len(semicolon_indices) > 1 or semicolon_indices[0] != len(tokens) - 1:
            raise SQLValidationError("Multiple SQL statements are not allowed.")

    @staticmethod
    def _validate_ast_nodes(root: exp.Expression) -> None:
        """Walk the full AST to block mutating nodes and dangerous PostgreSQL functions."""
        for node in root.walk():
            if isinstance(node, _DISALLOWED_AST_TYPES):
                raise SQLValidationError(
                    f"Disallowed SQL operation detected: {type(node).__name__}."
                )
            if isinstance(node, (exp.Func, exp.Anonymous)):
                fn_name = (
                    node.name.lower()
                    if isinstance(node, exp.Anonymous)
                    else node.sql_name().lower()
                )
                if fn_name in _DISALLOWED_FUNCTIONS or fn_name.startswith(_BLOCKED_PREFIXES):
                    raise SQLValidationError(
                        f"Function '{fn_name}' is not permitted in analytics queries."
                    )

    def _validate_table_references(self, root: exp.Expression) -> tuple[str, ...]:
        """Verify all physical table references belong to permitted schemas and tables."""
        if not self._allowed_tables:
            raise SQLValidationError("No analytics tables are configured for querying.")

        cte_names = {
            cte.alias_or_name.lower()
            for cte in root.find_all(exp.CTE)
            if cte.alias_or_name
        }
        accessed: list[str] = []

        for table in root.find_all(exp.Table):
            catalog_name = table.catalog.lower() if table.catalog else ""
            schema_name = table.db.lower() if table.db else ""
            table_name = table.name.lower() if table.name else ""

            if catalog_name:
                raise SQLValidationError(
                    "Cross-database or catalog-qualified table references are not permitted."
                )

            if schema_name:
                if schema_name in _BLOCKED_SCHEMAS or schema_name not in self._allowed_schemas:
                    raise SQLValidationError(
                        f"Access to schema '{schema_name}' is not permitted."
                    )

            if not table_name:
                continue

            # Skip CTE references without explicit schema qualification
            if not schema_name and table_name in cte_names:
                continue

            if table_name in _HARD_BLOCKED_TABLES or table_name.startswith(_BLOCKED_PREFIXES):
                raise SQLValidationError(
                    f"Access to restricted table '{table_name}' is not permitted."
                )

            if table_name not in self._allowed_tables:
                raise SQLValidationError(
                    f"Table '{table_name}' is not in the permitted analytics allowlist."
                )

            if table_name not in accessed:
                accessed.append(table_name)

        return tuple(accessed)

    def _enforce_row_limit(self, root: exp.Expression) -> exp.Expression:
        """Ensure top-level query never exceeds `self._max_rows`."""
        limit_node = root.args.get("limit")
        if isinstance(limit_node, exp.Limit) and isinstance(limit_node.expression, exp.Literal):
            try:
                requested = int(limit_node.expression.this)
            except (TypeError, ValueError):
                requested = self._max_rows + 1
            if 1 <= requested <= self._max_rows:
                return root
            return root.limit(self._max_rows)  # type: ignore[attr-defined]

        return root.limit(self._max_rows)  # type: ignore[attr-defined]
