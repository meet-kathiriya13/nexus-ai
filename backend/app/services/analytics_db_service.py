"""Read-only PostgreSQL analytics database service with schema discovery and timeouts."""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
import time
from typing import Any
import uuid

from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app.core.config import Settings
from app.core.exceptions import AITimeoutError, BadRequestError, ServiceUnavailableError
from app.core.logging import get_logger
from app.services.sql_validator import SQLValidator, validate_query_parameters

logger = get_logger(__name__)


@dataclass(frozen=True)
class TableColumnInfo:
    """Safe column metadata exposed for NL-to-SQL and schema discovery."""

    name: str
    data_type: str
    nullable: bool


@dataclass(frozen=True)
class TableSchemaInfo:
    """Safe schema description for a single allowlisted table or view."""

    schema_name: str
    table_name: str
    object_type: str  # "table" | "view"
    columns: tuple[TableColumnInfo, ...]


@dataclass(frozen=True)
class TableSummary:
    """Summary entry returned by list_permitted_tables."""

    schema_name: str
    table_name: str
    object_type: str


@dataclass(frozen=True)
class QueryExecutionResult:
    """Structured result from executing a validated read-only SQL query."""

    sql: str
    tables_accessed: tuple[str, ...]
    columns: tuple[str, ...]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    execution_ms: float


def _serialize_cell(value: Any) -> Any:
    """Convert database column values into JSON-safe Python primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    return str(value)


class AnalyticsDBService:
    """Executes allowlisted, read-only, bounded SQL analytics queries via SQLAlchemy."""

    def __init__(
        self,
        *,
        engine: Engine | None,
        settings: Settings,
        validator: SQLValidator | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._validator = validator or SQLValidator(
            allowed_tables=settings.BI_ALLOWED_TABLES,
            allowed_schemas=settings.BI_ALLOWED_SCHEMAS,
            max_rows=settings.SQL_QUERY_ROW_LIMIT,
        )

    @property
    def validator(self) -> SQLValidator:
        """Return the SQLValidator governing this analytics service."""
        return self._validator

    def _require_engine(self) -> Engine:
        """Ensure an active SQLAlchemy Engine is available for analytics."""
        if self._engine is None:
            raise ServiceUnavailableError(
                "Analytics database is not configured. Set DATABASE_URL in backend/.env."
            )
        return self._engine

    def _resolve_target_schemas(self, engine: Engine) -> list[str]:
        """Map configured schemas appropriately for PostgreSQL vs SQLite test databases."""
        if engine.dialect.name == "sqlite":
            return ["main"]
        return sorted(self._validator.allowed_schemas)

    def list_permitted_tables(self) -> list[TableSummary]:
        """List only allowlisted tables and views visible to the analytics layer."""
        engine = self._require_engine()
        allowed = self._validator.allowed_tables
        if not allowed:
            return []

        try:
            inspector = inspect(engine)
        except OperationalError as exc:
            logger.warning(
                "Analytics database inspection failed due to operational error",
                extra={"error_type": type(exc).__name__},
            )
            raise ServiceUnavailableError(
                "Analytics database is unavailable or rejected credentials."
            ) from exc
        except SQLAlchemyError as exc:
            logger.warning(
                "Analytics database inspection failed",
                extra={"error_type": type(exc).__name__},
            )
            raise BadRequestError("Unable to inspect analytics database schema.") from exc

        summaries: list[TableSummary] = []
        for schema in self._resolve_target_schemas(engine):
            inspector_schema = None if engine.dialect.name == "sqlite" else schema
            try:
                table_names = inspector.get_table_names(schema=inspector_schema)
                view_names = inspector.get_view_names(schema=inspector_schema)
            except OperationalError as exc:
                logger.warning(
                    "Analytics schema discovery failed due to database operational error",
                    extra={"schema": schema, "error_type": type(exc).__name__},
                )
                raise ServiceUnavailableError(
                    "Analytics database is unavailable or rejected credentials."
                ) from exc
            except SQLAlchemyError as exc:
                logger.warning(
                    "Schema listing skipped due to database error",
                    extra={"schema": schema, "error_type": type(exc).__name__},
                )
                continue

            for name in sorted(table_names):
                if name.lower() in allowed:
                    summaries.append(
                        TableSummary(
                            schema_name=schema,
                            table_name=name,
                            object_type="table",
                        )
                    )
            for name in sorted(view_names):
                if name.lower() in allowed:
                    summaries.append(
                        TableSummary(
                            schema_name=schema,
                            table_name=name,
                            object_type="view",
                        )
                    )

        return summaries

    def inspect_table_schema(self, table_name: str) -> TableSchemaInfo:
        """Inspect safe column names and data types for an allowlisted table or view."""
        engine = self._require_engine()
        cleaned_name = table_name.strip().lower()
        if not cleaned_name or cleaned_name not in self._validator.allowed_tables:
            raise BadRequestError(
                f"Table '{table_name}' is not in the permitted analytics allowlist."
            )

        try:
            inspector = inspect(engine)
        except OperationalError as exc:
            logger.warning(
                "Analytics database inspection failed due to operational error",
                extra={"error_type": type(exc).__name__},
            )
            raise ServiceUnavailableError(
                "Analytics database is unavailable or rejected credentials."
            ) from exc
        except SQLAlchemyError as exc:
            logger.warning(
                "Analytics database inspection failed",
                extra={"error_type": type(exc).__name__},
            )
            raise BadRequestError("Unable to inspect analytics table schema.") from exc

        for schema in self._resolve_target_schemas(engine):
            inspector_schema = None if engine.dialect.name == "sqlite" else schema
            try:
                table_names = {t.lower(): t for t in inspector.get_table_names(schema=inspector_schema)}
                view_names = {v.lower(): v for v in inspector.get_view_names(schema=inspector_schema)}

                actual_name = table_names.get(cleaned_name) or view_names.get(cleaned_name)
                if actual_name is None:
                    continue

                object_type = "view" if cleaned_name in view_names else "table"
                raw_cols = inspector.get_columns(actual_name, schema=inspector_schema)
            except OperationalError as exc:
                logger.warning(
                    "Analytics schema inspection failed due to database operational error",
                    extra={"schema": schema, "error_type": type(exc).__name__},
                )
                raise ServiceUnavailableError(
                    "Analytics database is unavailable or rejected credentials."
                ) from exc
            except SQLAlchemyError as exc:
                logger.warning(
                    "Analytics schema inspection error",
                    extra={"schema": schema, "error_type": type(exc).__name__},
                )
                raise BadRequestError("Unable to inspect analytics table schema.") from exc
            columns = tuple(
                TableColumnInfo(
                    name=str(col["name"]),
                    data_type=str(col["type"]),
                    nullable=bool(col.get("nullable", True)),
                )
                for col in raw_cols
            )
            return TableSchemaInfo(
                schema_name=schema,
                table_name=actual_name,
                object_type=object_type,
                columns=columns,
            )

        raise BadRequestError(
            f"Permitted table '{table_name}' was not found in the database."
        )

    def get_permitted_schema_context(
        self, target_tables: list[str] | None = None
    ) -> list[TableSchemaInfo]:
        """Collect column metadata for permitted tables, optionally filtered by target_tables."""
        summaries = self.list_permitted_tables()
        if target_tables:
            wanted = {t.strip().lower() for t in target_tables if t.strip()}
            for name in wanted:
                if name not in self._validator.allowed_tables:
                    raise BadRequestError(
                        f"Table '{name}' is not in the permitted analytics allowlist."
                    )
            summaries = [s for s in summaries if s.table_name.lower() in wanted]

        return [self.inspect_table_schema(s.table_name) for s in summaries]

    def execute_readonly_sql(
        self,
        raw_sql: str,
        params: dict[str, Any] | None = None,
    ) -> QueryExecutionResult:
        """Validate SQL, execute in a read-only timed transaction, and return bounded rows."""
        engine = self._require_engine()
        validated = self._validator.validate(raw_sql)
        safe_params = validate_query_parameters(params)

        timeout_ms = max(int(self._settings.SQL_QUERY_TIMEOUT_SECONDS * 1000), 1000)
        max_rows = self._settings.SQL_QUERY_ROW_LIMIT
        started_at = time.perf_counter()

        try:
            with engine.connect() as conn:
                if conn.dialect.name == "postgresql":
                    conn.execute(text("SET TRANSACTION READ ONLY"))
                    conn.execute(
                        text("SELECT set_config('statement_timeout', :timeout_ms, true)"),
                        {"timeout_ms": str(timeout_ms)},
                    )
                elif conn.dialect.name == "sqlite":
                    conn.execute(text("PRAGMA query_only = ON"))

                try:
                    result = conn.execute(text(validated.sql), safe_params)
                    columns = tuple(str(col) for col in result.keys())
                    fetched = result.fetchmany(max_rows + 1)
                    truncated = len(fetched) > max_rows
                    limited_rows = fetched[:max_rows]
                    rows = [
                        {col: _serialize_cell(val) for col, val in zip(columns, row)}
                        for row in limited_rows
                    ]
                finally:
                    conn.rollback()
                    if conn.dialect.name == "sqlite":
                        conn.execute(text("PRAGMA query_only = OFF"))
        except OperationalError as exc:
            msg_lower = str(exc).lower()
            if "statement timeout" in msg_lower or "canceling statement due to" in msg_lower:
                logger.warning(
                    "Analytics SQL query timed out",
                    extra={"timeout_seconds": self._settings.SQL_QUERY_TIMEOUT_SECONDS},
                )
                raise AITimeoutError(
                    "Analytics query exceeded the allowed execution timeout."
                ) from exc
            if "read-only" in msg_lower or "read only" in msg_lower:
                raise BadRequestError("Only read-only analytics queries are allowed.") from exc
            if any(
                marker in msg_lower
                for marker in (
                    "password authentication",
                    "authentication failed",
                    "could not connect",
                    "connection refused",
                    "no pg_hba.conf",
                )
            ):
                logger.warning(
                    "Analytics SQL database connection failed",
                    extra={"error_type": type(exc).__name__},
                )
                raise ServiceUnavailableError(
                    "Analytics database is unavailable or rejected credentials."
                ) from exc
            logger.warning(
                "Analytics SQL query failed",
                extra={"error_type": type(exc).__name__},
            )
            raise BadRequestError("Analytics SQL query could not be executed.") from exc
        except SQLAlchemyError as exc:
            logger.warning(
                "Analytics SQL query error",
                extra={"error_type": type(exc).__name__},
            )
            raise BadRequestError("Analytics SQL query could not be executed.") from exc

        execution_ms = round((time.perf_counter() - started_at) * 1000, 2)
        logger.info(
            "Executed read-only analytics query",
            extra={
                "tables": list(validated.tables_accessed),
                "row_count": len(rows),
                "truncated": truncated,
                "execution_ms": execution_ms,
            },
        )
        return QueryExecutionResult(
            sql=validated.sql,
            tables_accessed=validated.tables_accessed,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_ms=execution_ms,
        )

