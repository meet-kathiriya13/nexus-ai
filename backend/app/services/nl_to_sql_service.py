"""Natural-language-to-SQL orchestration using permitted schema context and Gemini."""

import asyncio
from dataclasses import dataclass
import json
import re
from typing import Any

from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.core.logging import get_logger
from app.schemas.ai import TokenUsage
from app.services.analytics_db_service import AnalyticsDBService, TableSchemaInfo
from app.services.gemini_service import GeminiService
from app.services.sql_validator import SQLValidationError

logger = get_logger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json|sql)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)

_NL_TO_SQL_SYSTEM_PROMPT = (
    "You are a senior PostgreSQL Business Intelligence SQL generator. "
    "Generate a single read-only PostgreSQL SELECT query (optionally using WITH CTEs) "
    "to answer the user's business question using ONLY the tables and columns provided in the schema. "
    "Never use INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE, GRANT, REVOKE, or system catalogs. "
    "Always include a reasonable LIMIT (at most the configured row limit). "
    'Respond ONLY with valid JSON matching: {"sql": "<SELECT query>"}.'
)

_RESULT_EXPLANATION_SYSTEM_PROMPT = (
    "You are NEXUS AI, an enterprise Business Intelligence analyst. "
    "Answer the user's question concisely using ONLY the provided SQL query results. "
    "Do not invent metrics or extrapolate beyond the returned rows. "
    "If zero rows were returned, state that clearly."
)


@dataclass(frozen=True)
class BusinessDataAnswer:
    """Structured result from NL-to-SQL generation, validation, execution, and explanation."""

    question: str
    sql: str
    tables_accessed: tuple[str, ...]
    columns: tuple[str, ...]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    answer: str
    usage: TokenUsage


def format_schema_context(schemas: list[TableSchemaInfo]) -> str:
    """Format permitted table and column metadata into a compact prompt string."""
    lines: list[str] = []
    for table in schemas:
        cols_desc = ", ".join(
            f"{col.name} ({col.data_type}, {'nullable' if col.nullable else 'not null'})"
            for col in table.columns
        )
        lines.append(f"- {table.table_name} [{table.object_type}]: {cols_desc}")
    return "\n".join(lines)


def extract_sql_candidate(raw_text: str) -> str:
    """Extract SQL string from a JSON or plain-SQL Gemini response."""
    cleaned = _CODE_FENCE_RE.sub("", raw_text or "").strip()
    if not cleaned:
        raise SQLValidationError("Model returned an empty SQL generation response.")

    if cleaned.startswith("{"):
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict) and isinstance(parsed.get("sql"), str):
                candidate = parsed["sql"].strip()
                if candidate:
                    return candidate
        except json.JSONDecodeError:
            pass

    return cleaned


class NLToSQLService:
    """Coordinates schema discovery, Gemini SQL generation, SQL validation, and execution."""

    def __init__(
        self,
        *,
        analytics_db: AnalyticsDBService,
        gemini_service: GeminiService,
        settings: Settings,
    ) -> None:
        self._analytics_db = analytics_db
        self._gemini = gemini_service
        self._settings = settings

    async def answer_question(
        self,
        question: str,
        *,
        target_tables: list[str] | None = None,
    ) -> BusinessDataAnswer:
        """Answer a natural-language business data question safely via validated read-only SQL."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise BadRequestError("Business data question must not be empty.")

        schemas = self._analytics_db.get_permitted_schema_context(target_tables)
        if not schemas:
            raise BadRequestError(
                "No permitted analytics tables were found in the database. "
                "Verify BI_ALLOWED_TABLES and business data tables."
            )

        schema_text = format_schema_context(schemas)
        generation_prompt = (
            f"Permitted PostgreSQL Schema (row limit {self._settings.SQL_QUERY_ROW_LIMIT}):\n"
            f"{schema_text}\n\n"
            f"Question: {cleaned_question}"
        )

        sql_gen_result = await self._gemini.generate_reply(
            prompt=generation_prompt,
            system_instruction=_NL_TO_SQL_SYSTEM_PROMPT,
            temperature=0.0,
        )
        candidate_sql = extract_sql_candidate(sql_gen_result.text)

        # Strictly validate generated SQL before execution; never trust raw LLM output.
        validated = self._analytics_db.validator.validate(candidate_sql)

        db_timeout = float(self._settings.SQL_QUERY_TIMEOUT_SECONDS) + 1.0
        query_result = await asyncio.wait_for(
            asyncio.to_thread(self._analytics_db.execute_readonly_sql, validated.sql),
            timeout=db_timeout,
        )

        preview_rows = query_result.rows[:25]
        explanation_prompt = (
            f"Question: {cleaned_question}\n"
            f"Executed SQL: {query_result.sql}\n"
            f"Row count: {query_result.row_count} (truncated={query_result.truncated})\n"
            f"Rows (JSON): {json.dumps(preview_rows)}"
        )

        explanation_result = await self._gemini.generate_reply(
            prompt=explanation_prompt,
            system_instruction=_RESULT_EXPLANATION_SYSTEM_PROMPT,
            temperature=0.2,
        )

        logger.info(
            "Completed NL-to-SQL business query",
            extra={
                "tables": list(query_result.tables_accessed),
                "row_count": query_result.row_count,
                "execution_ms": query_result.execution_ms,
            },
        )

        return BusinessDataAnswer(
            question=cleaned_question,
            sql=query_result.sql,
            tables_accessed=query_result.tables_accessed,
            columns=query_result.columns,
            rows=query_result.rows,
            row_count=query_result.row_count,
            truncated=query_result.truncated,
            answer=explanation_result.text,
            usage=explanation_result.usage,
        )

