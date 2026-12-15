"""Business Intelligence LangChain tools backed by AnalyticsDBService and NLToSQLService."""

import asyncio
import json
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.services.analytics_db_service import AnalyticsDBService
from app.services.nl_to_sql_service import NLToSQLService
from app.tools.registry import ToolRegistry


class InspectTableSchemaInput(BaseModel):
    """Input schema for inspecting a single allowlisted table's columns."""

    table_name: str = Field(
        min_length=1,
        max_length=128,
        description="Name of the permitted analytics table or view to inspect.",
    )


class ExecuteReadonlySQLInput(BaseModel):
    """Input schema for executing a validated read-only SQL SELECT/CTE query."""

    sql: str = Field(
        min_length=1,
        max_length=4000,
        description="A single read-only PostgreSQL SELECT or WITH CTE query over permitted tables.",
    )
    params: dict[str, str | int | float | bool | None] | None = Field(
        default=None,
        description="Optional named bind parameters for parameterized SQL queries.",
    )


class AskBusinessDataInput(BaseModel):
    """Input schema for answering a natural-language question over business data."""

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Natural-language business question about revenue, orders, customers, or products.",
    )
    target_tables: list[str] | None = Field(
        default=None,
        max_length=20,
        description="Optional subset of permitted table names to scope schema discovery.",
    )


def register_bi_tools(
    *,
    registry: ToolRegistry,
    analytics_db: AnalyticsDBService,
    nl_to_sql: NLToSQLService,
    query_timeout_seconds: float = 15.0,
) -> None:
    """Create and register Phase 6 Business Intelligence tools in the shared ToolRegistry."""

    @tool("list_database_tables")
    def list_database_tables_tool() -> str:
        """List all permitted business analytics tables and views available in the database."""
        tables = analytics_db.list_permitted_tables()
        payload = {
            "allowed_tables": [
                {
                    "schema": item.schema_name,
                    "table": item.table_name,
                    "type": item.object_type,
                }
                for item in tables
            ],
            "count": len(tables),
        }
        return json.dumps(payload)

    @tool("inspect_table_schema", args_schema=InspectTableSchemaInput)
    def inspect_table_schema_tool(table_name: str) -> str:
        """Inspect column names and data types for a permitted business analytics table."""
        schema_info = analytics_db.inspect_table_schema(table_name)
        payload = {
            "schema": schema_info.schema_name,
            "table": schema_info.table_name,
            "type": schema_info.object_type,
            "columns": [
                {
                    "name": col.name,
                    "data_type": col.data_type,
                    "nullable": col.nullable,
                }
                for col in schema_info.columns
            ],
        }
        return json.dumps(payload)

    @tool("execute_readonly_sql", args_schema=ExecuteReadonlySQLInput)
    async def execute_readonly_sql_tool(
        sql: str,
        params: dict[str, Any] | None = None,
    ) -> str:
        """Validate and execute a read-only SELECT/CTE SQL query on permitted analytics tables."""
        result = await asyncio.to_thread(
            analytics_db.execute_readonly_sql,
            sql,
            params,
        )
        return json.dumps(
            {
                "sql": result.sql,
                "tables_accessed": list(result.tables_accessed),
                "columns": list(result.columns),
                "row_count": result.row_count,
                "truncated": result.truncated,
                "execution_ms": result.execution_ms,
                "rows": result.rows,
            }
        )

    @tool("ask_business_data", args_schema=AskBusinessDataInput)
    async def ask_business_data_tool(
        question: str,
        target_tables: list[str] | None = None,
    ) -> str:
        """Answer a natural-language business question using schema discovery, validated SQL, and data analysis."""
        answer = await nl_to_sql.answer_question(
            question,
            target_tables=target_tables,
        )
        return json.dumps(
            {
                "question": answer.question,
                "sql": answer.sql,
                "tables_accessed": list(answer.tables_accessed),
                "row_count": answer.row_count,
                "truncated": answer.truncated,
                "rows": answer.rows,
                "answer": answer.answer,
            }
        )

    registry.register(
        list_database_tables_tool,
        category="business_intelligence",
        requires_approval=False,
        timeout_seconds=query_timeout_seconds,
    )
    registry.register(
        inspect_table_schema_tool,
        category="business_intelligence",
        requires_approval=False,
        timeout_seconds=query_timeout_seconds,
    )
    registry.register(
        execute_readonly_sql_tool,
        category="business_intelligence",
        requires_approval=False,
        timeout_seconds=query_timeout_seconds,
    )
    registry.register(
        ask_business_data_tool,
        category="business_intelligence",
        requires_approval=False,
        timeout_seconds=max(query_timeout_seconds, 30.0),
    )

