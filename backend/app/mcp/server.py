"""Custom NEXUS AI MCP server exposing safe BI, RAG, and utility tools via FastMCP."""

import asyncio
import json
from typing import Any
import uuid

from mcp.server.fastmcp import FastMCP

from app.core.config import Settings, get_settings
from app.core.exceptions import NexusAIError
from app.core.logging import get_logger
from app.database.session import dispose_database, init_bi_database, init_database
from app.rag.embeddings import GeminiEmbeddingService
from app.rag.vector_store import ChromaVectorStore
from app.services.analytics_db_service import AnalyticsDBService
from app.services.gemini_service import GeminiService
from app.services.rag_service import RAGService
from app.tools.builtin import current_datetime_tool, evaluate_arithmetic_expression
from app.tools.rag_tools import agent_user_id_ctx

logger = get_logger(__name__)


def create_nexus_mcp_server(
    *,
    settings: Settings,
    analytics_db: AnalyticsDBService | None = None,
    rag_service: RAGService | None = None,
) -> FastMCP:
    """Create a FastMCP server exposing controlled NEXUS AI tools, resources, and prompts."""
    server = FastMCP(
        name=settings.MCP_SERVER_NAME,
        instructions=(
            "NEXUS AI Enterprise Business Operations MCP Server. "
            "All SQL operations are strictly read-only and allowlisted; "
            "document search is strictly scoped to the authenticated caller."
        ),
    )

    @server.tool(
        name="calculator",
        description="Safely evaluate basic arithmetic expressions (+, -, *, /, //, %, **) without arbitrary code execution.",
    )
    def mcp_calculator(expression: str) -> str:
        try:
            return evaluate_arithmetic_expression(expression)
        except (ValueError, ZeroDivisionError) as exc:
            return json.dumps({"error": str(exc)})

    @server.tool(
        name="current_datetime",
        description="Return current date, time, day of week, and ISO-8601 timestamp for a valid IANA timezone.",
    )
    def mcp_current_datetime(timezone_name: str = "UTC") -> str:
        try:
            return str(current_datetime_tool.invoke({"timezone_name": timezone_name}))
        except ValueError as exc:
            return json.dumps({"error": str(exc)})

    @server.tool(
        name="list_database_tables",
        description="List permitted read-only business analytics tables and views.",
    )
    def mcp_list_database_tables() -> str:
        if analytics_db is None:
            return json.dumps({"error": "Analytics database service is not configured."})
        try:
            tables = analytics_db.list_permitted_tables()
            return json.dumps(
                {
                    "allowed_tables": [
                        {"schema": t.schema_name, "table": t.table_name, "type": t.object_type}
                        for t in tables
                    ],
                    "count": len(tables),
                }
            )
        except NexusAIError as exc:
            return json.dumps({"error": exc.message})

    @server.tool(
        name="inspect_table_schema",
        description="Inspect column names and data types for a permitted analytics table.",
    )
    def mcp_inspect_table_schema(table_name: str) -> str:
        if analytics_db is None:
            return json.dumps({"error": "Analytics database service is not configured."})
        try:
            info = analytics_db.inspect_table_schema(table_name)
            return json.dumps(
                {
                    "schema": info.schema_name,
                    "table": info.table_name,
                    "type": info.object_type,
                    "columns": [
                        {"name": c.name, "data_type": c.data_type, "nullable": c.nullable}
                        for c in info.columns
                    ],
                }
            )
        except NexusAIError as exc:
            return json.dumps({"error": exc.message})

    @server.tool(
        name="execute_readonly_sql",
        description="Validate and execute a single read-only PostgreSQL SELECT or WITH CTE query over permitted tables.",
    )
    async def mcp_execute_readonly_sql(
        sql: str,
        params: dict[str, str | int | float | bool | None] | None = None,
    ) -> str:
        if analytics_db is None:
            return json.dumps({"error": "Analytics database service is not configured."})
        try:
            res = await asyncio.to_thread(analytics_db.execute_readonly_sql, sql, params)
            return json.dumps(
                {
                    "sql": res.sql,
                    "tables_accessed": list(res.tables_accessed),
                    "columns": list(res.columns),
                    "row_count": res.row_count,
                    "truncated": res.truncated,
                    "execution_ms": res.execution_ms,
                    "rows": res.rows,
                }
            )
        except NexusAIError as exc:
            return json.dumps({"error": exc.message})

    @server.tool(
        name="search_user_documents",
        description="Search the authenticated user's uploaded PDF, TXT, and DOCX documents with grounded citations.",
    )
    async def mcp_search_user_documents(query: str, top_k: int | None = None) -> str:
        if rag_service is None:
            return json.dumps({"error": "RAG service is not configured."})
        raw_user_id = agent_user_id_ctx.get()
        if not raw_user_id:
            return json.dumps(
                {"error": "Authenticated user context is required to search user documents."}
            )
        try:
            user_uuid = uuid.UUID(raw_user_id)
            result = await rag_service.search_documents(
                user_id=user_uuid,
                query=query,
                top_k=top_k,
                generate_answer=True,
            )
            return json.dumps(
                {
                    "query": result.query,
                    "found_context": result.found_context,
                    "answer": result.answer,
                    "citations": [c.model_dump() for c in result.citations],
                }
            )
        except (ValueError, NexusAIError) as exc:
            msg = exc.message if isinstance(exc, NexusAIError) else str(exc)
            return json.dumps({"error": msg})

    @server.resource(
        "nexus://platform/info",
        name="platform_info",
        description="Non-sensitive NEXUS AI capabilities, supported document types, and safety limits.",
        mime_type="application/json",
    )
    def resource_platform_info() -> str:
        return json.dumps(
            {
                "service": settings.APP_NAME,
                "version": settings.APP_VERSION,
                "mcp_server": settings.MCP_SERVER_NAME,
                "supported_document_types": ["pdf", "txt", "docx"],
                "sql_row_limit": settings.SQL_QUERY_ROW_LIMIT,
                "sql_timeout_seconds": settings.SQL_QUERY_TIMEOUT_SECONDS,
            }
        )

    @server.resource(
        "nexus://analytics/schema",
        name="analytics_permitted_tables",
        description="Permitted Business Intelligence table summaries (read-only allowlist only).",
        mime_type="application/json",
    )
    def resource_analytics_schema() -> str:
        if analytics_db is None:
            return json.dumps({"tables": [], "note": "Analytics DB not configured."})
        try:
            tables = analytics_db.list_permitted_tables()
            return json.dumps(
                {
                    "tables": [
                        {"schema": t.schema_name, "table": t.table_name, "type": t.object_type}
                        for t in tables
                    ]
                }
            )
        except NexusAIError as exc:
            return json.dumps({"tables": [], "error": exc.message})

    @server.prompt(
        name="business_revenue_summary",
        description="Template for analyzing business revenue and orders using read-only BI tools.",
    )
    def prompt_business_revenue_summary(timeframe: str = "current quarter") -> str:
        return (
            f"Analyze business revenue, order volume, and top customers for {timeframe}. "
            "First inspect permitted tables with `list_database_tables` and `inspect_table_schema`, "
            "then run a single read-only query via `execute_readonly_sql`."
        )

    @server.prompt(
        name="document_compliance_review",
        description="Template for checking uploaded company policies using user-scoped RAG search.",
    )
    def prompt_document_compliance_review(topic: str = "SLA") -> str:
        return (
            f"Search the user's uploaded documents for policies related to '{topic}' using "
            "`search_user_documents`, and summarize key obligations with source citations."
        )

    return server


async def _run_stdio_main() -> None:
    """Run the NEXUS AI MCP server over stdio transport for standalone MCP host integration."""
    settings = get_settings()
    engine, _ = init_database(settings)
    bi_engine, bi_dedicated = init_bi_database(settings, primary_engine=engine)
    try:
        analytics_db = AnalyticsDBService(engine=bi_engine, settings=settings)
        gemini = GeminiService(settings=settings)
        embeddings = GeminiEmbeddingService(settings=settings)
        vector_store = ChromaVectorStore(
            persist_directory=settings.CHROMA_PERSIST_DIRECTORY,
            base_collection_name=settings.CHROMA_COLLECTION_NAME,
        )
        rag_service = RAGService(
            settings=settings,
            embedding_service=embeddings,
            vector_store=vector_store,
            gemini_service=gemini,
        )
        server = create_nexus_mcp_server(
            settings=settings,
            analytics_db=analytics_db,
            rag_service=rag_service,
        )
        await server.run_stdio_async()
    finally:
        if bi_dedicated:
            dispose_database(bi_engine)
        dispose_database(engine)


if __name__ == "__main__":
    asyncio.run(_run_stdio_main())

