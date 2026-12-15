"""LangChain RAG document search tool bound strictly to authenticated user context."""

from contextvars import ContextVar
import json
import uuid

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.services.rag_service import RAGService
from app.tools.registry import ToolRegistry

# Populated exclusively by AgentService from the verified JWT user ID (never from LLM args).
agent_user_id_ctx: ContextVar[str | None] = ContextVar("agent_user_id", default=None)


class SearchUserDocumentsInput(BaseModel):
    """Input schema for searching the authenticated user's uploaded documents."""

    query: str = Field(
        min_length=1,
        max_length=1000,
        description="Semantic search question about the user's uploaded PDF, TXT, or DOCX documents.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=15,
        description="Optional maximum number of relevant document passages to retrieve.",
    )


def register_rag_tools(
    *,
    registry: ToolRegistry,
    rag_service: RAGService,
    timeout_seconds: float = 30.0,
) -> None:
    """Register the `search_user_documents` RAG tool in the shared ToolRegistry."""

    @tool("search_user_documents", args_schema=SearchUserDocumentsInput)
    async def search_user_documents_tool(
        query: str,
        top_k: int | None = None,
    ) -> str:
        """Search the authenticated user's uploaded PDF, TXT, and DOCX documents and return grounded passages with citations."""
        raw_user_id = agent_user_id_ctx.get()
        if not raw_user_id:
            raise ValueError("Authenticated user context is required to search documents.")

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

    registry.register(
        search_user_documents_tool,
        category="rag_documents",
        requires_approval=False,
        timeout_seconds=timeout_seconds,
    )

