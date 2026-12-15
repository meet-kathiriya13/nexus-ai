"""Reusable FastAPI dependencies for authentication, AI services, and request context."""

import asyncio
import uuid

from typing import Any

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.checkpoint.base import BaseCheckpointSaver
from sqlalchemy.orm import Session, sessionmaker

from app.agents.checkpoint import create_checkpointer
from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError, UnauthorizedError
from app.core.rate_limit import (
    RateLimiterBackend,
    enforce_chat_user_limits,
    enforce_crud_limits,
    enforce_mcp_limits,
    enforce_rag_search_limits,
    enforce_upload_rate_limits,
    get_rate_limiter,
)
from app.core.security import decode_access_token
from app.core.token_revocation import TokenRevocationStore, create_token_revocation_store
from app.database.session import get_db
from app.mcp.client_manager import MCPClientManager
from app.mcp.server import create_nexus_mcp_server
from app.models.user import User
from app.rag.embeddings import GeminiEmbeddingService
from app.rag.vector_store import ChromaVectorStore
from app.services.agent_service import AgentService
from app.services.analytics_db_service import AnalyticsDBService
from app.services.approval_service import ApprovalService
from app.services.auth_service import get_user_by_id
from app.services.chat_service import ChatService, ConversationContextStore
from app.services.conversation_service import ConversationService
from app.services.gemini_service import GeminiService
from app.services.memory_service import MemoryService
from app.services.nl_to_sql_service import NLToSQLService
from app.services.rag_service import RAGService
from app.tools.builtin import create_default_tool_registry
from app.tools.registry import ToolRegistry

_bearer_scheme = HTTPBearer(auto_error=False)


def get_token_revocation_store(
    request: Request,
    settings: Settings = Depends(get_settings),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
) -> TokenRevocationStore:
    """Return app-scoped JWT revocation store (lazily constructed when not pre-initialized)."""
    store: TokenRevocationStore | None = getattr(
        request.app.state, "token_revocation_store", None
    )
    if store is None:
        store = create_token_revocation_store(settings, limiter)
        request.app.state.token_revocation_store = store
    return store


def _load_active_user_sync(
    session_factory: sessionmaker[Session],
    user_id: uuid.UUID,
) -> User | None:
    with session_factory() as db:
        return get_user_by_id(db, user_id)


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_settings),
    revocation_store: TokenRevocationStore = Depends(get_token_revocation_store),
) -> User:
    """Validate JWT signature/expiry, check server-side revocation, and return the active User."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise UnauthorizedError("Authentication required.")

    payload = decode_access_token(credentials.credentials, settings)
    jti = str(payload["jti"])
    subject = payload.get("sub")
    try:
        user_id = uuid.UUID(str(subject))
    except (ValueError, TypeError) as exc:
        raise UnauthorizedError("Could not validate credentials.") from exc

    if await revocation_store.is_revoked(jti):
        raise UnauthorizedError("Could not validate credentials.")

    session_factory = _get_session_factory(request)
    user = await asyncio.to_thread(_load_active_user_sync, session_factory, user_id)
    if user is None or not user.is_active:
        raise UnauthorizedError("Could not validate credentials.")

    request.state.auth_jti = jti
    request.state.auth_exp = payload["exp"]
    return user


def get_gemini_service(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> GeminiService:
    """Return app-scoped GeminiService instance (lazily constructed if not pre-initialized)."""
    service: GeminiService | None = getattr(request.app.state, "gemini_service", None)
    if service is None:
        service = GeminiService(
            settings=settings,
            rate_limiter_provider=lambda: get_rate_limiter(request, settings),
        )
        request.app.state.gemini_service = service
    return service


def get_conversation_store(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ConversationContextStore:
    """Return app-scoped user-isolated conversation context store."""
    store: ConversationContextStore | None = getattr(request.app.state, "conversation_store", None)
    if store is None:
        store = ConversationContextStore(
            max_messages=settings.CHAT_CONTEXT_MAX_MESSAGES,
            max_conversations=settings.CHAT_CONTEXT_MAX_CONVERSATIONS,
            ttl_seconds=float(settings.CHAT_CONTEXT_TTL_SECONDS),
        )
        request.app.state.conversation_store = store
    return store


def get_chat_service(
    gemini_service: GeminiService = Depends(get_gemini_service),
    context_store: ConversationContextStore = Depends(get_conversation_store),
    settings: Settings = Depends(get_settings),
) -> ChatService:
    """Build ChatService wired with GeminiService and ConversationContextStore."""
    return ChatService(
        gemini_service=gemini_service,
        context_store=context_store,
        settings=settings,
    )


def get_analytics_db_service(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> AnalyticsDBService:
    """Return app-scoped AnalyticsDBService bound to the configured BI/primary engine."""
    service: AnalyticsDBService | None = getattr(request.app.state, "analytics_db_service", None)
    if service is None:
        engine = getattr(request.app.state, "bi_engine", None) or getattr(
            request.app.state, "db_engine", None
        )
        service = AnalyticsDBService(engine=engine, settings=settings)
        request.app.state.analytics_db_service = service
    return service


def get_nl_to_sql_service(
    request: Request,
    analytics_db: AnalyticsDBService = Depends(get_analytics_db_service),
    gemini_service: GeminiService = Depends(get_gemini_service),
    settings: Settings = Depends(get_settings),
) -> NLToSQLService:
    """Return app-scoped NLToSQLService."""
    service: NLToSQLService | None = getattr(request.app.state, "nl_to_sql_service", None)
    if service is None:
        service = NLToSQLService(
            analytics_db=analytics_db,
            gemini_service=gemini_service,
            settings=settings,
        )
        request.app.state.nl_to_sql_service = service
    return service


def get_embedding_service(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> GeminiEmbeddingService:
    """Return app-scoped GeminiEmbeddingService."""
    service: GeminiEmbeddingService | None = getattr(request.app.state, "embedding_service", None)
    if service is None:
        service = GeminiEmbeddingService(
            settings=settings,
            rate_limiter_provider=lambda: get_rate_limiter(request, settings),
        )
        request.app.state.embedding_service = service
    return service


def get_vector_store(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ChromaVectorStore:
    """Return app-scoped ChromaVectorStore."""
    store: ChromaVectorStore | None = getattr(request.app.state, "vector_store", None)
    if store is None:
        store = ChromaVectorStore(
            persist_directory=settings.CHROMA_PERSIST_DIRECTORY,
            base_collection_name=settings.CHROMA_COLLECTION_NAME,
        )
        request.app.state.vector_store = store
    return store


def get_rag_service(
    request: Request,
    settings: Settings = Depends(get_settings),
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    gemini_service: GeminiService = Depends(get_gemini_service),
) -> RAGService:
    """Return app-scoped RAGService."""
    service: RAGService | None = getattr(request.app.state, "rag_service", None)
    if service is None:
        service = RAGService(
            settings=settings,
            embedding_service=embedding_service,
            vector_store=vector_store,
            gemini_service=gemini_service,
        )
        request.app.state.rag_service = service
    return service


def get_tool_registry(
    request: Request,
    analytics_db: AnalyticsDBService = Depends(get_analytics_db_service),
    nl_to_sql: NLToSQLService = Depends(get_nl_to_sql_service),
    rag_service: RAGService = Depends(get_rag_service),
    settings: Settings = Depends(get_settings),
) -> ToolRegistry:
    """Return app-scoped ToolRegistry instance with built-in, BI, and RAG tools."""
    registry: ToolRegistry | None = getattr(request.app.state, "tool_registry", None)
    if registry is None:
        registry = create_default_tool_registry(
            analytics_db=analytics_db,
            nl_to_sql=nl_to_sql,
            rag_service=rag_service,
            bi_timeout_seconds=float(settings.SQL_QUERY_TIMEOUT_SECONDS) + 5.0,
            rag_timeout_seconds=float(settings.GEMINI_TIMEOUT_SECONDS) + 5.0,
            include_demo_approval_tool=settings.DEMO_APPROVAL_TOOL_ENABLED,
        )
        request.app.state.tool_registry = registry
    return registry


def get_agent_conversation_store(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ConversationContextStore:
    """Return app-scoped user-isolated conversation store for agent sessions."""
    store: ConversationContextStore | None = getattr(
        request.app.state, "agent_conversation_store", None
    )
    if store is None:
        store = ConversationContextStore(
            max_messages=settings.CHAT_CONTEXT_MAX_MESSAGES,
            max_conversations=settings.CHAT_CONTEXT_MAX_CONVERSATIONS,
            ttl_seconds=float(settings.CHAT_CONTEXT_TTL_SECONDS),
        )
        request.app.state.agent_conversation_store = store
    return store


def get_mcp_client_manager(
    request: Request,
    settings: Settings = Depends(get_settings),
    analytics_db: AnalyticsDBService = Depends(get_analytics_db_service),
    rag_service: RAGService = Depends(get_rag_service),
) -> MCPClientManager:
    """Return app-scoped MCPClientManager wired with internal NEXUS MCP server and policy."""
    manager: MCPClientManager | None = getattr(request.app.state, "mcp_client_manager", None)
    if manager is None:
        internal_server = getattr(request.app.state, "nexus_mcp_server", None)
        if internal_server is None and settings.MCP_INTERNAL_SERVER_ENABLED:
            internal_server = create_nexus_mcp_server(
                settings=settings,
                analytics_db=analytics_db,
                rag_service=rag_service,
            )
            request.app.state.nexus_mcp_server = internal_server
        manager = MCPClientManager(settings=settings, internal_server=internal_server)
        request.app.state.mcp_client_manager = manager
    return manager


def _get_session_factory(request: Request) -> sessionmaker[Session]:
    session_factory: sessionmaker[Session] | None = getattr(
        request.app.state, "session_factory", None
    )
    if session_factory is None:
        raise ConfigurationError("Database is not configured. Set DATABASE_URL in environment.")
    return session_factory


def get_checkpointer(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> BaseCheckpointSaver[Any] | None:
    """Return app-scoped persistent LangGraph checkpointer when database is initialized."""
    checkpointer: BaseCheckpointSaver[Any] | None = getattr(
        request.app.state, "checkpointer", None
    )
    if checkpointer is not None:
        return checkpointer
    session_factory: sessionmaker[Session] | None = getattr(
        request.app.state, "session_factory", None
    )
    if session_factory is None:
        return None
    checkpointer, close_cb = create_checkpointer(settings, session_factory)
    request.app.state.checkpointer = checkpointer
    request.app.state.checkpointer_close = close_cb
    return checkpointer


def get_conversation_service(
    request: Request,
    settings: Settings = Depends(get_settings),
    checkpointer: BaseCheckpointSaver[Any] | None = Depends(get_checkpointer),
) -> ConversationService:
    """Return app-scoped ConversationService."""
    service: ConversationService | None = getattr(
        request.app.state, "conversation_service", None
    )
    if service is None:
        session_factory = _get_session_factory(request)
        service = ConversationService(
            session_factory=session_factory,
            settings=settings,
            checkpointer=checkpointer,
        )
        request.app.state.conversation_service = service
    return service


def get_approval_service(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ApprovalService:
    """Return app-scoped ApprovalService."""
    service: ApprovalService | None = getattr(
        request.app.state, "approval_service", None
    )
    if service is None:
        session_factory = _get_session_factory(request)
        service = ApprovalService(
            session_factory=session_factory,
            settings=settings,
        )
        request.app.state.approval_service = service
    return service


def get_memory_service(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> MemoryService:
    """Return app-scoped MemoryService."""
    service: MemoryService | None = getattr(
        request.app.state, "memory_service", None
    )
    if service is None:
        session_factory = _get_session_factory(request)
        service = MemoryService(
            session_factory=session_factory,
            settings=settings,
        )
        request.app.state.memory_service = service
    return service


def get_agent_service(
    request: Request,
    settings: Settings = Depends(get_settings),
    tool_registry: ToolRegistry = Depends(get_tool_registry),
    context_store: ConversationContextStore = Depends(get_agent_conversation_store),
    mcp_client_manager: MCPClientManager = Depends(get_mcp_client_manager),
    checkpointer: BaseCheckpointSaver[Any] | None = Depends(get_checkpointer),
) -> AgentService:
    """Build AgentService wired with tools, MCP, persistent checkpointing, approvals, and memory."""
    session_factory: sessionmaker[Session] | None = getattr(
        request.app.state, "session_factory", None
    )
    conversation_service = getattr(request.app.state, "conversation_service", None)
    approval_service = getattr(request.app.state, "approval_service", None)
    memory_service = getattr(request.app.state, "memory_service", None)
    if session_factory is not None:
        if conversation_service is None:
            conversation_service = ConversationService(
                session_factory=session_factory,
                settings=settings,
                checkpointer=checkpointer,
            )
            request.app.state.conversation_service = conversation_service
        if approval_service is None:
            approval_service = ApprovalService(
                session_factory=session_factory,
                settings=settings,
            )
            request.app.state.approval_service = approval_service
        if memory_service is None:
            memory_service = MemoryService(
                session_factory=session_factory,
                settings=settings,
            )
            request.app.state.memory_service = memory_service

    return AgentService(
        settings=settings,
        tool_registry=tool_registry,
        context_store=context_store,
        mcp_client_manager=mcp_client_manager,
        checkpointer=checkpointer,
        conversation_service=conversation_service,
        approval_service=approval_service,
        memory_service=memory_service,
        rate_limiter_provider=lambda: get_rate_limiter(request, settings),
    )


async def require_chat_rate_limit(
    current_user: User = Depends(get_current_user),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """FastAPI dependency enforcing per-user chat RPM/daily limits and global Gemini check."""
    await enforce_chat_user_limits(
        user_id=str(current_user.id),
        limiter=limiter,
        settings=settings,
    )


async def require_upload_rate_limit(
    current_user: User = Depends(get_current_user),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """FastAPI dependency enforcing per-user document upload frequency and global Gemini check."""
    await enforce_upload_rate_limits(
        user_id=str(current_user.id),
        limiter=limiter,
        settings=settings,
    )


async def require_rag_search_rate_limit(
    current_user: User = Depends(get_current_user),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """FastAPI dependency enforcing per-user RAG semantic search limits and global Gemini check."""
    await enforce_rag_search_limits(
        user_id=str(current_user.id),
        limiter=limiter,
        settings=settings,
    )


async def require_mcp_rate_limit(
    current_user: User = Depends(get_current_user),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """FastAPI dependency enforcing per-user MCP discovery and health check limits."""
    await enforce_mcp_limits(
        user_id=str(current_user.id),
        limiter=limiter,
        settings=settings,
    )


async def require_crud_rate_limit(
    current_user: User = Depends(get_current_user),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """FastAPI dependency enforcing standard authenticated API CRUD limits."""
    await enforce_crud_limits(
        user_id=str(current_user.id),
        limiter=limiter,
        settings=settings,
    )
