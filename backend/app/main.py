"""NEXUS AI FastAPI application factory and entrypoint."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncIterator

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.agents.checkpoint import create_checkpointer
from app.api.v1.router import api_v1_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.core.middleware import MaxJsonBodySizeMiddleware, SecurityAndRequestContextMiddleware
from app.core.rate_limit import create_rate_limiter
from app.core.token_revocation import create_token_revocation_store
from app.database.session import dispose_database, init_bi_database, init_database
from app.mcp.client_manager import MCPClientManager
from app.mcp.server import create_nexus_mcp_server
from app.rag.embeddings import GeminiEmbeddingService
from app.rag.vector_store import ChromaVectorStore
from app.schemas.common import HealthResponse, RootResponse
from app.services.agent_service import AgentService  # noqa: F401
from app.services.analytics_db_service import AnalyticsDBService
from app.services.approval_service import ApprovalService
from app.services.chat_service import ConversationContextStore
from app.services.conversation_service import ConversationService
from app.services.gemini_service import GeminiService
from app.services.memory_service import MemoryService
from app.services.nl_to_sql_service import NLToSQLService
from app.services.rag_service import RAGService
from app.tools.builtin import create_default_tool_registry

logger = get_logger(__name__)


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI instance for NEXUS AI."""
    settings = settings_override or get_settings()
    configure_logging(settings.LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting NEXUS AI backend",
            extra={
                "app_name": settings.APP_NAME,
                "version": settings.APP_VERSION,
                "environment": settings.APP_ENV,
            },
        )
        fastapi_app.state.rate_limiter = create_rate_limiter(settings)
        fastapi_app.state.token_revocation_store = create_token_revocation_store(
            settings, fastapi_app.state.rate_limiter
        )
        limiter_provider = lambda: getattr(fastapi_app.state, "rate_limiter", None)
        engine, session_factory = init_database(settings)
        bi_engine, bi_is_dedicated = init_bi_database(settings, primary_engine=engine)
        gemini_service = GeminiService(
            settings=settings,
            rate_limiter_provider=limiter_provider,
        )
        analytics_db = AnalyticsDBService(engine=bi_engine, settings=settings)
        nl_to_sql = NLToSQLService(
            analytics_db=analytics_db,
            gemini_service=gemini_service,
            settings=settings,
        )
        embedding_service = GeminiEmbeddingService(
            settings=settings,
            rate_limiter_provider=limiter_provider,
        )
        vector_store = ChromaVectorStore(
            persist_directory=settings.CHROMA_PERSIST_DIRECTORY,
            base_collection_name=settings.CHROMA_COLLECTION_NAME,
        )
        rag_service = RAGService(
            settings=settings,
            embedding_service=embedding_service,
            vector_store=vector_store,
            gemini_service=gemini_service,
        )
        nexus_mcp_server = (
            create_nexus_mcp_server(
                settings=settings,
                analytics_db=analytics_db,
                rag_service=rag_service,
            )
            if settings.MCP_INTERNAL_SERVER_ENABLED
            else None
        )
        mcp_client_manager = MCPClientManager(
            settings=settings,
            internal_server=nexus_mcp_server,
        )
        checkpointer, close_checkpointer = create_checkpointer(settings, session_factory)
        conversation_service = (
            ConversationService(
                session_factory=session_factory,
                settings=settings,
                checkpointer=checkpointer,
            )
            if session_factory is not None
            else None
        )
        approval_service = (
            ApprovalService(
                session_factory=session_factory,
                settings=settings,
            )
            if session_factory is not None
            else None
        )
        memory_service = (
            MemoryService(
                session_factory=session_factory,
                settings=settings,
            )
            if session_factory is not None
            else None
        )

        fastapi_app.state.db_engine = engine
        fastapi_app.state.bi_engine = bi_engine
        fastapi_app.state.bi_is_dedicated = bi_is_dedicated
        fastapi_app.state.session_factory = session_factory
        fastapi_app.state.gemini_service = gemini_service
        fastapi_app.state.analytics_db_service = analytics_db
        fastapi_app.state.nl_to_sql_service = nl_to_sql
        fastapi_app.state.embedding_service = embedding_service
        fastapi_app.state.vector_store = vector_store
        fastapi_app.state.rag_service = rag_service
        fastapi_app.state.nexus_mcp_server = nexus_mcp_server
        fastapi_app.state.mcp_client_manager = mcp_client_manager
        fastapi_app.state.checkpointer = checkpointer
        fastapi_app.state.checkpointer_close = close_checkpointer
        fastapi_app.state.conversation_service = conversation_service
        fastapi_app.state.approval_service = approval_service
        fastapi_app.state.memory_service = memory_service
        fastapi_app.state.conversation_store = ConversationContextStore(
            max_messages=settings.CHAT_CONTEXT_MAX_MESSAGES,
            max_conversations=settings.CHAT_CONTEXT_MAX_CONVERSATIONS,
            ttl_seconds=float(settings.CHAT_CONTEXT_TTL_SECONDS),
        )
        fastapi_app.state.tool_registry = create_default_tool_registry(
            analytics_db=analytics_db,
            nl_to_sql=nl_to_sql,
            rag_service=rag_service,
            bi_timeout_seconds=float(settings.SQL_QUERY_TIMEOUT_SECONDS) + 5.0,
            rag_timeout_seconds=float(settings.GEMINI_TIMEOUT_SECONDS) + 5.0,
            include_demo_approval_tool=settings.DEMO_APPROVAL_TOOL_ENABLED,
        )
        fastapi_app.state.agent_conversation_store = ConversationContextStore(
            max_messages=settings.CHAT_CONTEXT_MAX_MESSAGES,
            max_conversations=settings.CHAT_CONTEXT_MAX_CONVERSATIONS,
            ttl_seconds=float(settings.CHAT_CONTEXT_TTL_SECONDS),
        )
        try:
            yield
        finally:
            try:
                revocation_store = getattr(fastapi_app.state, "token_revocation_store", None)
                if revocation_store is not None:
                    try:
                        await revocation_store.aclose()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(
                            "Token revocation store shutdown raised an error",
                            extra={"error_type": type(exc).__name__},
                        )
                rate_limiter = getattr(fastapi_app.state, "rate_limiter", None)
                if rate_limiter is not None:
                    try:
                        await rate_limiter.aclose()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        # Never log raw exception text (could contain backend URIs) or mask app errors.
                        logger.warning(
                            "Rate limiter shutdown raised an error",
                            extra={"error_type": type(exc).__name__},
                        )
            finally:
                try:
                    close_checkpointer()
                finally:
                    if bi_is_dedicated:
                        dispose_database(bi_engine)
                    dispose_database(engine)
            fastapi_app.state.db_engine = None
            fastapi_app.state.bi_engine = None
            fastapi_app.state.bi_is_dedicated = False
            fastapi_app.state.session_factory = None
            fastapi_app.state.gemini_service = None
            fastapi_app.state.analytics_db_service = None
            fastapi_app.state.nl_to_sql_service = None
            fastapi_app.state.embedding_service = None
            fastapi_app.state.vector_store = None
            fastapi_app.state.rag_service = None
            fastapi_app.state.nexus_mcp_server = None
            fastapi_app.state.mcp_client_manager = None
            fastapi_app.state.checkpointer = None
            fastapi_app.state.checkpointer_close = None
            fastapi_app.state.conversation_service = None
            fastapi_app.state.approval_service = None
            fastapi_app.state.memory_service = None
            fastapi_app.state.conversation_store = None
            fastapi_app.state.tool_registry = None
            fastapi_app.state.agent_conversation_store = None
            fastapi_app.state.rate_limiter = None
            fastapi_app.state.token_revocation_store = None
            logger.info("Shutting down NEXUS AI backend")

    docs_url = "/docs" if settings.APP_ENV not in {"production", "staging"} else None
    redoc_url = "/redoc" if settings.APP_ENV not in {"production", "staging"} else None

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Autonomous Business Operations AI Agent Platform",
        docs_url=docs_url,
        redoc_url=redoc_url,
        lifespan=lifespan,
    )

    if settings_override is not None:
        app.dependency_overrides[get_settings] = lambda: settings_override

    # Middleware execution order (outermost -> innermost; last added wraps outermost):
    # SecurityAndRequestContext -> TrustedHost -> CORS -> MaxJsonBodySize -> Router
    app.add_middleware(
        MaxJsonBodySizeMiddleware,
        max_bytes=settings.MAX_JSON_BODY_BYTES,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.BACKEND_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.effective_allowed_hosts,
        www_redirect=False,
    )
    app.add_middleware(
        SecurityAndRequestContextMiddleware,
        settings=settings,
    )

    effective_debug = settings.DEBUG and settings.APP_ENV not in {"production", "staging"}
    register_exception_handlers(app, debug=effective_debug)

    @app.get("/", response_model=RootResponse, tags=["System"], summary="Service root")
    async def root(active_settings: Settings = Depends(get_settings)) -> RootResponse:
        """Return basic service metadata and API discovery links."""
        return RootResponse(
            name=active_settings.APP_NAME,
            version=active_settings.APP_VERSION,
            environment=active_settings.APP_ENV,
            api_v1_prefix=active_settings.API_V1_PREFIX,
            docs_url=docs_url,
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Health check",
    )
    async def health(active_settings: Settings = Depends(get_settings)) -> HealthResponse:
        """Liveness check endpoint verifying the API process is responsive."""
        return HealthResponse(
            status="healthy",
            service=active_settings.APP_NAME,
            version=active_settings.APP_VERSION,
            environment=active_settings.APP_ENV,
            timestamp=datetime.now(timezone.utc),
        )

    app.include_router(api_v1_router, prefix=settings.API_V1_PREFIX)
    return app


app = create_app()

