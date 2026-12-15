"""Version 1 API router aggregating domain endpoint routers."""

from fastapi import APIRouter

from app.api.v1.endpoints.agent import router as agent_router
from app.api.v1.endpoints.ai import router as ai_router
from app.api.v1.endpoints.approvals import router as approvals_router
from app.api.v1.endpoints.auth import router as auth_router
from app.api.v1.endpoints.conversations import router as conversations_router
from app.api.v1.endpoints.mcp import router as mcp_router
from app.api.v1.endpoints.memory import router as memory_router
from app.api.v1.endpoints.rag import router as rag_router
from app.api.v1.endpoints.system import router as system_router

api_v1_router = APIRouter()
api_v1_router.include_router(system_router)
api_v1_router.include_router(auth_router)
api_v1_router.include_router(ai_router)
api_v1_router.include_router(agent_router)
api_v1_router.include_router(conversations_router)
api_v1_router.include_router(approvals_router)
api_v1_router.include_router(memory_router)
api_v1_router.include_router(rag_router)
api_v1_router.include_router(mcp_router)

