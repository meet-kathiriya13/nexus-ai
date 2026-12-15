"""Authenticated LangGraph agent execution and tool discovery endpoints."""

from fastapi import APIRouter, Depends, status

from app.api.deps import get_agent_service, get_current_user, require_crud_rate_limit
from app.core.config import Settings, get_settings
from app.core.rate_limit import (
    RateLimiterBackend,
    acquire_agent_run_lease,
    check_agent_execution_limits,
    consume_agent_execution_limits,
    get_rate_limiter,
)
from app.models.user import User
from app.schemas.agent import AgentRunRequest, AgentRunResponse, ToolInfoResponse
from app.services.agent_service import AgentService

router = APIRouter(prefix="/agent", tags=["Agent"])


@router.get(
    "/tools",
    response_model=list[ToolInfoResponse],
    status_code=status.HTTP_200_OK,
    summary="List registered agent tools",
    dependencies=[Depends(require_crud_rate_limit)],
)
async def list_agent_tools(
    current_user: User = Depends(get_current_user),
    agent_service: AgentService = Depends(get_agent_service),
) -> list[ToolInfoResponse]:
    """Return metadata for built-in and approved MCP tools available to the autonomous agent."""
    _ = current_user
    return await agent_service.list_all_tools()


@router.post(
    "/run",
    response_model=AgentRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Run the LangGraph autonomous agent",
)
async def run_agent(
    payload: AgentRunRequest,
    current_user: User = Depends(get_current_user),
    agent_service: AgentService = Depends(get_agent_service),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> AgentRunResponse:
    """Execute a multi-step tool-using LangGraph agent turn for the authenticated user."""
    uid = str(current_user.id)
    await check_agent_execution_limits(user_id=uid, limiter=limiter, settings=settings)
    lease = await acquire_agent_run_lease(user_id=uid, limiter=limiter, settings=settings)
    async with lease:
        await consume_agent_execution_limits(user_id=uid, limiter=limiter, settings=settings)
        return await agent_service.run(user_id=current_user.id, request=payload)

