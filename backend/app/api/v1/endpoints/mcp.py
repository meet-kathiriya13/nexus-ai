"""Authenticated MCP server discovery, tools, resources, prompts, and health endpoints."""

from fastapi import APIRouter, Depends, Query, status

from app.api.deps import (
    get_current_user,
    get_mcp_client_manager,
    require_crud_rate_limit,
    require_mcp_rate_limit,
)
from app.mcp.client_manager import MCPClientManager
from app.models.user import User
from app.schemas.mcp import (
    MCPPromptListResponse,
    MCPResourceListResponse,
    MCPServerHealthResponse,
    MCPServerListResponse,
    MCPToolListResponse,
)

router = APIRouter(prefix="/mcp", tags=["MCP Integrations"])


@router.get(
    "/servers",
    response_model=MCPServerListResponse,
    status_code=status.HTTP_200_OK,
    summary="List configured MCP servers and trust status",
    dependencies=[Depends(require_crud_rate_limit)],
)
def list_mcp_servers(
    current_user: User = Depends(get_current_user),
    mcp_manager: MCPClientManager = Depends(get_mcp_client_manager),
) -> MCPServerListResponse:
    """List configured internal and external MCP servers along with allowlist/approval state."""
    _ = current_user
    servers = mcp_manager.list_servers()
    return MCPServerListResponse(servers=servers, total=len(servers))


@router.get(
    "/tools",
    response_model=MCPToolListResponse,
    status_code=status.HTTP_200_OK,
    summary="List discovered tools from permitted MCP servers",
    dependencies=[Depends(require_mcp_rate_limit)],
)
async def list_mcp_tools(
    server_id: str | None = Query(default=None, description="Optional MCP server ID filter."),
    current_user: User = Depends(get_current_user),
    mcp_manager: MCPClientManager = Depends(get_mcp_client_manager),
) -> MCPToolListResponse:
    """Discover tools from allowlisted and approved MCP servers."""
    _ = current_user
    tools = await mcp_manager.discover_tools(server_id=server_id)
    return MCPToolListResponse(tools=tools, total=len(tools))


@router.get(
    "/resources",
    response_model=MCPResourceListResponse,
    status_code=status.HTTP_200_OK,
    summary="List discovered resources from permitted MCP servers",
    dependencies=[Depends(require_mcp_rate_limit)],
)
async def list_mcp_resources(
    server_id: str | None = Query(default=None, description="Optional MCP server ID filter."),
    current_user: User = Depends(get_current_user),
    mcp_manager: MCPClientManager = Depends(get_mcp_client_manager),
) -> MCPResourceListResponse:
    """Discover non-sensitive resources from allowlisted and approved MCP servers."""
    _ = current_user
    resources = await mcp_manager.discover_resources(server_id=server_id)
    return MCPResourceListResponse(resources=resources, total=len(resources))


@router.get(
    "/prompts",
    response_model=MCPPromptListResponse,
    status_code=status.HTTP_200_OK,
    summary="List discovered prompt templates from permitted MCP servers",
    dependencies=[Depends(require_mcp_rate_limit)],
)
async def list_mcp_prompts(
    server_id: str | None = Query(default=None, description="Optional MCP server ID filter."),
    current_user: User = Depends(get_current_user),
    mcp_manager: MCPClientManager = Depends(get_mcp_client_manager),
) -> MCPPromptListResponse:
    """Discover prompt templates exposed by allowlisted and approved MCP servers."""
    _ = current_user
    prompts = await mcp_manager.discover_prompts(server_id=server_id)
    return MCPPromptListResponse(prompts=prompts, total=len(prompts))


@router.get(
    "/servers/{server_id}/health",
    response_model=MCPServerHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Check live MCP server connection health",
    dependencies=[Depends(require_mcp_rate_limit)],
)
async def check_mcp_server_health(
    server_id: str,
    current_user: User = Depends(get_current_user),
    mcp_manager: MCPClientManager = Depends(get_mcp_client_manager),
) -> MCPServerHealthResponse:
    """Verify live MCP server connectivity, capabilities, and approval state."""
    _ = current_user
    return await mcp_manager.check_server_health(server_id)

