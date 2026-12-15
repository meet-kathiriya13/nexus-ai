"""Pydantic schemas for MCP server discovery, tools, resources, prompts, and health."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class MCPServerInfoResponse(BaseModel):
    """Non-sensitive configuration and trust status for a configured MCP server."""

    server_id: str
    transport: Literal["in_memory", "stdio", "streamable_http"]
    description: str
    is_external: bool
    enabled: bool
    allowed: bool
    approved: bool


class MCPServerListResponse(BaseModel):
    """List of configured MCP servers visible to authenticated users."""

    servers: list[MCPServerInfoResponse]
    total: int


class MCPToolInfoResponse(BaseModel):
    """Discovered MCP tool schema metadata."""

    server_id: str
    agent_tool_name: str
    name: str
    description: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    is_external: bool


class MCPToolListResponse(BaseModel):
    """Discovered MCP tools across permitted servers."""

    tools: list[MCPToolInfoResponse]
    total: int


class MCPResourceInfoResponse(BaseModel):
    """Discovered MCP resource metadata."""

    server_id: str
    uri: str
    name: str
    description: str
    mime_type: str | None = None


class MCPResourceListResponse(BaseModel):
    """Discovered MCP resources across permitted servers."""

    resources: list[MCPResourceInfoResponse]
    total: int


class MCPPromptInfoResponse(BaseModel):
    """Discovered MCP prompt template metadata."""

    server_id: str
    name: str
    description: str
    arguments: list[str] = Field(default_factory=list)


class MCPPromptListResponse(BaseModel):
    """Discovered MCP prompts across permitted servers."""

    prompts: list[MCPPromptInfoResponse]
    total: int


class MCPServerHealthResponse(BaseModel):
    """Live connectivity and capability health snapshot for an MCP server."""

    server_id: str
    status: Literal["healthy", "unapproved", "disabled", "unreachable", "error"]
    transport: str
    is_external: bool
    tools_count: int = 0
    resources_count: int = 0
    prompts_count: int = 0
    latency_ms: float | None = None
    detail: str | None = None
    checked_at: datetime

