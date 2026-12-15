"""Pydantic schemas for LangGraph agent execution and tool discovery endpoints."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.schemas.ai import TokenUsage


class ToolInfoResponse(BaseModel):
    """Public metadata describing a tool registered in the agent's ToolRegistry."""

    name: str
    description: str
    category: str
    requires_approval: bool


class AgentRunRequest(BaseModel):
    """Request payload for running the LangGraph autonomous agent."""

    message: str = Field(min_length=1, max_length=16000)
    conversation_id: str | None = Field(default=None, max_length=128)
    system_instruction: str | None = Field(default=None, max_length=4000)
    max_iterations: int | None = Field(default=None, ge=1, le=50)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        """Trim surrounding whitespace and reject empty messages."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message must not be empty.")
        return cleaned

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str | None) -> str | None:
        """Normalize conversation ID and reject blank strings when provided."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("conversation_id must not be blank when provided.")
        return cleaned

    @field_validator("system_instruction")
    @classmethod
    def validate_system_instruction(cls, value: str | None) -> str | None:
        """Normalize optional custom system instructions."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ToolExecutionStep(BaseModel):
    """Structured audit trace for a single tool execution inside an agent run."""

    tool_name: str
    call_id: str
    arguments: dict[str, Any]
    output: str
    status: str
    duration_ms: float


class AgentRunResponse(BaseModel):
    """Structured response returned by POST /api/v1/agent/run."""

    conversation_id: str
    message: str
    model: str
    status: str
    iterations: int
    tools_used: list[ToolExecutionStep]
    usage: TokenUsage
    pending_approval: dict[str, Any] | None = None
    created_at: datetime

