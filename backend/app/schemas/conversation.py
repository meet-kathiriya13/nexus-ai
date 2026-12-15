"""Pydantic schemas for persistent user-owned conversations and paginated history."""

from datetime import datetime
from typing import Any
import uuid

from pydantic import BaseModel, Field, field_validator


class ConversationCreateRequest(BaseModel):
    """Request payload for creating a persistent conversation."""

    title: str | None = Field(default=None, max_length=255)
    external_key: str | None = Field(default=None, max_length=128)

    @field_validator("title", "external_key")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ConversationSummaryResponse(BaseModel):
    """Summary metadata for a persistent conversation."""

    id: uuid.UUID
    external_key: str | None = None
    title: str
    summary: str | None = None
    status: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """Paginated list of user-owned conversations."""

    conversations: list[ConversationSummaryResponse]
    total: int
    limit: int
    offset: int


class ConversationMessageResponse(BaseModel):
    """Individual message persisted in a conversation."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    role: str
    content: str
    model: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    usage: dict[str, Any] | None = None
    sequence_number: int
    created_at: datetime


class ConversationDetailResponse(BaseModel):
    """Conversation metadata along with paginated messages."""

    conversation: ConversationSummaryResponse
    messages: list[ConversationMessageResponse]
    total_messages: int
    limit: int
    offset: int


class ConversationDeleteResponse(BaseModel):
    """Confirmation returned after deleting a conversation."""

    conversation_id: uuid.UUID
    status: str
