"""Pydantic schemas for user-owned durable long-term memory management."""

from datetime import datetime
import uuid

from pydantic import BaseModel, Field, field_validator


class UserMemoryCreateRequest(BaseModel):
    """Request payload for creating or updating a durable user preference/context item."""

    category: str = Field(default="preference", min_length=1, max_length=64)
    memory_key: str = Field(min_length=1, max_length=128)
    content: str = Field(min_length=1, max_length=2000)

    @field_validator("category", "memory_key", "content")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class UserMemoryResponse(BaseModel):
    """Public representation of one durable user memory entry."""

    id: uuid.UUID
    category: str
    memory_key: str
    content: str
    source_conversation_id: uuid.UUID | None = None
    is_approved: bool
    created_at: datetime
    updated_at: datetime


class UserMemoryListResponse(BaseModel):
    """List of durable memories owned by the authenticated user."""

    memories: list[UserMemoryResponse]
    total: int


class UserMemoryDeleteResponse(BaseModel):
    """Confirmation returned after deleting a durable user memory entry."""

    memory_id: uuid.UUID
    status: str
