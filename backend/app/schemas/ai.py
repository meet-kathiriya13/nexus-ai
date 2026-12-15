"""Pydantic schemas for Gemini AI chat, streaming, token usage, and AI health."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ChatRole = Literal["user", "assistant"]


class ChatMessage(BaseModel):
    """Single message turn in a conversation history."""

    role: ChatRole
    content: str = Field(min_length=1, max_length=16000)

    @field_validator("content")
    @classmethod
    def validate_non_empty_content(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank messages."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message content must not be empty.")
        return cleaned


class TokenUsage(BaseModel):
    """Token accounting metadata distinguishing unavailable metadata from zero usage."""

    available: bool = Field(
        description="True when the provider returned usage metadata; False when unavailable."
    )
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    model: str


class ChatRequest(BaseModel):
    """Request payload for sending a prompt to the AI chat endpoint."""

    message: str = Field(min_length=1, max_length=16000)
    conversation_id: str | None = Field(default=None, max_length=128)
    history: list[ChatMessage] = Field(default_factory=list, max_length=50)
    system_instruction: str | None = Field(default=None, max_length=4000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, ge=1, le=65536)
    stream: bool = Field(default=False)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        """Trim surrounding whitespace and reject empty prompts."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message must not be empty.")
        return cleaned

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str | None) -> str | None:
        """Normalize conversation ID and reject whitespace-only strings."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("conversation_id must not be blank when provided.")
        return cleaned

    @field_validator("system_instruction")
    @classmethod
    def validate_system_instruction(cls, value: str | None) -> str | None:
        """Normalize optional system instruction."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ChatResponse(BaseModel):
    """Structured non-streaming response from the AI chat endpoint."""

    conversation_id: str
    message: str
    model: str
    usage: TokenUsage
    created_at: datetime


class AIHealthResponse(BaseModel):
    """Health and readiness status for the Gemini AI subsystem (never exposes keys)."""

    status: Literal["ready", "unconfigured"]
    provider: str = "google-genai"
    model: str
    api_key_configured: bool
    streaming_supported: bool = True
    timestamp: datetime

