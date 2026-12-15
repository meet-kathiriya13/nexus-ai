"""Pydantic request and response schemas for authentication endpoints."""

from datetime import datetime
import re
import uuid

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

_UPPERCASE_RE = re.compile(r"[A-Z]")
_LOWERCASE_RE = re.compile(r"[a-z]")
_DIGIT_RE = re.compile(r"\d")


class UserRegisterRequest(BaseModel):
    """Payload for registering a new user account."""

    email: EmailStr
    full_name: str = Field(min_length=2, max_length=255)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        """Normalize email address to lowercase trimmed form."""
        return str(value).strip().lower()

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value: str) -> str:
        """Trim full name and ensure non-empty content."""
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Full name must contain at least 2 non-whitespace characters.")
        return cleaned

    @field_validator("password")
    @classmethod
    def validate_password_strength(cls, value: str) -> str:
        """Enforce baseline enterprise password complexity."""
        if any(ch.isspace() for ch in value):
            raise ValueError("Password must not contain whitespace characters.")
        if not _UPPERCASE_RE.search(value):
            raise ValueError("Password must include at least one uppercase letter.")
        if not _LOWERCASE_RE.search(value):
            raise ValueError("Password must include at least one lowercase letter.")
        if not _DIGIT_RE.search(value):
            raise ValueError("Password must include at least one digit.")
        return value


class UserLoginRequest(BaseModel):
    """Payload for user email/password login."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        """Normalize email address to lowercase trimmed form."""
        return str(value).strip().lower()


class UserResponse(BaseModel):
    """Public user profile returned by API responses (never exposes hashed_password)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: EmailStr
    full_name: str
    is_active: bool
    created_at: datetime
    updated_at: datetime


class TokenResponse(BaseModel):
    """JWT bearer token response returned after successful authentication."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


class LogoutResponse(BaseModel):
    """Safe confirmation returned after revoking the caller's access token."""

    status: str = "logged_out"
    message: str = "Session terminated successfully."

