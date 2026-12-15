"""Shared Pydantic schemas for root, health, versioning, and error responses."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    """Response payload for the service root endpoint."""

    name: str
    version: str
    environment: str
    status: str = "operational"
    api_v1_prefix: str
    docs_url: str | None = None


class HealthResponse(BaseModel):
    """Response payload for liveness health checks."""

    status: str = Field(default="healthy")
    service: str
    version: str
    environment: str
    timestamp: datetime


class ReadinessDependencyStatus(BaseModel):
    """Sanitized status of a single critical runtime dependency."""

    status: Literal["ready", "unavailable", "skipped"]


class ReadinessResponse(BaseModel):
    """Response payload for dependency-verified readiness probes."""

    status: Literal["ready", "not_ready"]
    service: str
    version: str
    environment: str
    timestamp: datetime
    checks: dict[str, ReadinessDependencyStatus]


class ApiV1IndexResponse(BaseModel):
    """Discovery payload for API v1."""

    api_version: str = "v1"
    service: str
    status: str = "operational"
    health_endpoint: str


class ErrorDetail(BaseModel):
    """Structured error payload returned by global exception handlers."""

    code: str
    message: str
    request_id: str | None = None
    details: Any = None


class ErrorResponse(BaseModel):
    """Top-level error envelope."""

    error: ErrorDetail

