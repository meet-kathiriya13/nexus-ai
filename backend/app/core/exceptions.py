"""Custom application exceptions and centralized FastAPI error handlers."""

from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger, get_request_id

logger = get_logger(__name__)


class NexusAIError(Exception):
    """Base exception for all controlled domain and infrastructure errors in NEXUS AI."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "internal_error",
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details
        self.headers = headers


class BadRequestError(NexusAIError):
    """Raised when an incoming request violates domain rules."""

    def __init__(self, message: str = "Bad request", details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="bad_request",
            details=details,
        )


class UnauthorizedError(NexusAIError):
    """Raised when authentication fails or credentials are missing/invalid."""

    def __init__(
        self,
        message: str = "Could not validate credentials.",
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="unauthorized",
            details=details,
            headers={"WWW-Authenticate": "Bearer"},
        )


class ForbiddenError(NexusAIError):
    """Raised when an authenticated user lacks permission for an action."""

    def __init__(self, message: str = "Insufficient permissions", details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="forbidden",
            details=details,
        )


class NotFoundError(NexusAIError):
    """Raised when a requested resource cannot be located."""

    def __init__(self, message: str = "Resource not found", details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="not_found",
            details=details,
        )


class ConflictError(NexusAIError):
    """Raised when an operation conflicts with existing state (e.g. duplicate email)."""

    def __init__(self, message: str = "Resource already exists", details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_409_CONFLICT,
            error_code="conflict",
            details=details,
        )


class ConfigurationError(NexusAIError):
    """Raised when required environment configuration is missing or invalid."""

    def __init__(self, message: str = "Invalid server configuration", details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="configuration_error",
            details=details,
        )


class ServiceUnavailableError(NexusAIError):
    """Raised when a required external integration is unconfigured or unavailable."""

    def __init__(self, message: str = "Service unavailable", details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="service_unavailable",
            details=details,
        )


class AIProviderError(NexusAIError):
    """Raised when an upstream AI provider returns an error response."""

    def __init__(self, message: str = "AI provider request failed.", details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            error_code="ai_provider_error",
            details=details,
        )


class AITimeoutError(NexusAIError):
    """Raised when an upstream AI provider call exceeds its configured timeout."""

    def __init__(self, message: str = "AI request timed out.", details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            error_code="ai_timeout",
            details=details,
        )


class RateLimitError(NexusAIError):
    """Raised when incoming requests exceed configured rate or brute-force limits."""

    def __init__(
        self,
        message: str = "Too many requests. Please try again later.",
        *,
        retry_after: int = 1,
        details: Any = None,
    ) -> None:
        safe_retry_after = max(1, int(retry_after))
        super().__init__(
            message,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            error_code="rate_limit_exceeded",
            details=details,
            headers={"Retry-After": str(safe_retry_after)},
        )


class PayloadTooLargeError(NexusAIError):
    """Raised when an incoming request payload exceeds the configured size limit."""

    def __init__(
        self,
        message: str = "Request body exceeds maximum allowed size.",
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            error_code="payload_too_large",
            details=details,
        )


def _strip_input_fields(value: Any) -> Any:
    """Recursively remove raw submitted 'input' values from validation structures."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if key == "input":
                continue
            if isinstance(item, Exception):
                cleaned[key] = str(item)
            else:
                cleaned[key] = _strip_input_fields(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_strip_input_fields(item) for item in value]
    if isinstance(value, Exception):
        return str(value)
    return value


def sanitize_validation_errors(errors: Sequence[Any]) -> list[dict[str, Any]]:
    """Return Pydantic validation error details with all raw submitted input values removed."""
    sanitized: list[dict[str, Any]] = []
    for item in errors:
        cleaned = _strip_input_fields(item)
        if isinstance(cleaned, dict):
            sanitized.append(cleaned)
        else:
            sanitized.append({"msg": str(cleaned)})
    return jsonable_encoder(sanitized)  # type: ignore[no-any-return]


def _build_error_body(
    *,
    code: str,
    message: str,
    details: Any = None,
) -> dict[str, Any]:
    """Construct a consistent JSON error envelope."""
    error_payload: dict[str, Any] = {
        "code": code,
        "message": message,
        "request_id": get_request_id(),
    }
    if details is not None:
        error_payload["details"] = details
    return {"error": error_payload}


def register_exception_handlers(app: FastAPI, *, debug: bool = False) -> None:
    """Attach global exception handlers to the FastAPI application."""

    @app.exception_handler(NexusAIError)
    async def handle_nexus_error(request: Request, exc: NexusAIError) -> JSONResponse:
        logger.warning(
            "Handled application error",
            extra={
                "error_code": exc.error_code,
                "status_code": exc.status_code,
                "path": request.url.path,
            },
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_error_body(
                code=exc.error_code,
                message=exc.message,
                details=exc.details,
            ),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.info(
            "Request validation failed",
            extra={"path": request.url.path, "error_count": len(exc.errors())},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=_build_error_body(
                code="validation_error",
                message="Request validation failed.",
                details=sanitize_validation_errors(exc.errors()),
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_build_error_body(
                code=f"http_{exc.status_code}",
                message=str(exc.detail),
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled server exception",
            extra={"path": request.url.path, "method": request.method},
        )
        details = str(exc) if debug else None
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_build_error_body(
                code="internal_server_error",
                message="An unexpected internal error occurred.",
                details=details,
            ),
        )

