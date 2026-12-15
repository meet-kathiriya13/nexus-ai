"""Pure ASGI edge security middlewares: security headers, request context, and body size limits."""

import time
import uuid

from fastapi import status
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import Settings
from app.core.exceptions import _build_error_body
from app.core.logging import get_logger, request_id_ctx_var


class _BodyTooLargeSignal(BaseException):
    """Internal control-flow signal raised during chunked body reads before FastAPI catches Exception."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__("payload_too_large")
        self.max_bytes = max_bytes

logger = get_logger(__name__)


def _normalize_media_type(content_type: str) -> str:
    """Extract lowercase media type without parameters (e.g. '; boundary=...') cleanly."""
    return content_type.split(";", 1)[0].strip().lower()


class SecurityAndRequestContextMiddleware:
    """Outermost ASGI middleware attaching request IDs, timing logs, and HTTP security headers."""

    def __init__(self, app: ASGIApp, *, settings: Settings) -> None:
        self._app = app
        self._settings = settings
        self._auth_prefix = f"{settings.API_V1_PREFIX}/auth/"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        req_headers = Headers(scope=scope)
        incoming_id = req_headers.get("x-request-id", "").strip()
        request_id = incoming_id[:64] if incoming_id else str(uuid.uuid4())
        path = str(scope.get("path", ""))
        has_authorization = bool(req_headers.get("authorization", "").strip())
        is_sensitive_cache = has_authorization or path.startswith(self._auth_prefix)

        token = request_id_ctx_var.set(request_id)
        started_at = time.perf_counter()
        status_code = 500

        async def send_with_security_headers(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 500))
                resp_headers = MutableHeaders(scope=message)
                resp_headers["X-Request-ID"] = request_id
                resp_headers["X-Content-Type-Options"] = "nosniff"
                resp_headers["X-Frame-Options"] = "DENY"
                resp_headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
                if is_sensitive_cache and "cache-control" not in resp_headers:
                    resp_headers["Cache-Control"] = "no-store"
                if self._settings.ENABLE_HSTS:
                    resp_headers["Strict-Transport-Security"] = (
                        f"max-age={self._settings.HSTS_MAX_AGE_SECONDS}"
                    )
            await send(message)

        try:
            await self._app(scope, receive, send_with_security_headers)
        finally:
            duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
            request_id_ctx_var.reset(token)
            logger.info(
                "HTTP request completed",
                extra={
                    "request_id": request_id,
                    "method": scope.get("method", ""),
                    "path": path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )


class MaxJsonBodySizeMiddleware:
    """Enforce a streaming size cap on non-multipart request bodies without buffering everything first."""

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self._app = app
        self._max_bytes = max(1, int(max_bytes))

    def _error_response(self, *, status_code: int, code: str, message: str) -> JSONResponse:
        return JSONResponse(
            status_code=status_code,
            content=_build_error_body(code=code, message=message),
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        req_headers = Headers(scope=scope)
        media_type = _normalize_media_type(req_headers.get("content-type", ""))
        if media_type == "multipart/form-data":
            await self._app(scope, receive, send)
            return

        content_length_values = req_headers.getlist("content-length")
        if content_length_values:
            parsed_lengths: set[int] = set()
            for raw_val in content_length_values:
                stripped = raw_val.strip()
                if not stripped.isdigit():
                    resp = self._error_response(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        code="bad_request",
                        message="Invalid Content-Length header.",
                    )
                    await resp(scope, receive, send)
                    return
                parsed_lengths.add(int(stripped))
            if len(parsed_lengths) != 1:
                resp = self._error_response(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    code="bad_request",
                    message="Conflicting Content-Length headers.",
                )
                await resp(scope, receive, send)
                return
            declared_length = next(iter(parsed_lengths))
            if declared_length > self._max_bytes:
                resp = self._error_response(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    code="payload_too_large",
                    message=(
                        f"Request body exceeds the maximum allowed limit of "
                        f"{self._max_bytes} bytes."
                    ),
                )
                await resp(scope, receive, send)
                return

        total_bytes = 0
        response_started = False

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        async def limited_receive() -> Message:
            nonlocal total_bytes
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                total_bytes += len(chunk)
                if total_bytes > self._max_bytes:
                    raise _BodyTooLargeSignal(self._max_bytes)
            return message

        try:
            await self._app(scope, limited_receive, guarded_send)
        except _BodyTooLargeSignal as exc:
            if response_started:
                logger.warning(
                    "Oversized request detected after response started",
                    extra={"path": scope.get("path", "")},
                )
                return
            resp = self._error_response(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                code="payload_too_large",
                message=(
                    f"Request body exceeds the maximum allowed limit of "
                    f"{exc.max_bytes} bytes."
                ),
            )
            await resp(scope, receive, send)
