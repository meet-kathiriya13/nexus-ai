"""AI chat, SSE streaming, and AI health endpoints."""

from collections.abc import AsyncIterator
import contextlib

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import StreamingResponse

from app.api.deps import get_chat_service, get_current_user
from app.core.config import Settings, get_settings
from app.core.rate_limit import (
    AcquiredLease,
    RateLimiterBackend,
    RateLimitReservation,
    acquire_sse_stream_lease,
    get_rate_limiter,
    reserve_chat_quotas,
)
from app.models.user import User
from app.schemas.ai import AIHealthResponse, ChatRequest, ChatResponse
from app.services.chat_service import ChatService

router = APIRouter(tags=["AI"])

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


async def _wrap_leased_stream(
    iterator: AsyncIterator[str],
    lease: AcquiredLease,
    gemini_reservation: RateLimitReservation | None = None,
) -> AsyncIterator[str]:
    """Guarantee inner stream closure, unstarted reservation refund, and SSE lease release."""
    try:
        async for frame in iterator:
            yield frame
    finally:
        with contextlib.suppress(Exception):
            aclose = getattr(iterator, "aclose", None)
            if callable(aclose):
                await aclose()
        if gemini_reservation is not None:
            await gemini_reservation.refund_async()
        await lease.release_async()


async def _open_leased_chat_stream(
    *,
    payload: ChatRequest,
    request: Request,
    current_user: User,
    chat_service: ChatService,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> StreamingResponse:
    """Validate readiness, acquire SSE lease, atomically reserve quotas, and open stream."""
    chat_service.ensure_streaming_ready()
    uid = str(current_user.id)
    lease = await acquire_sse_stream_lease(
        user_id=uid,
        limiter=limiter,
        settings=settings,
    )
    user_reservation: RateLimitReservation | None = None
    gemini_reservation: RateLimitReservation | None = None
    try:
        user_reservation, gemini_reservation = await reserve_chat_quotas(
            user_id=uid,
            limiter=limiter,
            settings=settings,
        )
        iterator = chat_service.stream_message(
            user_id=current_user.id,
            request=payload,
            is_disconnected=request.is_disconnected,
            gemini_reservation=gemini_reservation,
        )
    except BaseException:
        if gemini_reservation is not None:
            await gemini_reservation.refund_async()
        if user_reservation is not None:
            await user_reservation.refund_async()
        await lease.release_async()
        raise
    return StreamingResponse(
        _wrap_leased_stream(iterator, lease, gemini_reservation),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.get(
    "/ai/health",
    response_model=AIHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Check Gemini AI readiness",
)
async def ai_health(
    chat_service: ChatService = Depends(get_chat_service),
) -> AIHealthResponse:
    """Return AI provider configuration status and active model name without exposing secrets."""
    return chat_service.get_ai_health()


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a chat message to Gemini (supports JSON or SSE stream)",
    responses={
        200: {
            "description": "Structured AI reply (JSON) or SSE event stream when `stream=true`.",
            "content": {
                "application/json": {},
                "text/event-stream": {},
            },
        }
    },
)
async def chat(
    payload: ChatRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    chat_service: ChatService = Depends(get_chat_service),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> ChatResponse | StreamingResponse:
    """Process an authenticated user prompt via Gemini, returning JSON or SSE stream."""
    if payload.stream:
        return await _open_leased_chat_stream(
            payload=payload,
            request=request,
            current_user=current_user,
            chat_service=chat_service,
            limiter=limiter,
            settings=settings,
        )

    _, gemini_reservation = await reserve_chat_quotas(
        user_id=str(current_user.id),
        limiter=limiter,
        settings=settings,
    )
    try:
        return await chat_service.send_message(
            user_id=current_user.id,
            request=payload,
            gemini_reservation=gemini_reservation,
        )
    except BaseException:
        await gemini_reservation.refund_async()
        raise


@router.post(
    "/chat/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream a chat response from Gemini using Server-Sent Events (SSE)",
    responses={
        200: {
            "description": "Real-time Server-Sent Events stream (`start`, `chunk`, `done`, `error`).",
            "content": {"text/event-stream": {}},
        }
    },
)
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    chat_service: ChatService = Depends(get_chat_service),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    """Stream an authenticated user prompt via Gemini using SSE."""
    return await _open_leased_chat_stream(
        payload=payload,
        request=request,
        current_user=current_user,
        chat_service=chat_service,
        limiter=limiter,
        settings=settings,
    )

