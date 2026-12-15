"""AI chat orchestration service with user-isolated context and SSE streaming."""

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import threading
import time
import uuid

from app.core.config import Settings
from app.core.exceptions import NexusAIError, ServiceUnavailableError
from app.core.logging import get_logger
from app.core.rate_limit import RateLimitReservation
from app.schemas.ai import (
    AIHealthResponse,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    TokenUsage,
)
from app.services.gemini_service import GeminiService

logger = get_logger(__name__)


def format_sse_event(event: str, payload: dict[str, object]) -> str:
    """Serialize an event name and JSON payload into a Server-Sent Events frame."""
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@dataclass
class _StoredConversation:
    """In-memory conversation window with LRU timestamp and active-request pin counter."""

    messages: list[ChatMessage]
    last_accessed: float
    active_pins: int = 0


class ConversationContextStore:
    """Thread-safe, user-isolated, bounded LRU/TTL in-memory conversation context store.

    Note: This store is strictly process-local for `/api/v1/chat` and `/api/v1/chat/stream`.
    It is bounded by `max_conversations`, `max_messages`, and `ttl_seconds`, and does not persist
    across restarts or share state across multiple ASGI workers (`UVICORN_WORKERS > 1`).
    """

    def __init__(
        self,
        max_messages: int = 20,
        *,
        max_conversations: int = 1000,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_messages = max_messages
        self._max_conversations = max(1, int(max_conversations))
        self._ttl_seconds = max(1.0, float(ttl_seconds))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._sessions: OrderedDict[tuple[str, str], _StoredConversation] = OrderedDict()

    def _prune_expired_locked(self, now: float) -> None:
        expired_keys = [
            key
            for key, entry in self._sessions.items()
            if entry.active_pins == 0 and (now - entry.last_accessed) >= self._ttl_seconds
        ]
        for key in expired_keys:
            del self._sessions[key]

    def _evict_if_full_locked(self, incoming_key: tuple[str, str], now: float) -> None:
        if incoming_key in self._sessions or len(self._sessions) < self._max_conversations:
            return
        self._prune_expired_locked(now)
        if len(self._sessions) < self._max_conversations:
            return
        for old_key, entry in list(self._sessions.items()):
            if entry.active_pins == 0:
                del self._sessions[old_key]
                if len(self._sessions) < self._max_conversations:
                    break

    def active_conversation_count(self) -> int:
        """Return total tracked conversations after pruning unpinned expired entries."""
        with self._lock:
            self._prune_expired_locked(self._clock())
            return len(self._sessions)

    @contextmanager
    def pin_conversation(self, user_id: str, conversation_id: str) -> Iterator[None]:
        """Protect an in-flight conversation from LRU/TTL eviction until the turn finishes."""
        key = (user_id, conversation_id)
        with self._lock:
            now = self._clock()
            entry = self._sessions.get(key)
            if entry is not None:
                entry.active_pins += 1
                entry.last_accessed = now
                self._sessions.move_to_end(key)
            else:
                self._evict_if_full_locked(key, now)
                self._sessions[key] = _StoredConversation(
                    messages=[],
                    last_accessed=now,
                    active_pins=1,
                )
        try:
            yield
        finally:
            with self._lock:
                entry = self._sessions.get(key)
                if entry is not None:
                    entry.active_pins = max(0, entry.active_pins - 1)
                    entry.last_accessed = self._clock()

    def get_history(self, user_id: str, conversation_id: str) -> list[ChatMessage]:
        """Return a copy of stored message turns for the given user and conversation."""
        key = (user_id, conversation_id)
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            entry = self._sessions.get(key)
            if entry is None:
                return []
            entry.last_accessed = now
            self._sessions.move_to_end(key)
            return list(entry.messages)

    def append_turn(
        self,
        *,
        user_id: str,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
        seed_history: list[ChatMessage] | None = None,
    ) -> None:
        """Append a completed user/assistant turn while enforcing bounded conversation count."""
        key = (user_id, conversation_id)
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            self._evict_if_full_locked(key, now)
            entry = self._sessions.get(key)
            existing = (
                list(seed_history)
                if seed_history is not None
                else (list(entry.messages) if entry is not None else [])
            )
            existing.append(ChatMessage(role="user", content=user_message))
            existing.append(ChatMessage(role="assistant", content=assistant_message))
            if len(existing) > self._max_messages:
                existing = existing[-self._max_messages :]
            if entry is not None:
                entry.messages = existing
                entry.last_accessed = now
                self._sessions.move_to_end(key)
            else:
                self._sessions[key] = _StoredConversation(
                    messages=existing,
                    last_accessed=now,
                    active_pins=0,
                )


class ChatService:
    """Application service coordinating chat context, Gemini inference, and SSE streaming."""

    def __init__(
        self,
        *,
        gemini_service: GeminiService,
        context_store: ConversationContextStore,
        settings: Settings,
    ) -> None:
        self._gemini = gemini_service
        self._context_store = context_store
        self._settings = settings

    def get_ai_health(self) -> AIHealthResponse:
        """Return non-sensitive AI provider readiness metadata."""
        configured = self._gemini.is_configured()
        return AIHealthResponse(
            status="ready" if configured else "unconfigured",
            provider="google-genai",
            model=self._gemini.model_name,
            api_key_configured=configured,
            streaming_supported=True,
            timestamp=datetime.now(timezone.utc),
        )

    def _resolve_conversation(
        self,
        *,
        user_id: uuid.UUID,
        request: ChatRequest,
    ) -> tuple[str, list[ChatMessage], bool]:
        """Resolve conversation ID and effective history for the authenticated user."""
        conversation_id = request.conversation_id or str(uuid.uuid4())
        uid = str(user_id)
        if request.history:
            return conversation_id, list(request.history), True
        return conversation_id, self._context_store.get_history(uid, conversation_id), False

    async def send_message(
        self,
        *,
        user_id: uuid.UUID,
        request: ChatRequest,
        gemini_reservation: RateLimitReservation | None = None,
    ) -> ChatResponse:
        """Send a non-streaming message to Gemini and update conversation context."""
        conversation_id, history, explicit_history = self._resolve_conversation(
            user_id=user_id,
            request=request,
        )

        with self._context_store.pin_conversation(str(user_id), conversation_id):
            result = await self._gemini.generate_reply(
                prompt=request.message,
                history=history,
                system_instruction=request.system_instruction,
                temperature=request.temperature,
                max_output_tokens=request.max_output_tokens,
                global_reservation=gemini_reservation,
            )

            self._context_store.append_turn(
                user_id=str(user_id),
                conversation_id=conversation_id,
                user_message=request.message,
                assistant_message=result.text,
                seed_history=history if explicit_history else None,
            )

        logger.info(
            "Completed AI chat turn",
            extra={
                "user_id": str(user_id),
                "conversation_id": conversation_id,
                "model": result.model,
                "usage_available": result.usage.available,
                "total_tokens": result.usage.total_tokens,
            },
        )

        return ChatResponse(
            conversation_id=conversation_id,
            message=result.text,
            model=result.model,
            usage=result.usage,
            created_at=datetime.now(timezone.utc),
        )

    def ensure_streaming_ready(self) -> None:
        """Fail fast before opening an SSE response if Gemini credentials are missing."""
        if not self._gemini.is_configured():
            raise ServiceUnavailableError(
                "Gemini AI service is not configured. Set GEMINI_API_KEY in backend/.env."
            )

    async def stream_message(
        self,
        *,
        user_id: uuid.UUID,
        request: ChatRequest,
        is_disconnected: Callable[[], Awaitable[bool]],
        gemini_reservation: RateLimitReservation | None = None,
    ) -> AsyncIterator[str]:
        """Yield SSE frames for a streaming Gemini response and handle disconnects/errors safely."""
        conversation_id, history, explicit_history = self._resolve_conversation(
            user_id=user_id,
            request=request,
        )
        model_name = self._gemini.model_name
        chunks: list[str] = []
        latest_usage: TokenUsage | None = None

        yield format_sse_event(
            "start",
            {"conversation_id": conversation_id, "model": model_name},
        )

        try:
            with self._context_store.pin_conversation(str(user_id), conversation_id):
                chunk_index = 0
                async for chunk in self._gemini.stream_reply(
                    prompt=request.message,
                    history=history,
                    system_instruction=request.system_instruction,
                    temperature=request.temperature,
                    max_output_tokens=request.max_output_tokens,
                    global_reservation=gemini_reservation,
                ):
                    if await is_disconnected():
                        logger.info(
                            "Client disconnected during AI stream",
                            extra={"user_id": str(user_id), "conversation_id": conversation_id},
                        )
                        return

                    if chunk.usage is not None:
                        latest_usage = chunk.usage

                    if chunk.delta:
                        chunks.append(chunk.delta)
                        yield format_sse_event(
                            "chunk",
                            {"delta": chunk.delta, "index": chunk_index},
                        )
                        chunk_index += 1

                if await is_disconnected():
                    logger.info(
                        "Client disconnected before AI stream completion",
                        extra={"user_id": str(user_id), "conversation_id": conversation_id},
                    )
                    return

                full_text = "".join(chunks).strip()
                final_usage = latest_usage or TokenUsage(
                    available=False,
                    input_tokens=None,
                    output_tokens=None,
                    total_tokens=None,
                    model=model_name,
                )

                self._context_store.append_turn(
                    user_id=str(user_id),
                    conversation_id=conversation_id,
                    user_message=request.message,
                    assistant_message=full_text,
                    seed_history=history if explicit_history else None,
                )

                logger.info(
                    "Completed AI streaming turn",
                    extra={
                        "user_id": str(user_id),
                        "conversation_id": conversation_id,
                        "model": model_name,
                        "usage_available": final_usage.available,
                        "total_tokens": final_usage.total_tokens,
                    },
                )

                yield format_sse_event(
                    "done",
                    {
                        "conversation_id": conversation_id,
                        "message": full_text,
                        "model": model_name,
                        "usage": final_usage.model_dump(),
                    },
                )
        except asyncio.CancelledError:
            logger.info(
                "AI SSE generator cancelled by client disconnect",
                extra={"user_id": str(user_id), "conversation_id": conversation_id},
            )
            return
        except NexusAIError as exc:
            yield format_sse_event(
                "error",
                {"code": exc.error_code, "message": exc.message},
            )
        except Exception:
            logger.exception(
                "Unexpected error inside AI SSE stream",
                extra={"user_id": str(user_id), "conversation_id": conversation_id},
            )
            yield format_sse_event(
                "error",
                {
                    "code": "ai_stream_error",
                    "message": "An error occurred while streaming the AI response.",
                },
            )

