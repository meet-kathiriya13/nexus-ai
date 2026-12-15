"""Reusable asynchronous Google Gemini SDK integration via `google-genai`."""

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import httpx

from app.core.config import Settings
from app.core.exceptions import AIProviderError, AITimeoutError, RateLimitError, ServiceUnavailableError
from app.core.logging import get_logger
from app.core.rate_limit import (
    RateLimiterBackend,
    RateLimitReservation,
    consume_global_gemini_quota,
)
from app.schemas.ai import ChatMessage, TokenUsage

logger = get_logger(__name__)

_PLACEHOLDER_PREFIXES = ("CHANGE_ME", "YOUR_", "<")


@dataclass(frozen=True)
class GeminiGenerateResult:
    """Normalized non-streaming result returned by GeminiService."""

    text: str
    model: str
    usage: TokenUsage


@dataclass(frozen=True)
class GeminiStreamChunk:
    """Normalized incremental chunk emitted during Gemini streaming."""

    delta: str
    model: str
    usage: TokenUsage | None = None


def is_gemini_configured(settings: Settings) -> bool:
    """Return True when a non-placeholder GEMINI_API_KEY is present in settings."""
    if settings.GEMINI_API_KEY is None:
        return False
    raw = settings.GEMINI_API_KEY.get_secret_value().strip()
    if not raw:
        return False
    return not raw.upper().startswith(_PLACEHOLDER_PREFIXES)


def extract_token_usage(usage_metadata: Any, *, model: str) -> TokenUsage:
    """Convert Gemini usage metadata into TokenUsage, distinguishing None from zero."""
    if usage_metadata is None:
        return TokenUsage(
            available=False,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            model=model,
        )

    input_tokens = getattr(usage_metadata, "prompt_token_count", None)
    output_tokens = getattr(usage_metadata, "candidates_token_count", None)
    total_tokens = getattr(usage_metadata, "total_token_count", None)

    has_any_metric = any(
        metric is not None for metric in (input_tokens, output_tokens, total_tokens)
    )
    return TokenUsage(
        available=has_any_metric,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        model=model,
    )


class GeminiService:
    """Async wrapper around the official `google-genai` SDK isolated from web/DB concerns."""

    def __init__(
        self,
        settings: Settings,
        client_factory: Callable[[str], Any] | None = None,
        rate_limiter_provider: Callable[[], RateLimiterBackend | None] | None = None,
    ) -> None:
        self._settings = settings
        self._client_factory = client_factory or (lambda api_key: genai.Client(api_key=api_key))
        self._rate_limiter_provider = rate_limiter_provider
        self._client: Any | None = None

    @property
    def model_name(self) -> str:
        """Return the configured Gemini model identifier."""
        return self._settings.GEMINI_MODEL

    def is_configured(self) -> bool:
        """Return whether Gemini credentials are configured."""
        return is_gemini_configured(self._settings)

    def _get_client(self) -> Any:
        """Lazily construct and validate the `google-genai` client without logging secrets."""
        if not self.is_configured():
            raise ServiceUnavailableError(
                "Gemini AI service is not configured. Set GEMINI_API_KEY in backend/.env."
            )
        if self._client is None:
            api_key = self._settings.GEMINI_API_KEY.get_secret_value().strip()  # type: ignore[union-attr]
            self._client = self._client_factory(api_key)
        return self._client

    @staticmethod
    def _build_contents(
        *,
        history: Sequence[ChatMessage],
        prompt: str,
    ) -> list[genai_types.Content]:
        """Translate normalized chat history and current prompt into Gemini Content objects."""
        contents: list[genai_types.Content] = []
        for turn in history:
            sdk_role = "model" if turn.role == "assistant" else "user"
            contents.append(
                genai_types.Content(
                    role=sdk_role,
                    parts=[genai_types.Part.from_text(text=turn.content)],
                )
            )
        contents.append(
            genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=prompt)],
            )
        )
        return contents

    def _build_config(
        self,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> genai_types.GenerateContentConfig:
        """Build GenerateContentConfig from request overrides and application defaults."""
        resolved_instruction = (
            system_instruction
            if system_instruction is not None
            else self._settings.GEMINI_SYSTEM_INSTRUCTION
        )
        resolved_temp = (
            temperature if temperature is not None else self._settings.GEMINI_TEMPERATURE
        )
        requested_max_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else self._settings.GEMINI_MAX_OUTPUT_TOKENS
        )
        # Never permit client input to exceed the server-configured output token ceiling.
        resolved_max_tokens = min(
            max(1, int(requested_max_tokens)),
            self._settings.GEMINI_MAX_OUTPUT_TOKENS,
        )
        timeout_ms = max(int(self._settings.GEMINI_TIMEOUT_SECONDS * 1000), 1000)

        return genai_types.GenerateContentConfig(
            system_instruction=resolved_instruction,
            temperature=resolved_temp,
            max_output_tokens=resolved_max_tokens,
            http_options=genai_types.HttpOptions(timeout=timeout_ms),
        )

    async def generate_reply(
        self,
        *,
        prompt: str,
        history: Sequence[ChatMessage] = (),
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        model: str | None = None,
        global_reservation: RateLimitReservation | None = None,
    ) -> GeminiGenerateResult:
        """Send an asynchronous non-streaming prompt to Gemini and return structured output."""
        client = self._get_client()
        if global_reservation is not None and global_reservation.consume_once():
            pass
        elif self._rate_limiter_provider is not None:
            await consume_global_gemini_quota(self._rate_limiter_provider(), self._settings)
        target_model = model or self.model_name
        contents = self._build_contents(history=history, prompt=prompt)
        config = self._build_config(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=target_model,
                    contents=contents,
                    config=config,
                ),
                timeout=self._settings.GEMINI_TIMEOUT_SECONDS,
            )
        except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException) as exc:
            logger.warning(
                "Gemini request timed out",
                extra={"model": target_model, "timeout_seconds": self._settings.GEMINI_TIMEOUT_SECONDS},
            )
            raise AITimeoutError("The AI model request timed out. Please try again.") from exc
        except genai_errors.APIError as exc:
            logger.error(
                "Gemini API returned an error",
                extra={"model": target_model, "status_code": getattr(exc, "code", None)},
            )
            raise AIProviderError("The AI provider could not complete the request.") from exc
        except (RateLimitError, AIProviderError, AITimeoutError, ServiceUnavailableError):
            raise
        except Exception as exc:
            logger.exception("Unexpected Gemini client failure", extra={"model": target_model})
            raise AIProviderError("The AI provider could not complete the request.") from exc

        text = (getattr(response, "text", None) or "").strip()
        usage = extract_token_usage(
            getattr(response, "usage_metadata", None),
            model=target_model,
        )
        return GeminiGenerateResult(text=text, model=target_model, usage=usage)

    async def stream_reply(
        self,
        *,
        prompt: str,
        history: Sequence[ChatMessage] = (),
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        model: str | None = None,
        global_reservation: RateLimitReservation | None = None,
    ) -> AsyncIterator[GeminiStreamChunk]:
        """Stream incremental text chunks from Gemini asynchronously."""
        client = self._get_client()
        if global_reservation is not None and global_reservation.consume_once():
            pass
        elif self._rate_limiter_provider is not None:
            await consume_global_gemini_quota(self._rate_limiter_provider(), self._settings)
        target_model = model or self.model_name
        contents = self._build_contents(history=history, prompt=prompt)
        config = self._build_config(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        try:
            stream = await asyncio.wait_for(
                client.aio.models.generate_content_stream(
                    model=target_model,
                    contents=contents,
                    config=config,
                ),
                timeout=self._settings.GEMINI_TIMEOUT_SECONDS,
            )
            async for chunk in stream:
                delta = getattr(chunk, "text", None) or ""
                usage_meta = getattr(chunk, "usage_metadata", None)
                usage = (
                    extract_token_usage(usage_meta, model=target_model)
                    if usage_meta is not None
                    else None
                )
                if delta or usage is not None:
                    yield GeminiStreamChunk(delta=delta, model=target_model, usage=usage)
        except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException) as exc:
            logger.warning(
                "Gemini streaming request timed out",
                extra={"model": target_model, "timeout_seconds": self._settings.GEMINI_TIMEOUT_SECONDS},
            )
            raise AITimeoutError("The AI model stream timed out. Please try again.") from exc
        except genai_errors.APIError as exc:
            logger.error(
                "Gemini streaming API returned an error",
                extra={"model": target_model, "status_code": getattr(exc, "code", None)},
            )
            raise AIProviderError("The AI provider could not complete the stream.") from exc
        except asyncio.CancelledError:
            logger.info("Gemini stream cancelled", extra={"model": target_model})
            raise
        except RateLimitError:
            raise
        except Exception as exc:
            logger.exception("Unexpected Gemini streaming failure", extra={"model": target_model})
            raise AIProviderError("The AI provider could not complete the stream.") from exc

