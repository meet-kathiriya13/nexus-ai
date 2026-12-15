"""Google Gemini Embeddings service via `google-genai` with retry and error containment."""

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import httpx

from app.core.config import Settings
from app.core.exceptions import (
    AIProviderError,
    AITimeoutError,
    BadRequestError,
    RateLimitError,
    ServiceUnavailableError,
)
from app.core.logging import get_logger
from app.core.rate_limit import RateLimiterBackend, consume_global_gemini_quota
from app.services.gemini_service import is_gemini_configured

logger = get_logger(__name__)

_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


class GeminiEmbeddingService:
    """Async embedding generator using Google's official `google-genai` SDK."""

    def __init__(
        self,
        settings: Settings,
        client_factory: Callable[[str], Any] | None = None,
        max_retries: int = 2,
        retry_base_delay: float = 0.4,
        rate_limiter_provider: Callable[[], RateLimiterBackend | None] | None = None,
    ) -> None:
        self._settings = settings
        self._client_factory = client_factory or (lambda api_key: genai.Client(api_key=api_key))
        self._client: Any | None = None
        self._max_retries = max(0, max_retries)
        self._retry_base_delay = max(0.05, retry_base_delay)
        self._rate_limiter_provider = rate_limiter_provider

    @property
    def model_name(self) -> str:
        """Return configured Gemini embedding model name."""
        return self._settings.GEMINI_EMBEDDING_MODEL

    def is_configured(self) -> bool:
        """Return True when non-placeholder Gemini credentials are configured."""
        return is_gemini_configured(self._settings)

    def _get_client(self) -> Any:
        if not self.is_configured():
            raise ServiceUnavailableError(
                "Gemini AI service is not configured. Set GEMINI_API_KEY in backend/.env."
            )
        if self._client is None:
            api_key = self._settings.GEMINI_API_KEY.get_secret_value().strip()  # type: ignore[union-attr]
            self._client = self._client_factory(api_key)
        return self._client

    async def _embed_with_retry(
        self,
        *,
        contents: list[str] | str,
        task_type: str,
    ) -> list[list[float]]:
        """Call Gemini `embed_content` with bounded retries on transient errors."""
        client = self._get_client()
        if self._rate_limiter_provider is not None:
            await consume_global_gemini_quota(self._rate_limiter_provider(), self._settings)
        config = genai_types.EmbedContentConfig(task_type=task_type)
        attempt = 0

        while True:
            try:
                response = await asyncio.wait_for(
                    client.aio.models.embed_content(
                        model=self.model_name,
                        contents=contents,
                        config=config,
                    ),
                    timeout=self._settings.GEMINI_TIMEOUT_SECONDS,
                )
                raw_embeddings = getattr(response, "embeddings", None) or []
                vectors: list[list[float]] = []
                for item in raw_embeddings:
                    values = getattr(item, "values", None)
                    if not values:
                        raise AIProviderError("Embedding provider returned an empty vector.")
                    vectors.append([float(v) for v in values])
                if not vectors:
                    raise AIProviderError("Embedding provider returned no vectors.")
                return vectors
            except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException) as exc:
                if attempt < self._max_retries:
                    attempt += 1
                    await asyncio.sleep(self._retry_base_delay * attempt)
                    continue
                logger.warning(
                    "Gemini embedding request timed out",
                    extra={"model": self.model_name},
                )
                raise AITimeoutError("Embedding generation timed out. Please try again.") from exc
            except genai_errors.APIError as exc:
                status_code = getattr(exc, "code", None)
                if status_code in _TRANSIENT_STATUS_CODES and attempt < self._max_retries:
                    attempt += 1
                    await asyncio.sleep(self._retry_base_delay * attempt)
                    continue
                logger.error(
                    "Gemini embedding API error",
                    extra={"model": self.model_name, "status_code": status_code},
                )
                raise AIProviderError("Embedding provider could not process the request.") from exc
            except (RateLimitError, AIProviderError, AITimeoutError, ServiceUnavailableError):
                raise
            except Exception as exc:
                logger.exception(
                    "Unexpected Gemini embedding failure",
                    extra={"model": self.model_name},
                )
                raise AIProviderError("Embedding provider could not process the request.") from exc

    async def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Generate retrieval document embeddings in bounded batches."""
        cleaned = [t.strip() for t in texts if t and t.strip()]
        if not cleaned:
            raise BadRequestError("No non-empty text chunks provided for embedding.")

        all_vectors: list[list[float]] = []
        for idx in range(0, len(cleaned), batch_size):
            batch = cleaned[idx : idx + batch_size]
            batch_vectors = await self._embed_with_retry(
                contents=batch,
                task_type="RETRIEVAL_DOCUMENT",
            )
            if len(batch_vectors) != len(batch):
                raise AIProviderError("Embedding count mismatch returned by provider.")
            all_vectors.extend(batch_vectors)

        return all_vectors

    async def embed_query(self, query: str) -> list[float]:
        """Generate a single retrieval query embedding."""
        cleaned = query.strip()
        if not cleaned:
            raise BadRequestError("Search query must not be empty.")
        vectors = await self._embed_with_retry(
            contents=cleaned,
            task_type="RETRIEVAL_QUERY",
        )
        return vectors[0]

