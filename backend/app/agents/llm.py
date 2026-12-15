"""LangChain ChatGoogleGenerativeAI factory wired to NEXUS AI settings."""

from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.services.gemini_service import is_gemini_configured


def build_agent_llm(
    settings: Settings,
    *,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> Any:
    """Create a configured ChatGoogleGenerativeAI instance from environment settings."""
    if not is_gemini_configured(settings):
        raise ServiceUnavailableError(
            "Gemini AI service is not configured. Set GEMINI_API_KEY in backend/.env."
        )

    api_key = settings.GEMINI_API_KEY.get_secret_value().strip()  # type: ignore[union-attr]
    resolved_temp = temperature if temperature is not None else settings.GEMINI_TEMPERATURE
    resolved_max_tokens = (
        max_output_tokens
        if max_output_tokens is not None
        else settings.GEMINI_MAX_OUTPUT_TOKENS
    )

    return ChatGoogleGenerativeAI(
        model=settings.GEMINI_MODEL,
        google_api_key=api_key,
        temperature=resolved_temp,
        max_output_tokens=resolved_max_tokens,
        timeout=settings.GEMINI_TIMEOUT_SECONDS,
    )

