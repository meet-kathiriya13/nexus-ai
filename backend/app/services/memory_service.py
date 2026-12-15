"""Service layer for user-owned durable long-term memory with strict secret/PII filtering."""

from datetime import datetime, timezone
import re
import uuid

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import BadRequestError, ConflictError, NotFoundError
from app.models.memory import UserMemory

ALLOWED_MEMORY_CATEGORIES = frozenset(
    {"preference", "project_context", "workflow_preference"}
)

_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key_google", re.compile(r"\bAIza[0-9A-Za-z\-_]{16,}\b")),
    ("api_key_openai", re.compile(r"\bsk-[0-9A-Za-z\-_]{16,}\b")),
    ("token_github", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{20,}\b")),
    ("token_github_pat", re.compile(r"\bgithub_pat_[0-9A-Za-z_]{20,}\b")),
    ("token_jwt", re.compile(r"\beyJ[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_]{10,}\b")),
    ("bearer_header", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)),
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("db_uri_credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^:\s/@]+:[^@\s]+@[^\s]+", re.IGNORECASE)),
    (
        "secret_assignment",
        re.compile(
            r"\b(?:password|passwd|secret|api_key|apikey|access_token|jwt_secret|client_secret)\s*[:=]\s*\S+",
            re.IGNORECASE,
        ),
    ),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("payment_card", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
)


def detect_sensitive_content(text: str) -> str | None:
    """Return a rule name if text appears to contain credentials, secrets, or sensitive PII."""
    for rule_name, pattern in _SENSITIVE_PATTERNS:
        if pattern.search(text):
            return rule_name
    return None


class MemoryService:
    """Manages explicit, user-owned durable preferences and project context."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        settings: Settings,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings

    def upsert_memory(
        self,
        user_id: uuid.UUID,
        *,
        category: str,
        memory_key: str,
        content: str,
        source_conversation_id: uuid.UUID | None = None,
    ) -> UserMemory:
        """Create or update a user-owned durable memory after validating category and secrets."""
        clean_category = category.strip().lower()
        if clean_category not in ALLOWED_MEMORY_CATEGORIES:
            raise BadRequestError(
                f"Unsupported memory category '{category}'. Allowed categories: "
                + ", ".join(sorted(ALLOWED_MEMORY_CATEGORIES))
            )

        clean_key = memory_key.strip()
        clean_content = content.strip()
        matched_rule = detect_sensitive_content(clean_key) or detect_sensitive_content(
            clean_content
        )
        if matched_rule is not None:
            raise BadRequestError(
                f"Long-term memory rejected because it appears to contain sensitive data ({matched_rule})."
            )

        with self._session_factory() as session:
            existing = session.scalar(
                select(UserMemory).where(
                    UserMemory.user_id == user_id,
                    UserMemory.memory_key == clean_key,
                )
            )
            if existing is not None:
                existing.category = clean_category
                existing.content = clean_content
                existing.source_conversation_id = source_conversation_id
                existing.is_approved = True
                existing.updated_at = datetime.now(timezone.utc)
                session.commit()
                session.refresh(existing)
                return existing

            current_count = int(
                session.scalar(
                    select(func.count())
                    .select_from(UserMemory)
                    .where(UserMemory.user_id == user_id)
                )
                or 0
            )
            if current_count >= self._settings.LONG_TERM_MEMORY_MAX_ITEMS:
                raise ConflictError(
                    f"Maximum long-term memory limit ({self._settings.LONG_TERM_MEMORY_MAX_ITEMS}) reached. Delete existing memories first."
                )

            item = UserMemory(
                user_id=user_id,
                category=clean_category,
                memory_key=clean_key,
                content=clean_content,
                source_conversation_id=source_conversation_id,
                is_approved=True,
            )
            session.add(item)
            session.commit()
            session.refresh(item)
            return item

    def list_memories(self, user_id: uuid.UUID) -> list[UserMemory]:
        """List all durable memories belonging to user_id."""
        with self._session_factory() as session:
            return list(
                session.scalars(
                    select(UserMemory)
                    .where(UserMemory.user_id == user_id)
                    .order_by(desc(UserMemory.updated_at), desc(UserMemory.created_at))
                ).all()
            )

    def delete_memory(self, user_id: uuid.UUID, memory_id: uuid.UUID) -> None:
        """Delete a single memory owned by user_id or raise NotFoundError."""
        with self._session_factory() as session:
            item = session.scalar(
                select(UserMemory).where(
                    UserMemory.id == memory_id,
                    UserMemory.user_id == user_id,
                )
            )
            if item is None:
                raise NotFoundError("Memory item not found.")
            session.delete(item)
            session.commit()

    def retrieve_relevant_memories(
        self,
        user_id: uuid.UUID,
        query: str,
        *,
        limit: int | None = None,
    ) -> list[UserMemory]:
        """Retrieve bounded approved memories relevant to the query strictly for user_id."""
        max_items = min(
            limit or self._settings.LONG_TERM_MEMORY_RETRIEVAL_LIMIT,
            self._settings.LONG_TERM_MEMORY_RETRIEVAL_LIMIT,
        )
        terms = {
            token
            for token in re.findall(r"[a-z0-9_]+", query.lower())
            if len(token) >= 2
        }
        with self._session_factory() as session:
            rows = list(
                session.scalars(
                    select(UserMemory)
                    .where(
                        UserMemory.user_id == user_id,
                        UserMemory.is_approved.is_(True),
                    )
                    .order_by(desc(UserMemory.updated_at), desc(UserMemory.created_at))
                ).all()
            )

        if not rows:
            return []

        def _score(item: UserMemory) -> tuple[int, float]:
            haystack = f"{item.category} {item.memory_key} {item.content}".lower()
            overlap = sum(1 for t in terms if t in haystack)
            preference_bonus = 1 if item.category == "preference" else 0
            ts = item.updated_at.timestamp() if item.updated_at else 0.0
            return (overlap * 10 + preference_bonus, ts)

        ranked = sorted(rows, key=_score, reverse=True)
        return ranked[:max_items]
