"""Service layer for persistent user-owned conversations, messages, and summaries."""

from datetime import datetime, timezone
from typing import Any
import uuid

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.agents.checkpoint import make_thread_id
from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.models.conversation import Conversation, ConversationMessage

logger = get_logger(__name__)


def _parse_uuid(value: str | uuid.UUID | None) -> uuid.UUID | None:
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value).strip())
    except (ValueError, TypeError):
        return None


class ConversationService:
    """Manages persistent conversations, ordered messages, summaries, and thread cleanup."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        settings: Settings,
        checkpointer: Any | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings
        self._checkpointer = checkpointer

    def create_conversation(
        self,
        user_id: uuid.UUID,
        *,
        title: str | None = None,
        external_key: str | None = None,
    ) -> Conversation:
        """Create a new persistent conversation owned by user_id."""
        with self._session_factory() as session:
            conversation = Conversation(
                user_id=user_id,
                title=(title or "New Conversation")[:255],
                external_key=external_key[:128] if external_key else None,
                status="active",
                message_count=0,
            )
            session.add(conversation)
            session.commit()
            session.refresh(conversation)
            return conversation

    def resolve_or_create_conversation(
        self,
        user_id: uuid.UUID,
        *,
        conversation_ref: str | None = None,
        first_message: str | None = None,
    ) -> Conversation:
        """Resolve an existing user-owned conversation or create a new one safely."""
        default_title = (
            first_message.strip()[:80] if first_message and first_message.strip() else "New Conversation"
        )
        with self._session_factory() as session:
            if conversation_ref:
                parsed_id = _parse_uuid(conversation_ref)
                if parsed_id is not None:
                    existing = session.scalar(
                        select(Conversation).where(
                            Conversation.id == parsed_id,
                            Conversation.user_id == user_id,
                        )
                    )
                    if existing is not None:
                        return existing
                    other_exists = session.scalar(
                        select(Conversation.id).where(Conversation.id == parsed_id)
                    )
                    if other_exists is not None:
                        raise NotFoundError("Conversation not found.")
                    # Allow client-generated UUID or external key scoped strictly to user_id
                    existing_by_key = session.scalar(
                        select(Conversation).where(
                            Conversation.user_id == user_id,
                            Conversation.external_key == conversation_ref,
                        )
                    )
                    if existing_by_key is not None:
                        return existing_by_key
                    conversation = Conversation(
                        id=parsed_id,
                        user_id=user_id,
                        external_key=conversation_ref[:128],
                        title=default_title[:255],
                        status="active",
                        message_count=0,
                    )
                    session.add(conversation)
                    session.commit()
                    session.refresh(conversation)
                    return conversation

                existing_by_key = session.scalar(
                    select(Conversation).where(
                        Conversation.user_id == user_id,
                        Conversation.external_key == conversation_ref,
                    )
                )
                if existing_by_key is not None:
                    return existing_by_key

                conversation = Conversation(
                    user_id=user_id,
                    external_key=conversation_ref[:128],
                    title=default_title[:255],
                    status="active",
                    message_count=0,
                )
                session.add(conversation)
                session.commit()
                session.refresh(conversation)
                return conversation

            conversation = Conversation(
                user_id=user_id,
                title=default_title[:255],
                status="active",
                message_count=0,
            )
            session.add(conversation)
            session.commit()
            session.refresh(conversation)
            return conversation

    def get_conversation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> Conversation:
        """Fetch a user-owned conversation by UUID or raise NotFoundError."""
        with self._session_factory() as session:
            conversation = session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                )
            )
            if conversation is None:
                raise NotFoundError("Conversation not found.")
            return conversation

    def list_conversations(
        self,
        user_id: uuid.UUID,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[Conversation], int]:
        """List conversations owned by user_id ordered by most recently updated."""
        bounded_limit = max(1, min(limit, self._settings.CONVERSATION_MESSAGE_PAGE_LIMIT))
        bounded_offset = max(0, offset)
        with self._session_factory() as session:
            total = int(
                session.scalar(
                    select(func.count())
                    .select_from(Conversation)
                    .where(Conversation.user_id == user_id)
                )
                or 0
            )
            rows = list(
                session.scalars(
                    select(Conversation)
                    .where(Conversation.user_id == user_id)
                    .order_by(desc(Conversation.updated_at), desc(Conversation.created_at))
                    .offset(bounded_offset)
                    .limit(bounded_limit)
                ).all()
            )
            return rows, total

    def get_conversation_detail(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[Conversation, list[ConversationMessage], int]:
        """Return one conversation and a paginated slice of its messages."""
        default_limit = min(50, self._settings.CONVERSATION_MESSAGE_PAGE_LIMIT)
        bounded_limit = max(
            1,
            min(
                limit if limit is not None else default_limit,
                self._settings.CONVERSATION_MESSAGE_PAGE_LIMIT,
            ),
        )
        bounded_offset = max(0, offset)
        with self._session_factory() as session:
            conversation = session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                )
            )
            if conversation is None:
                raise NotFoundError("Conversation not found.")

            total_messages = int(
                session.scalar(
                    select(func.count())
                    .select_from(ConversationMessage)
                    .where(
                        ConversationMessage.conversation_id == conversation_id,
                        ConversationMessage.user_id == user_id,
                    )
                )
                or 0
            )
            messages = list(
                session.scalars(
                    select(ConversationMessage)
                    .where(
                        ConversationMessage.conversation_id == conversation_id,
                        ConversationMessage.user_id == user_id,
                    )
                    .order_by(ConversationMessage.sequence_number.asc())
                    .offset(bounded_offset)
                    .limit(bounded_limit)
                ).all()
            )
            return conversation, messages, total_messages

    def get_recent_messages(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        *,
        limit: int = 20,
    ) -> list[ConversationMessage]:
        """Fetch recent chronological messages for context loading."""
        with self._session_factory() as session:
            rows = list(
                session.scalars(
                    select(ConversationMessage)
                    .where(
                        ConversationMessage.conversation_id == conversation_id,
                        ConversationMessage.user_id == user_id,
                    )
                    .order_by(ConversationMessage.sequence_number.desc())
                    .limit(max(1, limit))
                ).all()
            )
            rows.reverse()
            return rows

    def append_message(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        *,
        role: str,
        content: str,
        model: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        usage: dict[str, Any] | None = None,
        status: str | None = None,
    ) -> ConversationMessage:
        """Persist a new message turn and update bounded summary metadata if threshold is reached."""
        with self._session_factory() as session:
            conversation = session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                )
            )
            if conversation is None:
                raise NotFoundError("Conversation not found.")

            max_seq = session.scalar(
                select(func.max(ConversationMessage.sequence_number)).where(
                    ConversationMessage.conversation_id == conversation_id
                )
            )
            next_seq = int(max_seq or 0) + 1
            msg = ConversationMessage(
                conversation_id=conversation_id,
                user_id=user_id,
                role=role,
                content=content,
                model=model,
                tool_calls_json=tool_calls,
                usage_json=usage,
                sequence_number=next_seq,
            )
            session.add(msg)
            conversation.message_count = next_seq
            conversation.updated_at = datetime.now(timezone.utc)
            if status is not None:
                conversation.status = status
            if conversation.title == "New Conversation" and role == "user" and content.strip():
                conversation.title = content.strip()[:80]
            session.flush()

            if next_seq >= self._settings.CONVERSATION_SUMMARY_AFTER_MESSAGES:
                older_msgs = list(
                    session.scalars(
                        select(ConversationMessage)
                        .where(ConversationMessage.conversation_id == conversation_id)
                        .order_by(ConversationMessage.sequence_number.desc())
                        .limit(8)
                    ).all()
                )
                older_msgs.reverse()
                snippets = [
                    f"{m.role}: {m.content.strip()[:120]}"
                    for m in older_msgs
                    if m.content.strip()
                ]
                conversation.summary = " | ".join(snippets)[:1500]

            session.commit()
            session.refresh(msg)
            return msg

    def update_status(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        status: str,
    ) -> None:
        """Update conversation status for an existing user-owned conversation."""
        with self._session_factory() as session:
            conversation = session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                )
            )
            if conversation is None:
                return
            conversation.status = status
            conversation.updated_at = datetime.now(timezone.utc)
            session.commit()

    def delete_conversation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> None:
        """Delete a user-owned conversation, its messages/approvals, and checkpoint state."""
        with self._session_factory() as session:
            conversation = session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                )
            )
            if conversation is None:
                raise NotFoundError("Conversation not found.")
            thread_id = make_thread_id(str(user_id), str(conversation.id))
            session.delete(conversation)
            session.commit()

        if self._checkpointer is not None:
            try:
                self._checkpointer.delete_thread(thread_id)
            except Exception:
                logger.warning(
                    "Failed to delete checkpoint thread during conversation deletion",
                    extra={"thread_id": thread_id},
                    exc_info=True,
                )
