"""Authenticated API endpoints for persistent user-owned conversations and history."""

import uuid

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_conversation_service, get_current_user, require_crud_rate_limit
from app.models.conversation import Conversation, ConversationMessage
from app.models.user import User
from app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationDeleteResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationMessageResponse,
    ConversationSummaryResponse,
)
from app.services.conversation_service import ConversationService

router = APIRouter(prefix="/conversations", tags=["Conversations"])


def _to_summary(conv: Conversation) -> ConversationSummaryResponse:
    return ConversationSummaryResponse(
        id=conv.id,
        external_key=conv.external_key,
        title=conv.title,
        summary=conv.summary,
        status=conv.status,
        message_count=conv.message_count,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


def _to_message(msg: ConversationMessage) -> ConversationMessageResponse:
    return ConversationMessageResponse(
        id=msg.id,
        conversation_id=msg.conversation_id,
        role=msg.role,
        content=msg.content,
        model=msg.model,
        tool_calls=msg.tool_calls_json,
        usage=msg.usage_json,
        sequence_number=msg.sequence_number,
        created_at=msg.created_at,
    )


@router.get(
    "",
    response_model=ConversationListResponse,
    summary="List user conversations",
    dependencies=[Depends(require_crud_rate_limit)],
)
def list_conversations(
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationListResponse:
    """List persistent conversations belonging to the authenticated user."""
    items, total = conversation_service.list_conversations(
        current_user.id,
        limit=limit,
        offset=offset,
    )
    return ConversationListResponse(
        conversations=[_to_summary(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=ConversationSummaryResponse,
    summary="Create a new conversation",
    dependencies=[Depends(require_crud_rate_limit)],
)
def create_conversation(
    payload: ConversationCreateRequest,
    current_user: User = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationSummaryResponse:
    """Create a new user-owned persistent conversation."""
    conv = conversation_service.create_conversation(
        current_user.id,
        title=payload.title,
        external_key=payload.external_key,
    )
    return _to_summary(conv)


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Get conversation and paginated messages",
    dependencies=[Depends(require_crud_rate_limit)],
)
def get_conversation(
    conversation_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetailResponse:
    """Retrieve a user-owned conversation along with paginated message history."""
    conv, messages, total_messages = conversation_service.get_conversation_detail(
        current_user.id,
        conversation_id,
        limit=limit,
        offset=offset,
    )
    return ConversationDetailResponse(
        conversation=_to_summary(conv),
        messages=[_to_message(msg) for msg in messages],
        total_messages=total_messages,
        limit=limit,
        offset=offset,
    )


@router.delete(
    "/{conversation_id}",
    response_model=ConversationDeleteResponse,
    summary="Delete a conversation and its checkpoints",
    dependencies=[Depends(require_crud_rate_limit)],
)
def delete_conversation(
    conversation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationDeleteResponse:
    """Delete a user-owned conversation, its messages, and its checkpoint thread state."""
    conversation_service.delete_conversation(current_user.id, conversation_id)
    return ConversationDeleteResponse(
        conversation_id=conversation_id,
        status="deleted",
    )
