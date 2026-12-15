"""Authenticated API endpoints for user-owned durable long-term memory."""

import uuid

from fastapi import APIRouter, Depends

from app.api.deps import get_current_user, get_memory_service, require_crud_rate_limit
from app.models.memory import UserMemory
from app.models.user import User
from app.schemas.memory import (
    UserMemoryCreateRequest,
    UserMemoryDeleteResponse,
    UserMemoryListResponse,
    UserMemoryResponse,
)
from app.services.memory_service import MemoryService

router = APIRouter(prefix="/memory", tags=["Memory"])


def _to_response(item: UserMemory) -> UserMemoryResponse:
    return UserMemoryResponse(
        id=item.id,
        category=item.category,
        memory_key=item.memory_key,
        content=item.content,
        source_conversation_id=item.source_conversation_id,
        is_approved=item.is_approved,
        created_at=item.created_at,
        updated_at=item.updated_at,
    )


@router.get(
    "",
    response_model=UserMemoryListResponse,
    summary="List user long-term memory items",
    dependencies=[Depends(require_crud_rate_limit)],
)
def list_memories(
    current_user: User = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> UserMemoryListResponse:
    """List durable preferences and project context owned by the authenticated user."""
    items = memory_service.list_memories(current_user.id)
    return UserMemoryListResponse(
        memories=[_to_response(item) for item in items],
        total=len(items),
    )


@router.post(
    "",
    response_model=UserMemoryResponse,
    summary="Create or update a user long-term memory item",
    dependencies=[Depends(require_crud_rate_limit)],
)
def upsert_memory(
    payload: UserMemoryCreateRequest,
    current_user: User = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> UserMemoryResponse:
    """Store a durable preference or project context entry after secret/PII screening."""
    item = memory_service.upsert_memory(
        current_user.id,
        category=payload.category,
        memory_key=payload.memory_key,
        content=payload.content,
    )
    return _to_response(item)


@router.delete(
    "/{memory_id}",
    response_model=UserMemoryDeleteResponse,
    summary="Delete a user long-term memory item",
    dependencies=[Depends(require_crud_rate_limit)],
)
def delete_memory(
    memory_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> UserMemoryDeleteResponse:
    """Delete one durable memory item belonging to the authenticated user."""
    memory_service.delete_memory(current_user.id, memory_id)
    return UserMemoryDeleteResponse(memory_id=memory_id, status="deleted")
