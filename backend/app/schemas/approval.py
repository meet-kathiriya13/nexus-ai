"""Pydantic schemas for Human-in-the-Loop approval workflows and audit logs."""

from datetime import datetime
from typing import Any
import uuid

from pydantic import BaseModel, Field, field_validator

from app.schemas.agent import AgentRunResponse


class ApprovalAuditEventResponse(BaseModel):
    """Audit event describing one step in an approval request's lifecycle."""

    id: uuid.UUID
    approval_id: uuid.UUID
    event_type: str
    actor_type: str
    details: dict[str, Any] | None = None
    created_at: datetime


class ApprovalRequestResponse(BaseModel):
    """Public representation of a persisted HITL approval request."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    checkpoint_thread_id: str
    turn_batch_id: str
    tool_call_id: str
    tool_name: str
    server_id: str | None = None
    proposed_arguments: dict[str, Any]
    action_fingerprint: str
    approval_status: str
    execution_status: str
    execution_result: dict[str, Any] | None = None
    decision_reason: str | None = None
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None = None


class ApprovalDetailResponse(BaseModel):
    """Detailed view of one approval request along with its immutable audit trail."""

    approval: ApprovalRequestResponse
    audit_events: list[ApprovalAuditEventResponse]


class ApprovalListResponse(BaseModel):
    """Paginated list of user-owned approval requests."""

    approvals: list[ApprovalRequestResponse]
    total: int
    limit: int
    offset: int


class ApprovalDecisionRequest(BaseModel):
    """Optional human reviewer note provided when approving or rejecting an action."""

    reason: str | None = Field(default=None, max_length=500)

    @field_validator("reason")
    @classmethod
    def normalize_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ApprovalDecisionResponse(BaseModel):
    """Response returned after approving or rejecting an approval request."""

    approval: ApprovalRequestResponse
    resumed: bool = False
    agent_response: AgentRunResponse | None = None
