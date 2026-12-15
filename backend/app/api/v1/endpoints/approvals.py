"""Authenticated API endpoints for Human-in-the-Loop approvals and checkpoint resume."""

import uuid

from fastapi import APIRouter, Body, Depends, Query

from app.api.deps import (
    get_agent_service,
    get_approval_service,
    get_current_user,
    require_crud_rate_limit,
)
from app.core.config import Settings, get_settings
from app.core.rate_limit import (
    RateLimiterBackend,
    acquire_agent_run_lease,
    enforce_crud_limits,
    get_rate_limiter,
    reserve_agent_and_initial_gemini_quotas,
)
from app.models.approval import ApprovalAuditEvent, ApprovalRequest
from app.models.user import User
from app.schemas.approval import (
    ApprovalAuditEventResponse,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalDetailResponse,
    ApprovalListResponse,
    ApprovalRequestResponse,
)
from app.services.agent_service import AgentService
from app.services.approval_service import ApprovalService

router = APIRouter(prefix="/approvals", tags=["Approvals"])


def _to_approval_response(item: ApprovalRequest) -> ApprovalRequestResponse:
    return ApprovalRequestResponse(
        id=item.id,
        conversation_id=item.conversation_id,
        checkpoint_thread_id=item.checkpoint_thread_id,
        turn_batch_id=item.turn_batch_id,
        tool_call_id=item.tool_call_id,
        tool_name=item.tool_name,
        server_id=item.server_id,
        proposed_arguments=dict(item.proposed_arguments or {}),
        action_fingerprint=item.action_fingerprint,
        approval_status=item.approval_status,
        execution_status=item.execution_status,
        execution_result=item.execution_result,
        decision_reason=item.decision_reason,
        created_at=item.created_at,
        expires_at=item.expires_at,
        decided_at=item.decided_at,
    )


def _to_audit_response(event: ApprovalAuditEvent) -> ApprovalAuditEventResponse:
    return ApprovalAuditEventResponse(
        id=event.id,
        approval_id=event.approval_id,
        event_type=event.event_type,
        actor_type=event.actor_type,
        details=event.details,
        created_at=event.created_at,
    )


@router.get(
    "",
    response_model=ApprovalListResponse,
    summary="List approval requests",
    dependencies=[Depends(require_crud_rate_limit)],
)
def list_approvals(
    status: str | None = Query(default=None),
    conversation_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    approval_service: ApprovalService = Depends(get_approval_service),
) -> ApprovalListResponse:
    """List approval requests belonging to the authenticated user."""
    items, total = approval_service.list_approvals(
        current_user.id,
        status_filter=status,
        conversation_id=conversation_id,
        limit=limit,
        offset=offset,
    )
    return ApprovalListResponse(
        approvals=[_to_approval_response(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{approval_id}",
    response_model=ApprovalDetailResponse,
    summary="Get approval request details and audit trail",
    dependencies=[Depends(require_crud_rate_limit)],
)
def get_approval(
    approval_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    approval_service: ApprovalService = Depends(get_approval_service),
) -> ApprovalDetailResponse:
    """Retrieve one user-owned approval request and its audit log."""
    item, events = approval_service.get_approval_detail(current_user.id, approval_id)
    return ApprovalDetailResponse(
        approval=_to_approval_response(item),
        audit_events=[_to_audit_response(event) for event in events],
    )


async def _execute_approval_decision(
    *,
    approval_id: uuid.UUID,
    approve: bool,
    payload: ApprovalDecisionRequest | None,
    current_user: User,
    approval_service: ApprovalService,
    agent_service: AgentService,
    limiter: RateLimiterBackend,
    settings: Settings,
) -> ApprovalDecisionResponse:
    uid = str(current_user.id)
    if settings.RATE_LIMIT_ENABLED:
        await enforce_crud_limits(user_id=uid, limiter=limiter, settings=settings)

    lease = await acquire_agent_run_lease(user_id=uid, limiter=limiter, settings=settings)
    async with lease:
        agent_reservation, gemini_reservation = await reserve_agent_and_initial_gemini_quotas(
            user_id=uid,
            limiter=limiter,
            settings=settings,
        )
        try:
            run_registry = await agent_service.build_run_tool_registry()
            outcome = await approval_service.decide_approval(
                user_id=current_user.id,
                approval_id=approval_id,
                approve=approve,
                reason=payload.reason if payload is not None else None,
                tool_registry=run_registry,
            )
            agent_response = None
            if outcome.batch_ready_to_resume and agent_service.checkpointer is not None:
                # Quota was secured prior to decide_approval so resume cannot fail with Agent RPM 429.
                agent_reservation.consume_once()
                agent_response = await agent_service.resume_after_approval_batch(
                    user_id=current_user.id,
                    conversation_id=outcome.approval.conversation_id,
                    checkpoint_thread_id=outcome.approval.checkpoint_thread_id,
                    batch_decisions=outcome.batch_decisions,
                    initial_gemini_reservation=gemini_reservation,
                )
        finally:
            await agent_reservation.refund_async()
            await gemini_reservation.refund_async()
    return ApprovalDecisionResponse(
        approval=_to_approval_response(outcome.approval),
        resumed=agent_response is not None,
        agent_response=agent_response,
    )


@router.post(
    "/{approval_id}/approve",
    response_model=ApprovalDecisionResponse,
    summary="Approve a pending tool execution and resume agent if batch complete",
)
async def approve_action(
    approval_id: uuid.UUID,
    payload: ApprovalDecisionRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    approval_service: ApprovalService = Depends(get_approval_service),
    agent_service: AgentService = Depends(get_agent_service),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> ApprovalDecisionResponse:
    """Approve a pending action once, execute it cleanly, and resume LangGraph when batch is ready."""
    return await _execute_approval_decision(
        approval_id=approval_id,
        approve=True,
        payload=payload,
        current_user=current_user,
        approval_service=approval_service,
        agent_service=agent_service,
        limiter=limiter,
        settings=settings,
    )


@router.post(
    "/{approval_id}/reject",
    response_model=ApprovalDecisionResponse,
    summary="Reject a pending tool execution and resume agent if batch complete",
)
async def reject_action(
    approval_id: uuid.UUID,
    payload: ApprovalDecisionRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    approval_service: ApprovalService = Depends(get_approval_service),
    agent_service: AgentService = Depends(get_agent_service),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> ApprovalDecisionResponse:
    """Reject a pending action cleanly and resume the paused LangGraph run when batch is ready."""
    return await _execute_approval_decision(
        approval_id=approval_id,
        approve=False,
        payload=payload,
        current_user=current_user,
        approval_service=approval_service,
        agent_service=agent_service,
        limiter=limiter,
        settings=settings,
    )
