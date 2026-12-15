"""Service layer for persistent Human-in-the-Loop approvals, tamper checks, and audit logs."""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from typing import Any
import uuid

from pydantic import ValidationError
from sqlalchemy import desc, func, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import BadRequestError, ConflictError, NotFoundError
from app.core.logging import get_logger
from app.models.approval import ApprovalAuditEvent, ApprovalRequest
from app.tools.registry import ToolRegistry

logger = get_logger(__name__)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_action_fingerprint(
    *,
    user_id: uuid.UUID | str,
    conversation_id: uuid.UUID | str,
    tool_name: str,
    server_id: str | None,
    proposed_arguments: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 fingerprint binding an approval to its exact action."""
    canonical = json.dumps(
        {
            "user_id": str(user_id),
            "conversation_id": str(conversation_id),
            "tool_name": str(tool_name),
            "server_id": str(server_id) if server_id is not None else "",
            "proposed_arguments": proposed_arguments or {},
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ApprovalBatchOutcome:
    """Result returned after applying a human decision to an approval request."""

    approval: ApprovalRequest
    batch_ready_to_resume: bool
    batch_decisions: list[dict[str, Any]]


@dataclass(frozen=True)
class _ClaimedApprovalExecution:
    """Intermediate value extracted before async tool invocation."""

    batch_id: str
    tool_name: str
    tool_call_id: str
    proposed_args: dict[str, Any]


class ApprovalService:
    """Manages persistent HITL approval requests, atomic decisions, single execution, and audits."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        settings: Settings,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings

    def create_pending_batch(
        self,
        *,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        checkpoint_thread_id: str,
        turn_batch_id: str,
        actions: list[dict[str, Any]],
    ) -> list[ApprovalRequest]:
        """Persist one ApprovalRequest row and audit event per sensitive tool call."""
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(minutes=self._settings.APPROVAL_EXPIRY_MINUTES)
        created: list[ApprovalRequest] = []

        with self._session_factory() as session:
            for action in actions:
                tool_name = str(action.get("tool_name", ""))
                call_id = str(action.get("call_id", "")) or uuid.uuid4().hex
                server_id = action.get("server_id")
                args = action.get("arguments")
                proposed_args = dict(args) if isinstance(args, dict) else {}
                fingerprint = compute_action_fingerprint(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    tool_name=tool_name,
                    server_id=server_id,
                    proposed_arguments=proposed_args,
                )
                row = ApprovalRequest(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    checkpoint_thread_id=checkpoint_thread_id,
                    turn_batch_id=turn_batch_id,
                    tool_call_id=call_id,
                    tool_name=tool_name,
                    server_id=str(server_id) if server_id is not None else None,
                    proposed_arguments=proposed_args,
                    action_fingerprint=fingerprint,
                    approval_status="pending",
                    execution_status="not_executed",
                    created_at=now,
                    expires_at=expires_at,
                )
                session.add(row)
                session.flush()
                session.add(
                    ApprovalAuditEvent(
                        approval_id=row.id,
                        user_id=user_id,
                        event_type="requested",
                        actor_type="agent",
                        details={
                            "tool_name": tool_name,
                            "server_id": row.server_id,
                            "tool_call_id": call_id,
                            "turn_batch_id": turn_batch_id,
                        },
                    )
                )
                created.append(row)

            session.commit()
            for row in created:
                session.refresh(row)

        return created

    def _expire_overdue_rows(self, session: Session, user_id: uuid.UUID) -> None:
        now = datetime.now(timezone.utc)
        overdue = list(
            session.scalars(
                select(ApprovalRequest).where(
                    ApprovalRequest.user_id == user_id,
                    ApprovalRequest.approval_status == "pending",
                    ApprovalRequest.expires_at <= now,
                )
            ).all()
        )
        for row in overdue:
            res = session.execute(
                update(ApprovalRequest)
                .where(
                    ApprovalRequest.id == row.id,
                    ApprovalRequest.approval_status == "pending",
                )
                .values(approval_status="expired", execution_status="skipped")
            )
            if res.rowcount:
                session.add(
                    ApprovalAuditEvent(
                        approval_id=row.id,
                        user_id=user_id,
                        event_type="expired",
                        actor_type="system",
                        details={"expired_at": now.isoformat()},
                    )
                )
        if overdue:
            session.commit()

    def list_approvals(
        self,
        user_id: uuid.UUID,
        *,
        status_filter: str | None = None,
        conversation_id: uuid.UUID | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[ApprovalRequest], int]:
        """List approval requests owned by user_id with automatic overdue expiry updates."""
        bounded_limit = max(1, min(limit, 100))
        bounded_offset = max(0, offset)
        with self._session_factory() as session:
            self._expire_overdue_rows(session, user_id)

            stmt = select(ApprovalRequest).where(ApprovalRequest.user_id == user_id)
            count_stmt = (
                select(func.count())
                .select_from(ApprovalRequest)
                .where(ApprovalRequest.user_id == user_id)
            )
            if status_filter:
                clean_status = status_filter.strip().lower()
                stmt = stmt.where(ApprovalRequest.approval_status == clean_status)
                count_stmt = count_stmt.where(
                    ApprovalRequest.approval_status == clean_status
                )
            if conversation_id is not None:
                stmt = stmt.where(ApprovalRequest.conversation_id == conversation_id)
                count_stmt = count_stmt.where(
                    ApprovalRequest.conversation_id == conversation_id
                )

            total = int(session.scalar(count_stmt) or 0)
            rows = list(
                session.scalars(
                    stmt.order_by(desc(ApprovalRequest.created_at))
                    .offset(bounded_offset)
                    .limit(bounded_limit)
                ).all()
            )
            return rows, total

    def get_approval_detail(
        self,
        user_id: uuid.UUID,
        approval_id: uuid.UUID,
    ) -> tuple[ApprovalRequest, list[ApprovalAuditEvent]]:
        """Return a user-owned approval request and its chronological audit events."""
        with self._session_factory() as session:
            self._expire_overdue_rows(session, user_id)
            row = session.scalar(
                select(ApprovalRequest).where(
                    ApprovalRequest.id == approval_id,
                    ApprovalRequest.user_id == user_id,
                )
            )
            if row is None:
                raise NotFoundError("Approval request not found.")
            events = list(
                session.scalars(
                    select(ApprovalAuditEvent)
                    .where(ApprovalAuditEvent.approval_id == approval_id)
                    .order_by(ApprovalAuditEvent.created_at.asc())
                ).all()
            )
            return row, events

    def _build_batch_outcome(
        self,
        session: Session,
        *,
        user_id: uuid.UUID,
        approval_id: uuid.UUID,
        batch_id: str,
    ) -> ApprovalBatchOutcome:
        refreshed = session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.id == approval_id)
        )
        batch_rows = list(
            session.scalars(
                select(ApprovalRequest)
                .where(
                    ApprovalRequest.turn_batch_id == batch_id,
                    ApprovalRequest.user_id == user_id,
                )
                .order_by(ApprovalRequest.created_at.asc(), ApprovalRequest.id.asc())
            ).all()
        )
        assert refreshed is not None
        ready = all(
            item.execution_status in {"executed", "failed", "skipped"}
            for item in batch_rows
        )
        batch_decisions = [
            {
                "approval_id": str(item.id),
                "tool_call_id": item.tool_call_id,
                "tool_name": item.tool_name,
                "arguments": dict(item.proposed_arguments or {}),
                "approval_status": item.approval_status,
                "execution_status": item.execution_status,
                "execution_result": item.execution_result or {},
            }
            for item in batch_rows
        ]
        return ApprovalBatchOutcome(
            approval=refreshed,
            batch_ready_to_resume=ready,
            batch_decisions=batch_decisions,
        )

    def _claim_decision_sync(
        self,
        *,
        user_id: uuid.UUID,
        approval_id: uuid.UUID,
        approve: bool,
        reason: str | None,
    ) -> _ClaimedApprovalExecution | ApprovalBatchOutcome:
        """Verify ownership/expiry/fingerprint and atomically claim execution inside one thread-local Session."""
        now = datetime.now(timezone.utc)
        target_status = "approved" if approve else "rejected"

        with self._session_factory() as session:
            row = session.scalar(
                select(ApprovalRequest).where(
                    ApprovalRequest.id == approval_id,
                    ApprovalRequest.user_id == user_id,
                )
            )
            if row is None:
                raise NotFoundError("Approval request not found.")

            if _ensure_utc(row.expires_at) <= now and row.approval_status == "pending":
                session.execute(
                    update(ApprovalRequest)
                    .where(
                        ApprovalRequest.id == approval_id,
                        ApprovalRequest.approval_status == "pending",
                    )
                    .values(approval_status="expired", execution_status="skipped")
                )
                session.add(
                    ApprovalAuditEvent(
                        approval_id=approval_id,
                        user_id=user_id,
                        event_type="expired",
                        actor_type="system",
                        details={"expired_at": now.isoformat()},
                    )
                )
                session.commit()
                raise ConflictError("Approval request has expired.")

            expected_fingerprint = compute_action_fingerprint(
                user_id=row.user_id,
                conversation_id=row.conversation_id,
                tool_name=row.tool_name,
                server_id=row.server_id,
                proposed_arguments=row.proposed_arguments,
            )
            if expected_fingerprint != row.action_fingerprint:
                session.add(
                    ApprovalAuditEvent(
                        approval_id=approval_id,
                        user_id=user_id,
                        event_type="tamper_detected",
                        actor_type="system",
                        details={
                            "expected": expected_fingerprint,
                            "stored": row.action_fingerprint,
                        },
                    )
                )
                session.commit()
                raise ConflictError("Approval action integrity check failed.")

            claim_result = session.execute(
                update(ApprovalRequest)
                .where(
                    ApprovalRequest.id == approval_id,
                    ApprovalRequest.user_id == user_id,
                    ApprovalRequest.approval_status == "pending",
                    ApprovalRequest.execution_status == "not_executed",
                )
                .values(
                    approval_status=target_status,
                    decision_user_id=user_id,
                    decision_reason=reason,
                    decided_at=now,
                    execution_status="executing" if approve else "skipped",
                )
            )
            if claim_result.rowcount != 1:
                session.rollback()
                current = session.scalar(
                    select(ApprovalRequest).where(
                        ApprovalRequest.id == approval_id,
                        ApprovalRequest.user_id == user_id,
                    )
                )
                if current is not None and current.approval_status == "expired":
                    raise ConflictError("Approval request has expired.")
                raise ConflictError(
                    "Approval request has already been decided or executed."
                )

            session.add(
                ApprovalAuditEvent(
                    approval_id=approval_id,
                    user_id=user_id,
                    event_type=target_status,
                    actor_type="user",
                    details={"reason": reason} if reason else None,
                )
            )
            if not approve:
                rejection_msg = (
                    f"Tool '{row.tool_name}' was rejected by user"
                    + (f": {reason}" if reason else ".")
                )
                session.execute(
                    update(ApprovalRequest)
                    .where(ApprovalRequest.id == approval_id)
                    .values(
                        execution_result={
                            "status": "rejected",
                            "output": rejection_msg,
                            "duration_ms": 0.0,
                        }
                    )
                )
                session.commit()
                return self._build_batch_outcome(
                    session,
                    user_id=user_id,
                    approval_id=approval_id,
                    batch_id=row.turn_batch_id,
                )

            session.commit()
            session.refresh(row)
            return _ClaimedApprovalExecution(
                batch_id=row.turn_batch_id,
                tool_name=row.tool_name,
                tool_call_id=row.tool_call_id,
                proposed_args=dict(row.proposed_arguments or {}),
            )

    def _record_execution_and_outcome_sync(
        self,
        *,
        user_id: uuid.UUID,
        approval_id: uuid.UUID,
        batch_id: str,
        tool_name: str,
        exec_status: str,
        exec_payload: dict[str, Any],
    ) -> ApprovalBatchOutcome:
        """Persist tool execution status/result and load final batch outcome in a fresh Session."""
        with self._session_factory() as session:
            session.execute(
                update(ApprovalRequest)
                .where(
                    ApprovalRequest.id == approval_id,
                    ApprovalRequest.execution_status == "executing",
                )
                .values(
                    execution_status=exec_status,
                    execution_result=exec_payload,
                )
            )
            session.add(
                ApprovalAuditEvent(
                    approval_id=approval_id,
                    user_id=user_id,
                    event_type="executed" if exec_status == "executed" else "execution_failed",
                    actor_type="system",
                    details={
                        "tool_name": tool_name,
                        "execution_status": exec_status,
                        "status": exec_payload.get("status"),
                    },
                )
            )
            session.commit()
            return self._build_batch_outcome(
                session,
                user_id=user_id,
                approval_id=approval_id,
                batch_id=batch_id,
            )

    async def decide_approval(
        self,
        *,
        user_id: uuid.UUID,
        approval_id: uuid.UUID,
        approve: bool,
        reason: str | None,
        tool_registry: ToolRegistry,
    ) -> ApprovalBatchOutcome:
        """Atomically approve or reject an action, verify fingerprint & execute at most once."""
        claim = await asyncio.to_thread(
            self._claim_decision_sync,
            user_id=user_id,
            approval_id=approval_id,
            approve=approve,
            reason=reason,
        )
        if isinstance(claim, ApprovalBatchOutcome):
            return claim

        exec_status = "executed"
        exec_payload: dict[str, Any]
        tool = tool_registry.get(claim.tool_name)
        if tool is None:
            exec_status = "failed"
            exec_payload = {
                "status": "error",
                "output": f"Tool '{claim.tool_name}' is no longer available or permitted.",
                "duration_ms": 0.0,
            }
        else:
            try:
                if tool.args_schema is not None and hasattr(tool.args_schema, "model_validate"):
                    tool.args_schema.model_validate(claim.proposed_args)
            except (ValidationError, BadRequestError) as exc:
                exec_status = "failed"
                exec_payload = {
                    "status": "error",
                    "output": f"Tool argument validation failed: {exc}",
                    "duration_ms": 0.0,
                }
            else:
                result = await tool_registry.execute(
                    claim.tool_name,
                    claim.proposed_args,
                    call_id=claim.tool_call_id,
                )
                if result.status != "success":
                    exec_status = "failed"
                exec_payload = {
                    "status": result.status,
                    "output": result.output,
                    "duration_ms": result.duration_ms,
                }

        return await asyncio.to_thread(
            self._record_execution_and_outcome_sync,
            user_id=user_id,
            approval_id=approval_id,
            batch_id=claim.batch_id,
            tool_name=claim.tool_name,
            exec_status=exec_status,
            exec_payload=exec_payload,
        )
