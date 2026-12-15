"""Application service orchestrating the LangGraph agent engine and user-isolated memory."""

import asyncio
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from app.agents.checkpoint import make_thread_id
from app.agents.graph import DEFAULT_AGENT_SYSTEM_PROMPT, build_agent_graph
from app.agents.llm import build_agent_llm
from app.agents.state import AgentState
from app.core.config import Settings
from app.core.exceptions import AIProviderError, AITimeoutError, BadRequestError
from app.core.logging import get_logger
from app.core.rate_limit import RateLimiterBackend, RateLimitReservation
from app.mcp.langchain_adapter import convert_mcp_tool_to_langchain
from app.schemas.agent import AgentRunRequest, AgentRunResponse, ToolExecutionStep, ToolInfoResponse
from app.schemas.ai import ChatMessage, TokenUsage
from app.services.approval_service import ApprovalService
from app.services.chat_service import ConversationContextStore
from app.services.conversation_service import ConversationService
from app.services.memory_service import MemoryService
from app.tools.rag_tools import agent_user_id_ctx
from app.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from app.mcp.client_manager import MCPClientManager

logger = get_logger(__name__)


def _extract_message_text(content: Any) -> str:
    """Normalize LangChain AIMessage content (str or structured block list) into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts).strip()
    return str(content or "").strip()


def _aggregate_token_usage(messages: Sequence[BaseMessage], *, model: str) -> TokenUsage:
    """Aggregate usage_metadata across AIMessages while distinguishing unavailable from zero."""
    found_any = False
    input_total: int | None = None
    output_total: int | None = None
    overall_total: int | None = None

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        usage = getattr(msg, "usage_metadata", None)
        if not isinstance(usage, dict):
            continue

        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        tot_tok = usage.get("total_tokens")
        if in_tok is None and out_tok is None and tot_tok is None:
            continue

        found_any = True
        if in_tok is not None:
            input_total = (input_total or 0) + int(in_tok)
        if out_tok is not None:
            output_total = (output_total or 0) + int(out_tok)
        if tot_tok is not None:
            overall_total = (overall_total or 0) + int(tot_tok)

    return TokenUsage(
        available=found_any,
        input_tokens=input_total,
        output_tokens=output_total,
        total_tokens=overall_total,
        model=model,
    )


def _history_to_messages(history: Sequence[ChatMessage]) -> list[BaseMessage]:
    """Convert stored ChatMessage turns into LangChain HumanMessage / AIMessage instances."""
    converted: list[BaseMessage] = []
    for turn in history:
        if turn.role == "assistant":
            converted.append(AIMessage(content=turn.content))
        else:
            converted.append(HumanMessage(content=turn.content))
    return converted


class AgentService:
    """Service layer managing LangGraph execution, tool registry, and user isolation."""

    def __init__(
        self,
        *,
        settings: Settings,
        tool_registry: ToolRegistry,
        context_store: ConversationContextStore,
        mcp_client_manager: "MCPClientManager | None" = None,
        llm_factory: Callable[..., Any] | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        conversation_service: ConversationService | None = None,
        approval_service: ApprovalService | None = None,
        memory_service: MemoryService | None = None,
        rate_limiter_provider: Callable[[], RateLimiterBackend | None] | None = None,
    ) -> None:
        self._settings = settings
        self._tool_registry = tool_registry
        self._context_store = context_store
        self._mcp_client_manager = mcp_client_manager
        self._llm_factory = llm_factory or build_agent_llm
        self._checkpointer = checkpointer
        self._conversation_service = conversation_service
        self._approval_service = approval_service
        self._memory_service = memory_service
        self._rate_limiter_provider = rate_limiter_provider

    @property
    def checkpointer(self) -> BaseCheckpointSaver[Any] | None:
        return self._checkpointer

    def list_tools(self) -> list[ToolInfoResponse]:
        """Return metadata for core registered tools."""
        return [
            ToolInfoResponse(
                name=meta.name,
                description=meta.description,
                category=meta.category,
                requires_approval=meta.requires_approval,
            )
            for meta in self._tool_registry.list_metadata()
        ]

    async def list_all_tools(self) -> list[ToolInfoResponse]:
        """Return core registered tools plus any approved discovered external MCP tools."""
        tools = self.list_tools()
        if self._mcp_client_manager is None or not self._settings.MCP_ENABLED:
            return tools

        existing_names = {t.name for t in tools}
        external_mcp_tools = await self._mcp_client_manager.discover_tools(external_only=True)
        for mcp_tool in external_mcp_tools:
            if mcp_tool.agent_tool_name in existing_names:
                continue
            tools.append(
                ToolInfoResponse(
                    name=mcp_tool.agent_tool_name,
                    description=mcp_tool.description,
                    category=f"mcp:{mcp_tool.server_id}",
                    requires_approval=False,
                )
            )
        return tools

    async def _build_run_tool_registry(self) -> ToolRegistry:
        """Combine preserved local tools with approved external MCP-discovered tools."""
        if self._mcp_client_manager is None or not self._settings.MCP_ENABLED:
            return self._tool_registry

        external_tools = await self._mcp_client_manager.discover_tools(external_only=True)
        if not external_tools:
            return self._tool_registry

        merged = self._tool_registry.clone()
        for mcp_tool in external_tools:
            if merged.get(mcp_tool.agent_tool_name) is not None:
                continue
            lc_tool = convert_mcp_tool_to_langchain(mcp_tool, self._mcp_client_manager)
            merged.register(
                lc_tool,
                category=f"mcp:{mcp_tool.server_id}",
                requires_approval=False,
                timeout_seconds=self._settings.MCP_TOOL_TIMEOUT_SECONDS + 2.0,
            )
        return merged

    async def build_run_tool_registry(self) -> ToolRegistry:
        """Public helper returning the effective ToolRegistry (core + approved external MCP tools)."""
        return await self._build_run_tool_registry()

    async def _build_system_prompt(
        self,
        *,
        base_instruction: str | None,
        user_id: uuid.UUID,
        query: str,
        summary: str | None = None,
    ) -> str:
        """Assemble system prompt enriched with bounded user-isolated memory and summary."""
        parts: list[str] = [base_instruction or DEFAULT_AGENT_SYSTEM_PROMPT]
        if summary:
            parts.append(f"[CONVERSATION SUMMARY]\n{summary}")
        if self._memory_service is not None:
            memories = await asyncio.to_thread(
                self._memory_service.retrieve_relevant_memories,
                user_id,
                query,
            )
            if memories:
                lines = [
                    f"- ({m.category}) {m.memory_key}: {m.content}"
                    for m in memories
                ]
                parts.append(
                    "[USER LONG-TERM MEMORY — PREFERENCES & PROJECT CONTEXT]\n"
                    + "\n".join(lines)
                )
        return "\n\n".join(parts)

    async def _finalize_graph_result(
        self,
        *,
        final_state: dict[str, Any],
        user_id: uuid.UUID,
        conversation_id: str,
        checkpoint_thread_id: str | None,
        prior_msg_count: int,
        prior_log_count: int,
        prior_iter_count: int,
    ) -> AgentRunResponse:
        """Normalize a completed or interrupted LangGraph state into AgentRunResponse."""
        interrupts = final_state.get("__interrupt__") or []
        uid = str(user_id)
        if interrupts:
            raw_val = getattr(interrupts[0], "value", interrupts[0])
            actions = list(raw_val.get("actions", [])) if isinstance(raw_val, dict) else []
            turn_batch_id = uuid.uuid4().hex
            created_approvals = []
            if (
                self._approval_service is not None
                and checkpoint_thread_id is not None
            ):
                created_approvals = await asyncio.to_thread(
                    self._approval_service.create_pending_batch,
                    user_id=user_id,
                    conversation_id=uuid.UUID(conversation_id),
                    checkpoint_thread_id=checkpoint_thread_id,
                    turn_batch_id=turn_batch_id,
                    actions=actions,
                )
            if self._conversation_service is not None:
                await asyncio.to_thread(
                    self._conversation_service.update_status,
                    user_id,
                    uuid.UUID(conversation_id),
                    "approval_required",
                )

            pending_payload: dict[str, Any] = {
                "turn_batch_id": turn_batch_id,
                "actions": actions,
                "approval_ids": [str(item.id) for item in created_approvals],
            }
            result_messages = list(final_state.get("messages") or [])
            new_messages = result_messages[prior_msg_count:]
            usage = _aggregate_token_usage(new_messages, model=self._settings.GEMINI_MODEL)
            turn_tools = [
                ToolExecutionStep(
                    tool_name=str(entry.get("tool_name", "")),
                    call_id=str(entry.get("call_id", "")),
                    arguments=dict(entry.get("arguments") or {}),
                    output=str(entry.get("output", "")),
                    status=str(entry.get("status", "success")),
                    duration_ms=float(entry.get("duration_ms", 0.0)),
                )
                for entry in (final_state.get("tool_calls_log") or [])[prior_log_count:]
            ]
            prompt_summary = (
                "Action requires human approval before execution: "
                + ", ".join(str(a.get("tool_name", "")) for a in actions)
            )
            return AgentRunResponse(
                conversation_id=conversation_id,
                message=prompt_summary,
                model=self._settings.GEMINI_MODEL,
                status="approval_required",
                iterations=max(0, int(final_state.get("iteration_count", 0)) - prior_iter_count),
                tools_used=turn_tools,
                usage=usage,
                pending_approval=pending_payload,
                created_at=datetime.now(timezone.utc),
            )

        status_value = str(final_state.get("status", "completed"))
        if status_value == "error":
            err_code = final_state.get("error_code")
            err_msg = str(final_state.get("error_message") or "Agent execution failed.")
            if err_code == "ai_timeout":
                raise AITimeoutError(err_msg)
            raise AIProviderError(err_msg)

        result_messages = list(final_state.get("messages") or [])
        new_messages = result_messages[prior_msg_count:]
        final_ai_message = next(
            (msg for msg in reversed(new_messages) if isinstance(msg, AIMessage)),
            None,
        )
        final_text = _extract_message_text(final_ai_message.content) if final_ai_message else ""
        usage = _aggregate_token_usage(new_messages, model=self._settings.GEMINI_MODEL)

        turn_log_entries = list(final_state.get("tool_calls_log") or [])[prior_log_count:]
        tools_used = [
            ToolExecutionStep(
                tool_name=str(entry.get("tool_name", "")),
                call_id=str(entry.get("call_id", "")),
                arguments=dict(entry.get("arguments") or {}),
                output=str(entry.get("output", "")),
                status=str(entry.get("status", "success")),
                duration_ms=float(entry.get("duration_ms", 0.0)),
            )
            for entry in turn_log_entries
        ]

        iterations = max(0, int(final_state.get("iteration_count", 0)) - prior_iter_count)
        if self._conversation_service is not None and status_value in {
            "completed",
            "max_iterations_reached",
        }:
            if final_text:
                await asyncio.to_thread(
                    self._conversation_service.append_message,
                    user_id,
                    uuid.UUID(conversation_id),
                    role="assistant",
                    content=final_text,
                    model=self._settings.GEMINI_MODEL,
                    tool_calls=turn_log_entries or None,
                    usage=usage.model_dump() if usage.available else None,
                    status="active" if status_value == "completed" else status_value,
                )
            else:
                await asyncio.to_thread(
                    self._conversation_service.update_status,
                    user_id,
                    uuid.UUID(conversation_id),
                    "active",
                )

        logger.info(
            "Completed LangGraph agent execution",
            extra={
                "user_id": uid,
                "conversation_id": conversation_id,
                "status": status_value,
                "iterations": iterations,
                "tools_count": len(tools_used),
                "model": self._settings.GEMINI_MODEL,
                "usage_available": usage.available,
            },
        )

        return AgentRunResponse(
            conversation_id=conversation_id,
            message=final_text,
            model=self._settings.GEMINI_MODEL,
            status=status_value,
            iterations=iterations,
            tools_used=tools_used,
            usage=usage,
            pending_approval=final_state.get("pending_approval"),
            created_at=datetime.now(timezone.utc),
        )

    async def run(self, *, user_id: uuid.UUID, request: AgentRunRequest) -> AgentRunResponse:
        """Execute one user turn through the compiled LangGraph workflow."""
        uid = str(user_id)
        conv = None
        if self._conversation_service is not None:
            conv = await asyncio.to_thread(
                self._conversation_service.resolve_or_create_conversation,
                user_id,
                conversation_ref=request.conversation_id,
                first_message=request.message,
            )
            conversation_id = str(conv.id)
            await asyncio.to_thread(
                self._conversation_service.append_message,
                user_id,
                conv.id,
                role="user",
                content=request.message,
                status="running",
            )
        else:
            conversation_id = request.conversation_id or str(uuid.uuid4())

        max_iterations = min(
            request.max_iterations or self._settings.AGENT_MAX_ITERATIONS,
            self._settings.AGENT_MAX_ITERATIONS,
        )

        run_registry = await self._build_run_tool_registry()
        llm = self._llm_factory(self._settings)
        resolved_system = await self._build_system_prompt(
            base_instruction=request.system_instruction,
            user_id=user_id,
            query=request.message,
            summary=conv.summary if conv is not None else None,
        )
        graph = build_agent_graph(
            llm=llm,
            tool_registry=run_registry,
            settings=self._settings,
            system_instruction=resolved_system,
            checkpointer=self._checkpointer,
            rate_limiter_provider=self._rate_limiter_provider,
        )

        if self._checkpointer is not None:
            thread_id = make_thread_id(uid, conversation_id)
            config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
            prior_tuple = await self._checkpointer.aget_tuple(config)
            prior_values = (
                prior_tuple.checkpoint.get("channel_values") or {}
                if prior_tuple is not None
                else {}
            )
            prior_msg_count = len(prior_values.get("messages") or [])
            prior_log_count = len(prior_values.get("tool_calls_log") or [])
            initial_state: AgentState = {
                "messages": [HumanMessage(content=request.message)],
                "user_id": uid,
                "conversation_id": conversation_id,
                "iteration_count": 0,
                "max_iterations": max_iterations,
                "tool_calls_log": [],
                "pending_approval": None,
                "status": "running",
                "error_code": None,
                "error_message": None,
            }
            token = agent_user_id_ctx.set(uid)
            try:
                final_state = await graph.ainvoke(initial_state, config=config)
            finally:
                agent_user_id_ctx.reset(token)

            return await self._finalize_graph_result(
                final_state=dict(final_state),
                user_id=user_id,
                conversation_id=conversation_id,
                checkpoint_thread_id=thread_id,
                prior_msg_count=prior_msg_count,
                prior_log_count=prior_log_count,
                prior_iter_count=0,
            )

        prior_history = self._context_store.get_history(uid, conversation_id)
        initial_messages: list[BaseMessage] = [
            *_history_to_messages(prior_history),
            HumanMessage(content=request.message),
        ]
        initial_state_no_ckpt: AgentState = {
            "messages": initial_messages,
            "user_id": uid,
            "conversation_id": conversation_id,
            "iteration_count": 0,
            "max_iterations": max_iterations,
            "tool_calls_log": [],
            "pending_approval": None,
            "status": "running",
            "error_code": None,
            "error_message": None,
        }

        token = agent_user_id_ctx.set(uid)
        try:
            with self._context_store.pin_conversation(uid, conversation_id):
                final_state = await graph.ainvoke(initial_state_no_ckpt)
        finally:
            agent_user_id_ctx.reset(token)

        response = await self._finalize_graph_result(
            final_state=dict(final_state),
            user_id=user_id,
            conversation_id=conversation_id,
            checkpoint_thread_id=None,
            prior_msg_count=len(prior_history),
            prior_log_count=0,
            prior_iter_count=0,
        )
        if response.status in {"completed", "max_iterations_reached"} and response.message:
            self._context_store.append_turn(
                user_id=uid,
                conversation_id=conversation_id,
                user_message=request.message,
                assistant_message=response.message,
            )
        return response

    async def resume_after_approval_batch(
        self,
        *,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        checkpoint_thread_id: str,
        batch_decisions: list[dict[str, Any]],
        initial_gemini_reservation: RateLimitReservation | None = None,
    ) -> AgentRunResponse:
        """Resume an interrupted LangGraph conversation checkpoint after approval decisions."""
        if self._checkpointer is None:
            raise BadRequestError("Persistent checkpointing is not enabled.")

        uid = str(user_id)
        conv_str = str(conversation_id)
        expected_thread = make_thread_id(uid, conv_str)
        if checkpoint_thread_id != expected_thread:
            raise BadRequestError("Checkpoint thread does not belong to user conversation.")

        summary: str | None = None
        if self._conversation_service is not None:
            conv = await asyncio.to_thread(
                self._conversation_service.get_conversation,
                user_id,
                conversation_id,
            )
            summary = conv.summary

        config: RunnableConfig = {"configurable": {"thread_id": checkpoint_thread_id}}
        prior_tuple = await self._checkpointer.aget_tuple(config)
        if prior_tuple is None:
            raise BadRequestError("No interrupted checkpoint exists for this conversation.")

        prior_values = prior_tuple.checkpoint.get("channel_values") or {}
        prior_msg_count = len(prior_values.get("messages") or [])
        prior_log_count = len(prior_values.get("tool_calls_log") or [])
        prior_iter_count = int(prior_values.get("iteration_count", 0))

        last_human = next(
            (
                _extract_message_text(m.content)
                for m in reversed(prior_values.get("messages") or [])
                if isinstance(m, HumanMessage)
            ),
            "",
        )

        run_registry = await self._build_run_tool_registry()
        llm = self._llm_factory(self._settings)
        resolved_system = await self._build_system_prompt(
            base_instruction=None,
            user_id=user_id,
            query=last_human,
            summary=summary,
        )
        graph = build_agent_graph(
            llm=llm,
            tool_registry=run_registry,
            settings=self._settings,
            system_instruction=resolved_system,
            checkpointer=self._checkpointer,
            rate_limiter_provider=self._rate_limiter_provider,
            initial_gemini_reservation=initial_gemini_reservation,
        )

        token = agent_user_id_ctx.set(uid)
        try:
            final_state = await graph.ainvoke(
                Command(resume={"decisions": batch_decisions}),
                config=config,
            )
        finally:
            agent_user_id_ctx.reset(token)

        return await self._finalize_graph_result(
            final_state=dict(final_state),
            user_id=user_id,
            conversation_id=conv_str,
            checkpoint_thread_id=checkpoint_thread_id,
            prior_msg_count=prior_msg_count,
            prior_log_count=prior_log_count,
            prior_iter_count=prior_iter_count,
        )

