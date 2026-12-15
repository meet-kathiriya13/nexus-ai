"""LangGraph state definition for NEXUS AI autonomous agent execution."""

import operator
from typing import Annotated, Any, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Typed state passed between LangGraph agent, router, tool, and approval nodes."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_id: str
    conversation_id: str
    iteration_count: int
    max_iterations: int
    tool_calls_log: Annotated[list[dict[str, Any]], operator.add]
    pending_approval: dict[str, Any] | None
    status: str
    error_code: str | None
    error_message: str | None

