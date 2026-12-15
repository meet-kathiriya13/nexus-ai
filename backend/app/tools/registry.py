"""Bounded, validation-aware tool registry for NEXUS AI LangGraph agents."""

import asyncio
from dataclasses import dataclass
import time
from typing import Any

from langchain_core.tools import BaseTool
from pydantic import ValidationError

from app.core.exceptions import NexusAIError, RateLimitError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ToolMetadata:
    """Governance and discovery metadata for a registered agent tool."""

    name: str
    description: str
    category: str = "general"
    requires_approval: bool = False
    timeout_seconds: float = 10.0


@dataclass(frozen=True)
class ToolExecutionResult:
    """Structured result emitted by executing a tool through ToolRegistry."""

    tool_name: str
    call_id: str
    arguments: dict[str, Any]
    output: str
    status: str  # "success" | "error"
    duration_ms: float


class ToolRegistry:
    """Central registry controlling which tools the agent can discover and execute."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._metadata: dict[str, ToolMetadata] = {}

    def register(
        self,
        tool: BaseTool,
        *,
        category: str = "general",
        requires_approval: bool = False,
        timeout_seconds: float = 10.0,
    ) -> None:
        """Register a LangChain BaseTool with governance metadata."""
        if not tool.name or not tool.name.strip():
            raise ValueError("Tool name must not be empty.")
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")

        self._tools[tool.name] = tool
        self._metadata[tool.name] = ToolMetadata(
            name=tool.name,
            description=tool.description or "",
            category=category,
            requires_approval=requires_approval,
            timeout_seconds=max(timeout_seconds, 0.5),
        )

    def get(self, name: str) -> BaseTool | None:
        """Retrieve a registered tool by name."""
        return self._tools.get(name)

    def get_metadata(self, name: str) -> ToolMetadata | None:
        """Retrieve governance metadata for a registered tool."""
        return self._metadata.get(name)

    def requires_approval(self, name: str) -> bool:
        """Return True if the named tool requires human-in-the-loop authorization."""
        meta = self._metadata.get(name)
        return bool(meta and meta.requires_approval)

    def list_tools(self) -> list[BaseTool]:
        """Return all registered LangChain tools in registration order."""
        return list(self._tools.values())

    def list_metadata(self) -> list[ToolMetadata]:
        """Return metadata for all registered tools."""
        return list(self._metadata.values())

    def clone(self) -> "ToolRegistry":
        """Create a shallow copy of this registry for per-run dynamic tool augmentation."""
        copied = ToolRegistry()
        copied._tools = dict(self._tools)
        copied._metadata = dict(self._metadata)
        return copied

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        call_id: str = "",
    ) -> ToolExecutionResult:
        """Safely invoke a registered tool with timeout and exception containment."""
        safe_args = dict(arguments) if isinstance(arguments, dict) else {}
        tool = self._tools.get(name)
        meta = self._metadata.get(name)

        if tool is None or meta is None:
            logger.warning("Agent requested unregistered tool", extra={"tool_name": name})
            return ToolExecutionResult(
                tool_name=name,
                call_id=call_id,
                arguments=safe_args,
                output=f"Error: Tool '{name}' is not available.",
                status="error",
                duration_ms=0.0,
            )

        started_at = time.perf_counter()
        try:
            raw_result = await asyncio.wait_for(
                tool.ainvoke(safe_args),
                timeout=meta.timeout_seconds,
            )
            duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
            output_text = str(raw_result)
            logger.info(
                "Executed agent tool",
                extra={
                    "tool_name": name,
                    "status": "success",
                    "duration_ms": duration_ms,
                },
            )
            return ToolExecutionResult(
                tool_name=name,
                call_id=call_id,
                arguments=safe_args,
                output=output_text,
                status="success",
                duration_ms=duration_ms,
            )
        except (asyncio.TimeoutError, TimeoutError):
            duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
            logger.warning(
                "Agent tool timed out",
                extra={"tool_name": name, "timeout_seconds": meta.timeout_seconds},
            )
            return ToolExecutionResult(
                tool_name=name,
                call_id=call_id,
                arguments=safe_args,
                output=f"Error: Tool '{name}' timed out after {meta.timeout_seconds}s.",
                status="error",
                duration_ms=duration_ms,
            )
        except RateLimitError:
            raise
        except NexusAIError as exc:
            duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
            logger.info(
                "Agent tool rejected request cleanly",
                extra={"tool_name": name, "error_code": exc.error_code},
            )
            return ToolExecutionResult(
                tool_name=name,
                call_id=call_id,
                arguments=safe_args,
                output=f"Error: {exc.message}",
                status="error",
                duration_ms=duration_ms,
            )
        except (ValidationError, ValueError, ZeroDivisionError) as exc:
            duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
            logger.info(
                "Agent tool rejected invalid input",
                extra={"tool_name": name, "error_type": type(exc).__name__},
            )
            return ToolExecutionResult(
                tool_name=name,
                call_id=call_id,
                arguments=safe_args,
                output=f"Error: {exc}",
                status="error",
                duration_ms=duration_ms,
            )
        except Exception:
            duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
            logger.exception("Unexpected error during agent tool execution", extra={"tool_name": name})
            return ToolExecutionResult(
                tool_name=name,
                call_id=call_id,
                arguments=safe_args,
                output=f"Error: Tool '{name}' failed due to an internal error.",
                status="error",
                duration_ms=duration_ms,
            )

