"""Safe built-in demonstration tools for the Phase 5 LangGraph agent engine."""

import ast
from datetime import datetime, timezone
import json
import operator
from typing import TYPE_CHECKING, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from app.services.analytics_db_service import AnalyticsDBService
    from app.services.nl_to_sql_service import NLToSQLService
    from app.services.rag_service import RAGService

_MAX_EXPRESSION_LENGTH = 256
_MAX_AST_NODES = 64
_MAX_EXPONENT = 100
_MAX_MAGNITUDE = 1e15

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST, counter: list[int]) -> int | float:
    """Safely evaluate a strictly whitelisted arithmetic AST node."""
    counter[0] += 1
    if counter[0] > _MAX_AST_NODES:
        raise ValueError("Expression is too complex.")

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, counter)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric literals are allowed.")
        if abs(node.value) > _MAX_MAGNITUDE:
            raise ValueError("Numeric literal exceeds allowed magnitude.")
        return node.value

    if isinstance(node, ast.UnaryOp):
        unary_fn = _UNARY_OPERATORS.get(type(node.op))
        if unary_fn is None:
            raise ValueError("Unsupported unary operator.")
        operand = _eval_ast_node(node.operand, counter)
        return unary_fn(operand)

    if isinstance(node, ast.BinOp):
        bin_fn = _BINARY_OPERATORS.get(type(node.op))
        if bin_fn is None:
            raise ValueError("Unsupported arithmetic operator.")
        left = _eval_ast_node(node.left, counter)
        right = _eval_ast_node(node.right, counter)

        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero is not allowed.")
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent magnitude cannot exceed {_MAX_EXPONENT}.")

        result = bin_fn(left, right)
        if isinstance(result, complex) or abs(result) > _MAX_MAGNITUDE:
            raise ValueError("Arithmetic result exceeds allowed bounds.")
        return result

    raise ValueError("Unsupported syntax in arithmetic expression.")


def evaluate_arithmetic_expression(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely without `eval()`."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Arithmetic expression must not be empty.")
    if len(cleaned) > _MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds {_MAX_EXPRESSION_LENGTH} characters.")

    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid arithmetic expression syntax.") from exc

    result = _eval_ast_node(parsed, [0])
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(round(result, 10) if isinstance(result, float) else result)


class CalculatorInput(BaseModel):
    """Input schema for the safe arithmetic calculator tool."""

    expression: str = Field(
        description=(
            "A basic arithmetic expression using numbers and +, -, *, /, //, %, ** "
            "and parentheses, e.g. '(1250 * 0.15) + 300'."
        ),
        min_length=1,
        max_length=_MAX_EXPRESSION_LENGTH,
    )


@tool("calculator", args_schema=CalculatorInput)
def calculator_tool(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely using +, -, *, /, //, %, **, and parentheses."""
    return evaluate_arithmetic_expression(expression)


class CurrentDatetimeInput(BaseModel):
    """Input schema for retrieving the current date and time."""

    timezone_name: str = Field(
        default="UTC",
        description="Optional IANA timezone name such as 'UTC', 'America/New_York', or 'Asia/Kolkata'.",
        min_length=1,
        max_length=64,
    )


@tool("current_datetime", args_schema=CurrentDatetimeInput)
def current_datetime_tool(timezone_name: str = "UTC") -> str:
    """Return the current date, time, day of week, and ISO-8601 timestamp for a valid IANA timezone."""
    tz_clean = timezone_name.strip() or "UTC"
    try:
        tz = ZoneInfo(tz_clean)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown IANA timezone: '{tz_clean}'.") from exc

    now = datetime.now(tz)
    return json.dumps(
        {
            "timezone": tz_clean,
            "iso_timestamp": now.isoformat(),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "day_of_week": now.strftime("%A"),
        }
    )


class DemoSummaryNoticeInput(BaseModel):
    """Input schema for the simulation-only HITL demo approval tool."""

    recipient_group: str = Field(
        min_length=1,
        max_length=100,
        description="Target team or distribution label, e.g. 'finance_team' or 'leadership'.",
    )
    summary_title: str = Field(
        min_length=1,
        max_length=160,
        description="Short title of the simulated executive summary notice.",
    )


@tool("demo_send_summary_notice", args_schema=DemoSummaryNoticeInput)
def demo_send_summary_notice_tool(recipient_group: str, summary_title: str) -> str:
    """Simulate dispatching an internal summary notice without sending real emails, network calls, or mutations."""
    clean_group = recipient_group.strip()
    clean_title = summary_title.strip()
    if not clean_group or not clean_title:
        raise ValueError("Both recipient_group and summary_title must be non-empty.")

    return json.dumps(
        {
            "simulated": True,
            "status": "notice_simulated",
            "recipient_group": clean_group,
            "summary_title": clean_title,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "message": (
                f"Simulated notice '{clean_title}' prepared for '{clean_group}'. "
                "No external email, network request, or database mutation was performed."
            ),
        }
    )


def create_default_tool_registry(
    *,
    analytics_db: "AnalyticsDBService | None" = None,
    nl_to_sql: "NLToSQLService | None" = None,
    rag_service: "RAGService | None" = None,
    bi_timeout_seconds: float = 15.0,
    rag_timeout_seconds: float = 30.0,
    include_demo_approval_tool: bool = False,
) -> ToolRegistry:
    """Build the default ToolRegistry containing safe built-in, BI, and optional RAG tools."""
    registry = ToolRegistry()
    registry.register(
        calculator_tool,
        category="math",
        requires_approval=False,
        timeout_seconds=5.0,
    )
    registry.register(
        current_datetime_tool,
        category="utility",
        requires_approval=False,
        timeout_seconds=5.0,
    )
    if analytics_db is not None and nl_to_sql is not None:
        from app.tools.bi_tools import register_bi_tools

        register_bi_tools(
            registry=registry,
            analytics_db=analytics_db,
            nl_to_sql=nl_to_sql,
            query_timeout_seconds=bi_timeout_seconds,
        )
    if rag_service is not None:
        from app.tools.rag_tools import register_rag_tools

        register_rag_tools(
            registry=registry,
            rag_service=rag_service,
            timeout_seconds=rag_timeout_seconds,
        )
    if include_demo_approval_tool:
        registry.register(
            demo_send_summary_notice_tool,
            category="demo_hitl",
            requires_approval=True,
            timeout_seconds=5.0,
        )
    return registry

