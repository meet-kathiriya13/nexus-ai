"""Adapts MCP-discovered tools into schema-validated LangChain StructuredTools."""

from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model

from app.core.exceptions import BadRequestError
from app.mcp.client_manager import MCPClientManager
from app.schemas.mcp import MCPToolInfoResponse

_JSON_TYPE_MAP: dict[str, type[Any]] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}


def build_pydantic_args_schema(
    model_name: str,
    input_schema: dict[str, Any],
) -> type[BaseModel]:
    """Convert an MCP JSON Schema object into a Pydantic v2 BaseModel for LangChain."""
    properties = input_schema.get("properties") or {}
    required = set(input_schema.get("required") or [])
    fields: dict[str, tuple[Any, Any]] = {}

    if isinstance(properties, dict):
        for prop_name, prop_def in properties.items():
            if not isinstance(prop_def, dict):
                continue
            raw_type = prop_def.get("type")
            if isinstance(raw_type, list):
                non_null = [t for t in raw_type if t != "null"]
                raw_type = non_null[0] if non_null else "string"
            py_type = _JSON_TYPE_MAP.get(str(raw_type), Any)
            desc = str(prop_def.get("description", ""))

            if prop_name in required:
                fields[prop_name] = (py_type, Field(description=desc))
            else:
                default_val = prop_def.get("default", None)
                fields[prop_name] = (
                    py_type | None,
                    Field(default=default_val, description=desc),
                )

    return create_model(model_name, **fields)  # type: ignore[call-overload]


def convert_mcp_tool_to_langchain(
    tool_info: MCPToolInfoResponse,
    client_manager: MCPClientManager,
) -> StructuredTool:
    """Wrap an MCP-discovered tool as a bounded async LangChain StructuredTool."""
    args_model = build_pydantic_args_model(tool_info)

    async def _invoke_mcp_tool(**kwargs: Any) -> str:
        cleaned_args = {k: v for k, v in kwargs.items() if v is not None}
        result = await client_manager.call_tool(
            server_id=tool_info.server_id,
            tool_name=tool_info.name,
            arguments=cleaned_args,
        )
        if result.is_error:
            raise BadRequestError(result.output or "MCP tool returned an error.")
        return result.output

    description = (
        f"[MCP:{tool_info.server_id}] {tool_info.description}".strip()
        or f"MCP tool '{tool_info.name}' from '{tool_info.server_id}'."
    )
    return StructuredTool.from_function(
        coroutine=_invoke_mcp_tool,
        name=tool_info.agent_tool_name,
        description=description,
        args_schema=args_model,
    )


def build_pydantic_args_model(tool_info: MCPToolInfoResponse) -> type[BaseModel]:
    """Build a unique Pydantic args schema class name for an MCPToolInfoResponse."""
    safe_cls_name = f"MCPArgs_{tool_info.agent_tool_name}"
    return build_pydantic_args_schema(safe_cls_name, tool_info.input_schema)

