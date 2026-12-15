"""Secure MCP client manager handling server connections, discovery, and tool calls."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import re
import time
from typing import Any

import ipaddress
from urllib.parse import urlparse

import httpcore
import httpx
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session

from app.core.config import Settings
from app.core.exceptions import (
    AITimeoutError,
    BadRequestError,
    ForbiddenError,
    NexusAIError,
    NotFoundError,
    ServiceUnavailableError,
)
from app.core.logging import get_logger
from app.mcp.policy import (
    DnsResolver,
    MCPPolicyValidator,
    MCPServerConfig,
    parse_external_server_configs,
)


class SSRFGuardedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Custom httpcore network backend performing connection-time DNS validation and literal-IP pinning."""

    def __init__(
        self,
        *,
        policy: MCPPolicyValidator,
        scheme: str = "https",
        inner_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self._policy = policy
        self._scheme = scheme
        self._inner_backend = inner_backend or httpcore.AutoBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        """Validate target host at connect time, verify all resolved IPs, and connect to a literal IP."""
        validated_ips = self._policy.resolve_and_validate_http_target(
            host,
            port,
            scheme=self._scheme,
        )
        last_exc: Exception | None = None
        for literal_ip in validated_ips:
            # Ensure only a canonical validated IP literal ever reaches the socket backend.
            canonical_ip = ipaddress.ip_address(literal_ip).compressed
            try:
                return await self._inner_backend.connect_tcp(
                    host=canonical_ip,
                    port=port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except NexusAIError:
                raise
            except (OSError, TimeoutError, asyncio.TimeoutError) as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise ForbiddenError("No validated destination IP available for MCP TCP connection.")

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        """Unix domain sockets are never permitted for Streamable HTTP MCP connections."""
        raise ForbiddenError("Unix domain sockets are forbidden for HTTP MCP servers.")

    async def sleep(self, seconds: float) -> None:
        await self._inner_backend.sleep(seconds)


class SSRFGuardedAsyncHTTPTransport(httpx.AsyncHTTPTransport):
    """HTTPX AsyncHTTPTransport wired to SSRFGuardedNetworkBackend without env/proxy trust."""

    def __init__(
        self,
        *,
        network_backend: SSRFGuardedNetworkBackend,
        limits: httpx.Limits | None = None,
        retries: int = 0,
    ) -> None:
        resolved_limits = limits or httpx.Limits(max_connections=10, max_keepalive_connections=5)
        super().__init__(
            verify=True,
            trust_env=False,
            http1=True,
            http2=False,
            limits=resolved_limits,
            retries=retries,
        )
        ssl_context = getattr(self._pool, "_ssl_context", None)
        if ssl_context is None:
            ssl_context = httpx.create_ssl_context(verify=True, trust_env=False)
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context,
            max_connections=resolved_limits.max_connections,
            max_keepalive_connections=resolved_limits.max_keepalive_connections,
            keepalive_expiry=resolved_limits.keepalive_expiry,
            http1=True,
            http2=False,
            retries=retries,
            network_backend=network_backend,
        )


def create_guarded_mcp_http_client(
    *,
    policy: MCPPolicyValidator,
    url: str,
    connect_timeout: float,
    read_timeout: float,
    inner_network_backend: httpcore.AsyncNetworkBackend | None = None,
) -> httpx.AsyncClient:
    """Create an SSRF-guarded httpx.AsyncClient with redirects, env proxies, and DNS rebinding blocked."""
    scheme = (urlparse(url).scheme or "https").lower()
    guarded_backend = SSRFGuardedNetworkBackend(
        policy=policy,
        scheme=scheme,
        inner_backend=inner_network_backend,
    )
    transport = SSRFGuardedAsyncHTTPTransport(
        network_backend=guarded_backend,
        retries=0,
    )
    timeout = httpx.Timeout(
        connect=connect_timeout,
        read=read_timeout,
        write=connect_timeout,
        pool=connect_timeout,
    )
    return httpx.AsyncClient(
        transport=transport,
        timeout=timeout,
        follow_redirects=False,
        max_redirects=0,
        trust_env=False,
    )


def _extract_ssrf_or_timeout_error(exc: BaseException) -> NexusAIError | None:
    """Extract security policy, redirect, or timeout errors from ExceptionGroups and wrapped causes."""
    if isinstance(exc, (ForbiddenError, BadRequestError, AITimeoutError)):
        return exc
    if isinstance(exc, httpx.TooManyRedirects):
        return ForbiddenError("HTTP redirects are not permitted for MCP servers.")
    if isinstance(exc, httpx.HTTPStatusError) and 300 <= exc.response.status_code < 400:
        return ForbiddenError("HTTP redirects are not permitted for MCP servers.")
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException)):
        return AITimeoutError("Timed out during HTTP MCP communication.")
    nested = getattr(exc, "exceptions", None)
    if nested:
        for child in nested:
            found = _extract_ssrf_or_timeout_error(child)
            if found is not None:
                return found
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause is not None and cause is not exc:
        return _extract_ssrf_or_timeout_error(cause)
    return None
from app.schemas.mcp import (
    MCPPromptInfoResponse,
    MCPResourceInfoResponse,
    MCPServerHealthResponse,
    MCPServerInfoResponse,
    MCPToolInfoResponse,
)

logger = get_logger(__name__)

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_]+")


def make_agent_tool_name(server_id: str, tool_name: str) -> str:
    """Build a deterministic, collision-free LangChain tool identifier for an MCP tool."""
    clean_server = _SAFE_NAME_RE.sub("_", server_id.strip().lower()).strip("_")
    clean_tool = _SAFE_NAME_RE.sub("_", tool_name.strip()).strip("_")
    return f"mcp__{clean_server}__{clean_tool}"


@dataclass(frozen=True)
class MCPToolCallResult:
    """Normalized result returned from an MCP tool execution."""

    server_id: str
    tool_name: str
    output: str
    is_error: bool
    duration_ms: float


def _contains_timeout(exc: BaseException) -> bool:
    """Detect TimeoutError even when wrapped in an AnyIO ExceptionGroup."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, AITimeoutError)):
        return True
    sub_exceptions = getattr(exc, "exceptions", None)
    if sub_exceptions:
        return any(_contains_timeout(sub) for sub in sub_exceptions)
    cause = exc.__cause__ or exc.__context__
    if cause is not None and cause is not exc:
        return _contains_timeout(cause)
    return False


class MCPClientManager:
    """Manages allowlisted MCP server connections, discovery, and bounded execution."""

    def __init__(
        self,
        *,
        settings: Settings,
        internal_server: FastMCP | None = None,
        extra_servers: list[MCPServerConfig] | None = None,
        session_overrides: dict[str, Callable[[], Any]] | None = None,
        dns_resolver: DnsResolver | None = None,
        http_network_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self._settings = settings
        self._policy = MCPPolicyValidator(settings, dns_resolver=dns_resolver)
        self._http_network_backend = http_network_backend
        self._internal_server = internal_server
        self._session_overrides = dict(session_overrides or {})
        self._servers: dict[str, MCPServerConfig] = {}

        if settings.MCP_INTERNAL_SERVER_ENABLED and internal_server is not None:
            internal_id = settings.MCP_SERVER_NAME.strip().lower()
            self._servers[internal_id] = MCPServerConfig(
                server_id=internal_id,
                transport="in_memory",
                description="NEXUS AI internal business operations MCP server.",
                enabled=True,
                is_external=False,
                approved=True,
            )

        for cfg in parse_external_server_configs(settings):
            self._servers[cfg.server_id] = cfg

        for cfg in extra_servers or []:
            self._servers[cfg.server_id.lower()] = cfg

    @property
    def policy(self) -> MCPPolicyValidator:
        """Return the MCPPolicyValidator governing this client manager."""
        return self._policy

    def register_session_override(
        self,
        server_id: str,
        config: MCPServerConfig,
        session_cm_factory: Callable[[], Any],
    ) -> None:
        """Register a test or custom MCP server session factory subject to full policy checks."""
        sid = server_id.strip().lower()
        self._servers[sid] = config
        self._session_overrides[sid] = session_cm_factory

    def _get_server_config(self, server_id: str) -> MCPServerConfig:
        sid = server_id.strip().lower()
        cfg = self._servers.get(sid)
        if cfg is None:
            raise NotFoundError(f"MCP server '{server_id}' is not configured.")
        return cfg

    def list_servers(self) -> list[MCPServerInfoResponse]:
        """List configured MCP servers along with allowlist and approval status."""
        items: list[MCPServerInfoResponse] = []
        for cfg in self._servers.values():
            items.append(
                MCPServerInfoResponse(
                    server_id=cfg.server_id,
                    transport=cfg.transport,
                    description=cfg.description,
                    is_external=cfg.is_external,
                    enabled=cfg.enabled,
                    allowed=self._policy.is_allowed_server(cfg.server_id),
                    approved=self._policy.is_approved_server(cfg),
                )
            )
        return items

    @asynccontextmanager
    async def open_session(self, server_id: str) -> AsyncIterator[ClientSession]:
        """Open a policy-validated, timeout-bounded MCP ClientSession."""
        cfg = self._get_server_config(server_id)
        self._policy.validate_connection(cfg)
        connect_timeout = self._settings.MCP_CONNECT_TIMEOUT_SECONDS

        if cfg.server_id in self._session_overrides:
            cm_factory = self._session_overrides[cfg.server_id]
            try:
                async with cm_factory() as session:
                    await asyncio.wait_for(session.initialize(), timeout=connect_timeout)
                    yield session
            except NexusAIError:
                raise
            except BaseException as exc:
                if _contains_timeout(exc):
                    raise AITimeoutError(
                        f"Timed out communicating with MCP server '{cfg.server_id}'."
                    ) from exc
                logger.warning(
                    "MCP session failed",
                    extra={"server_id": cfg.server_id, "error_type": type(exc).__name__},
                )
                raise ServiceUnavailableError(
                    f"Unable to communicate with MCP server '{cfg.server_id}'."
                ) from exc
            return

        if cfg.transport == "in_memory":
            if self._internal_server is None:
                raise ServiceUnavailableError("Internal MCP server is not initialized.")
            try:
                async with create_connected_server_and_client_session(
                    self._internal_server
                ) as session:
                    yield session
            except Exception as exc:
                logger.warning(
                    "Internal MCP session failed",
                    extra={"server_id": cfg.server_id, "error_type": type(exc).__name__},
                )
                raise ServiceUnavailableError("Internal MCP server session failed.") from exc
            return

        if cfg.transport == "stdio":
            params = StdioServerParameters(
                command=cfg.command or "",
                args=list(cfg.args),
                env=self._policy.build_safe_env(cfg) or None,
            )
            try:
                async with stdio_client(params) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await asyncio.wait_for(session.initialize(), timeout=connect_timeout)
                        yield session
            except (asyncio.TimeoutError, TimeoutError) as exc:
                raise AITimeoutError(
                    f"Timed out connecting to stdio MCP server '{cfg.server_id}'."
                ) from exc
            except Exception as exc:
                logger.warning(
                    "Stdio MCP connection failed",
                    extra={"server_id": cfg.server_id, "error_type": type(exc).__name__},
                )
                raise ServiceUnavailableError(
                    f"Unable to connect to MCP server '{cfg.server_id}'."
                ) from exc
            return

        if cfg.transport == "streamable_http":
            read_timeout = max(connect_timeout, float(self._settings.MCP_TOOL_TIMEOUT_SECONDS))
            guarded_client = create_guarded_mcp_http_client(
                policy=self._policy,
                url=cfg.url or "",
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                inner_network_backend=self._http_network_backend,
            )
            try:
                async with guarded_client:
                    async with streamable_http_client(
                        cfg.url or "",
                        http_client=guarded_client,
                    ) as (read_stream, write_stream, _):
                        async with ClientSession(read_stream, write_stream) as session:
                            await asyncio.wait_for(session.initialize(), timeout=connect_timeout)
                            yield session
            except NexusAIError:
                raise
            except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException) as exc:
                raise AITimeoutError(
                    f"Timed out connecting to HTTP MCP server '{cfg.server_id}'."
                ) from exc
            except Exception as exc:
                extracted = _extract_ssrf_or_timeout_error(exc)
                if extracted is not None:
                    if isinstance(extracted, AITimeoutError):
                        raise AITimeoutError(
                            f"Timed out connecting to HTTP MCP server '{cfg.server_id}'."
                        ) from exc
                    raise extracted from exc
                logger.warning(
                    "HTTP MCP connection failed",
                    extra={"server_id": cfg.server_id, "error_type": type(exc).__name__},
                )
                raise ServiceUnavailableError(
                    f"Unable to connect to MCP server '{cfg.server_id}'."
                ) from exc
            return

        raise BadRequestError(f"Unsupported MCP transport '{cfg.transport}'.")

    def _target_server_ids(self, server_id: str | None) -> list[str]:
        """Return permitted server IDs to inspect (or enforce policy for an explicit ID)."""
        if server_id is not None:
            cfg = self._get_server_config(server_id)
            self._policy.validate_connection(cfg)
            return [cfg.server_id]

        permitted: list[str] = []
        for cfg in self._servers.values():
            try:
                self._policy.validate_connection(cfg)
                permitted.append(cfg.server_id)
            except NexusAIError:
                continue
        return permitted

    async def discover_tools(
        self,
        *,
        server_id: str | None = None,
        external_only: bool = False,
    ) -> list[MCPToolInfoResponse]:
        """Discover permitted tools from allowed and approved MCP servers."""
        discovered: list[MCPToolInfoResponse] = []
        for sid in self._target_server_ids(server_id):
            cfg = self._servers[sid]
            if external_only and not cfg.is_external:
                continue
            try:
                async with self.open_session(sid) as session:
                    resp = await asyncio.wait_for(
                        session.list_tools(),
                        timeout=self._settings.MCP_CONNECT_TIMEOUT_SECONDS,
                    )
                for tool in getattr(resp, "tools", None) or []:
                    if cfg.approved_tools is not None and tool.name not in cfg.approved_tools:
                        continue
                    discovered.append(
                        MCPToolInfoResponse(
                            server_id=sid,
                            agent_tool_name=make_agent_tool_name(sid, tool.name),
                            name=tool.name,
                            description=str(tool.description or ""),
                            input_schema=dict(getattr(tool, "inputSchema", None) or {}),
                            is_external=cfg.is_external,
                        )
                    )
            except NexusAIError:
                if server_id is not None:
                    raise
                logger.warning("Skipped unreachable MCP server during tool discovery", extra={"server_id": sid})
        return discovered

    async def discover_resources(self, *, server_id: str | None = None) -> list[MCPResourceInfoResponse]:
        """Discover non-sensitive resources exposed by allowed and approved MCP servers."""
        resources: list[MCPResourceInfoResponse] = []
        for sid in self._target_server_ids(server_id):
            try:
                async with self.open_session(sid) as session:
                    resp = await asyncio.wait_for(
                        session.list_resources(),
                        timeout=self._settings.MCP_CONNECT_TIMEOUT_SECONDS,
                    )
                for res in getattr(resp, "resources", None) or []:
                    resources.append(
                        MCPResourceInfoResponse(
                            server_id=sid,
                            uri=str(res.uri),
                            name=str(res.name or res.uri),
                            description=str(getattr(res, "description", "") or ""),
                            mime_type=getattr(res, "mimeType", None),
                        )
                    )
            except NexusAIError:
                if server_id is not None:
                    raise
                logger.warning("Skipped unreachable MCP server during resource discovery", extra={"server_id": sid})
        return resources

    async def read_resource(self, *, server_id: str, uri: str) -> str:
        """Read a resource from an allowed and approved MCP server safely."""
        cfg = self._get_server_config(server_id)
        async with self.open_session(cfg.server_id) as session:
            resp = await asyncio.wait_for(
                session.read_resource(uri),  # type: ignore[arg-type]
                timeout=self._settings.MCP_TOOL_TIMEOUT_SECONDS,
            )
        contents = getattr(resp, "contents", None) or []
        parts = [str(getattr(item, "text", "") or "") for item in contents]
        combined = "\n".join(p for p in parts if p).strip()
        return self._policy.sanitize_tool_output(
            combined,
            server_id=cfg.server_id,
            is_external=cfg.is_external,
        )

    async def discover_prompts(self, *, server_id: str | None = None) -> list[MCPPromptInfoResponse]:
        """Discover prompt templates exposed by allowed and approved MCP servers."""
        prompts: list[MCPPromptInfoResponse] = []
        for sid in self._target_server_ids(server_id):
            try:
                async with self.open_session(sid) as session:
                    resp = await asyncio.wait_for(
                        session.list_prompts(),
                        timeout=self._settings.MCP_CONNECT_TIMEOUT_SECONDS,
                    )
                for pr in getattr(resp, "prompts", None) or []:
                    arg_names = [
                        str(arg.name) for arg in (getattr(pr, "arguments", None) or [])
                    ]
                    prompts.append(
                        MCPPromptInfoResponse(
                            server_id=sid,
                            name=str(pr.name),
                            description=str(getattr(pr, "description", "") or ""),
                            arguments=arg_names,
                        )
                    )
            except NexusAIError:
                if server_id is not None:
                    raise
                logger.warning("Skipped unreachable MCP server during prompt discovery", extra={"server_id": sid})
        return prompts

    async def check_server_health(self, server_id: str) -> MCPServerHealthResponse:
        """Check connection health and capabilities for a configured MCP server."""
        cfg = self._get_server_config(server_id)
        checked_at = datetime.now(timezone.utc)

        if not cfg.enabled:
            return MCPServerHealthResponse(
                server_id=cfg.server_id,
                status="disabled",
                transport=cfg.transport,
                is_external=cfg.is_external,
                detail="MCP server is disabled in configuration.",
                checked_at=checked_at,
            )

        try:
            self._policy.validate_connection(cfg)
        except ForbiddenError as exc:
            return MCPServerHealthResponse(
                server_id=cfg.server_id,
                status="unapproved",
                transport=cfg.transport,
                is_external=cfg.is_external,
                detail=exc.message,
                checked_at=checked_at,
            )

        started = time.perf_counter()
        try:
            async with self.open_session(cfg.server_id) as session:
                tools_resp = await asyncio.wait_for(
                    session.list_tools(),
                    timeout=self._settings.MCP_CONNECT_TIMEOUT_SECONDS,
                )
                res_resp = await asyncio.wait_for(
                    session.list_resources(),
                    timeout=self._settings.MCP_CONNECT_TIMEOUT_SECONDS,
                )
                prompts_resp = await asyncio.wait_for(
                    session.list_prompts(),
                    timeout=self._settings.MCP_CONNECT_TIMEOUT_SECONDS,
                )
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return MCPServerHealthResponse(
                server_id=cfg.server_id,
                status="healthy",
                transport=cfg.transport,
                is_external=cfg.is_external,
                tools_count=len(getattr(tools_resp, "tools", None) or []),
                resources_count=len(getattr(res_resp, "resources", None) or []),
                prompts_count=len(getattr(prompts_resp, "prompts", None) or []),
                latency_ms=latency_ms,
                checked_at=checked_at,
            )
        except (AITimeoutError, ServiceUnavailableError) as exc:
            return MCPServerHealthResponse(
                server_id=cfg.server_id,
                status="unreachable",
                transport=cfg.transport,
                is_external=cfg.is_external,
                detail=exc.message,
                checked_at=checked_at,
            )
        except Exception:
            return MCPServerHealthResponse(
                server_id=cfg.server_id,
                status="error",
                transport=cfg.transport,
                is_external=cfg.is_external,
                detail="MCP health check failed.",
                checked_at=checked_at,
            )

    async def call_tool(
        self,
        *,
        server_id: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPToolCallResult:
        """Invoke a policy-approved MCP tool with timeout and malformed-response protection."""
        cfg = self._get_server_config(server_id)
        self._policy.validate_tool_invocation(cfg, tool_name)

        started = time.perf_counter()
        safe_args = dict(arguments) if isinstance(arguments, dict) else {}

        try:
            async with self.open_session(cfg.server_id) as session:
                raw_result = await asyncio.wait_for(
                    session.call_tool(tool_name, arguments=safe_args),
                    timeout=self._settings.MCP_TOOL_TIMEOUT_SECONDS,
                )
        except BaseException as exc:
            if isinstance(exc, NexusAIError):
                raise
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            if _contains_timeout(exc):
                logger.warning(
                    "MCP tool call timed out",
                    extra={"server_id": cfg.server_id, "tool_name": tool_name, "duration_ms": duration_ms},
                )
                raise AITimeoutError(
                    f"MCP tool '{tool_name}' on server '{cfg.server_id}' timed out."
                ) from exc
            logger.warning(
                "MCP tool execution failed",
                extra={
                    "server_id": cfg.server_id,
                    "tool_name": tool_name,
                    "duration_ms": duration_ms,
                    "error_type": type(exc).__name__,
                },
            )
            raise ServiceUnavailableError(
                f"MCP tool '{tool_name}' on server '{cfg.server_id}' failed."
            ) from exc

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        output_text, is_error = self._extract_tool_output(raw_result)
        sanitized = self._policy.sanitize_tool_output(
            output_text,
            server_id=cfg.server_id,
            is_external=cfg.is_external,
        )

        logger.info(
            "Executed MCP tool",
            extra={
                "server_id": cfg.server_id,
                "tool_name": tool_name,
                "duration_ms": duration_ms,
                "status": "error" if is_error else "success",
            },
        )
        return MCPToolCallResult(
            server_id=cfg.server_id,
            tool_name=tool_name,
            output=sanitized,
            is_error=is_error,
            duration_ms=duration_ms,
        )

    @staticmethod
    def _extract_tool_output(raw_result: Any) -> tuple[str, bool]:
        """Extract and validate text output from an MCP CallToolResult."""
        if raw_result is None or not hasattr(raw_result, "content"):
            raise BadRequestError("Malformed MCP tool response: missing content field.")

        is_error = bool(getattr(raw_result, "isError", False))
        content = getattr(raw_result, "content", None)
        if not isinstance(content, list):
            raise BadRequestError("Malformed MCP tool response: content must be a list.")

        text_parts: list[str] = []
        for item in content:
            item_type = getattr(item, "type", None)
            if item_type == "text" and isinstance(getattr(item, "text", None), str):
                text_parts.append(item.text)
            elif hasattr(item, "text") and getattr(item, "text", None) is not None:
                text_parts.append(str(item.text))

        if not text_parts:
            structured = getattr(raw_result, "structuredContent", None)
            if structured is not None:
                return str(structured), is_error
            return "", is_error

        return "\n".join(text_parts), is_error

