"""MCP trust policy, allowlist enforcement, transport validation, and output sanitization."""

from collections.abc import Callable
from dataclasses import dataclass
import ipaddress
import json
import re
import socket
from typing import Literal
from urllib.parse import urlparse

from app.core.config import (
    Settings,
    check_globally_routable_ip,
    is_obfuscated_ip_host,
)
from app.core.exceptions import BadRequestError, ForbiddenError

MCPTransport = Literal["in_memory", "stdio", "streamable_http"]
DnsResolver = Callable[[str, int], list[str]]

_SHELL_META_RE = re.compile(r"[;&|`$><\r\n]")
_DNS_HOSTNAME_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_MAX_MCP_URL_LENGTH = 2048
_LOCALHOST_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})


def resolve_hostname_ips(hostname: str, port: int) -> list[str]:
    """Resolve hostname via OS DNS to unique IP strings for pre-connect policy validation."""
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ForbiddenError(
            f"Unable to resolve MCP server hostname '{hostname}'."
        ) from exc

    ips: list[str] = []
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_ip = str(sockaddr[0])
        if "%" in raw_ip:
            raw_ip = raw_ip.split("%", 1)[0]
        if raw_ip not in seen:
            seen.add(raw_ip)
            ips.append(raw_ip)

    if not ips:
        raise ForbiddenError(f"MCP server hostname '{hostname}' resolved to no addresses.")
    return ips


def _match_domain_allowlist(host: str, allowlist: list[str]) -> bool:
    """Return True if normalized host matches an exact entry or subdomain-only `*.domain.tld` pattern."""
    for pattern in allowlist:
        if pattern.startswith("*."):
            suffix = pattern[2:]
            if host.endswith(f".{suffix}") and host != suffix:
                return True
        elif host == pattern:
            return True
    return False

_BLOCKED_ENV_FORWARDING = frozenset(
    {
        "GEMINI_API_KEY",
        "JWT_SECRET_KEY",
        "DATABASE_URL",
        "BI_READONLY_DATABASE_URL",
    }
)


@dataclass(frozen=True)
class MCPServerConfig:
    """Validated descriptor for an internal or approved external MCP server."""

    server_id: str
    transport: MCPTransport
    description: str = ""
    enabled: bool = True
    is_external: bool = False
    approved: bool = False
    command: str | None = None
    args: tuple[str, ...] = ()
    url: str | None = None
    allowed_env_keys: tuple[str, ...] = ()
    approved_tools: tuple[str, ...] | None = None


def parse_external_server_configs(settings: Settings) -> list[MCPServerConfig]:
    """Parse external MCP server configurations from Settings without trusting unapproved ones."""
    configs: list[MCPServerConfig] = []

    if settings.GITHUB_MCP_ENABLED:
        github_approved = "github" in settings.MCP_APPROVED_EXTERNAL_SERVERS
        token_present = bool(
            settings.GITHUB_PERSONAL_ACCESS_TOKEN
            and settings.GITHUB_PERSONAL_ACCESS_TOKEN.get_secret_value().strip()
        )
        configs.append(
            MCPServerConfig(
                server_id="github",
                transport="stdio",
                description="External GitHub MCP server integration (requires explicit approval).",
                enabled=token_present,
                is_external=True,
                approved=github_approved,
                command="npx",
                args=("-y", "@modelcontextprotocol/server-github"),
                allowed_env_keys=("GITHUB_PERSONAL_ACCESS_TOKEN",),
            )
        )

    raw_json = (settings.MCP_EXTERNAL_SERVERS_JSON or "[]").strip()
    if raw_json and raw_json != "[]":
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise BadRequestError("MCP_EXTERNAL_SERVERS_JSON contains invalid JSON.") from exc
        if not isinstance(parsed, list):
            raise BadRequestError("MCP_EXTERNAL_SERVERS_JSON must be a JSON array.")

        for item in parsed:
            if not isinstance(item, dict):
                continue
            server_id = str(item.get("server_id", "")).strip().lower()
            if not server_id:
                continue
            transport = str(item.get("transport", "")).strip().lower()
            if transport not in ("stdio", "streamable_http"):
                raise BadRequestError(
                    f"Unsupported external MCP transport '{transport}' for server '{server_id}'."
                )
            approved_tools_raw = item.get("approved_tools")
            approved_tools = (
                tuple(str(t).strip() for t in approved_tools_raw if str(t).strip())
                if isinstance(approved_tools_raw, list)
                else None
            )
            configs.append(
                MCPServerConfig(
                    server_id=server_id,
                    transport=transport,  # type: ignore[arg-type]
                    description=str(item.get("description", "External MCP server")),
                    enabled=bool(item.get("enabled", True)),
                    is_external=True,
                    approved=server_id in settings.MCP_APPROVED_EXTERNAL_SERVERS,
                    command=str(item["command"]).strip() if item.get("command") else None,
                    args=tuple(str(a) for a in (item.get("args") or [])),
                    url=str(item["url"]).strip() if item.get("url") else None,
                    allowed_env_keys=tuple(
                        str(k).strip()
                        for k in (item.get("allowed_env_keys") or [])
                        if str(k).strip() and str(k).strip() not in _BLOCKED_ENV_FORWARDING
                    ),
                    approved_tools=approved_tools,
                )
            )

    return configs


class MCPPolicyValidator:
    """Enforces MCP allowlists, external server approval, transport rules, and output caps."""

    def __init__(
        self,
        settings: Settings,
        *,
        dns_resolver: DnsResolver | None = None,
    ) -> None:
        self._settings = settings
        self._dns_resolver = dns_resolver or resolve_hostname_ips

    def is_allowed_server(self, server_id: str) -> bool:
        """Return True if `server_id` is in `MCP_ALLOWED_SERVERS`."""
        return server_id.strip().lower() in self._settings.MCP_ALLOWED_SERVERS

    def is_approved_server(self, config: MCPServerConfig) -> bool:
        """Return True if internal server or explicitly approved external server."""
        if not config.is_external:
            return True
        return (
            config.approved
            and config.server_id.strip().lower() in self._settings.MCP_APPROVED_EXTERNAL_SERVERS
        )

    def validate_connection(self, config: MCPServerConfig) -> None:
        """Validate server allowlist, external approval, and transport safety before connecting."""
        if not self._settings.MCP_ENABLED:
            raise ForbiddenError("MCP integration is disabled.")
        if not config.enabled:
            raise ForbiddenError(f"MCP server '{config.server_id}' is disabled.")
        if not self.is_allowed_server(config.server_id):
            raise ForbiddenError(
                f"MCP server '{config.server_id}' is not in MCP_ALLOWED_SERVERS."
            )
        if config.is_external and not self.is_approved_server(config):
            raise ForbiddenError(
                f"External MCP server '{config.server_id}' requires explicit approval before connecting."
            )

        if config.transport == "in_memory":
            if config.is_external:
                raise ForbiddenError("External servers cannot use in_memory transport.")
            return

        if config.transport == "stdio":
            self._validate_stdio_transport(config)
            return

        if config.transport == "streamable_http":
            self._validate_http_transport(config)
            return

        raise BadRequestError(f"Unsupported MCP transport: '{config.transport}'.")

    @staticmethod
    def _validate_stdio_transport(config: MCPServerConfig) -> None:
        if not config.command or _SHELL_META_RE.search(config.command):
            raise BadRequestError("Invalid stdio MCP command configuration.")
        for arg in config.args:
            if "\x00" in arg:
                raise BadRequestError("Invalid null byte in stdio MCP argument.")
        for key in config.allowed_env_keys:
            if key in _BLOCKED_ENV_FORWARDING:
                raise ForbiddenError(f"Sensitive key '{key}' cannot be forwarded to MCP servers.")

    def resolve_and_validate_http_target(
        self,
        host: str,
        port: int,
        *,
        scheme: str = "https",
    ) -> list[str]:
        """Validate HTTP target host/port/scheme/domain and resolve globally routable literal IPs."""
        normalized_scheme = (scheme or "").strip().lower()
        if normalized_scheme not in {"https", "http"}:
            raise BadRequestError(f"Unsupported MCP URL scheme '{normalized_scheme}'.")
        if not isinstance(port, int) or port < 1 or port > 65535:
            raise BadRequestError("Invalid port in MCP server destination.")

        raw_host = (host or "").strip()
        if not raw_host or len(raw_host) > 253 or any(ch.isspace() or ord(ch) < 32 for ch in raw_host):
            raise BadRequestError("Invalid MCP server URL hostname.")

        normalized_host = raw_host.lower().rstrip(".")
        if (
            not normalized_host
            or "%" in normalized_host
            or "[" in normalized_host
            or "]" in normalized_host
            or "@" in normalized_host
        ):
            raise BadRequestError("Invalid MCP server URL hostname.")

        # Reject numeric/hex/octal obfuscated IPv4 hostnames before IP/DNS handling
        if is_obfuscated_ip_host(normalized_host):
            raise ForbiddenError("Obfuscated IP hostnames are forbidden for MCP.")

        # Distinguish IP literal from DNS hostname
        literal_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
        try:
            literal_ip = ipaddress.ip_address(normalized_host)
            normalized_host = literal_ip.compressed
        except ValueError:
            pass

        if literal_ip is None:
            try:
                normalized_host = normalized_host.encode("idna").decode("ascii").lower()
            except UnicodeError as exc:
                raise BadRequestError("Invalid internationalized MCP server hostname.") from exc
            if (
                len(normalized_host) > 253
                or ".." in normalized_host
                or not all(_DNS_HOSTNAME_LABEL_RE.match(lbl) for lbl in normalized_host.split("."))
            ):
                raise BadRequestError("Invalid MCP server URL hostname.")

        is_dev_or_test = self._settings.APP_ENV in {"development", "test"}
        local_http_enabled = is_dev_or_test and self._settings.MCP_ALLOW_LOCALHOST_HTTP_IN_DEV
        is_localhost = normalized_host in _LOCALHOST_HOSTNAMES

        # Production / staging always require HTTPS (even localhost HTTP is forbidden)
        if normalized_scheme == "http":
            if not (local_http_enabled and is_localhost):
                raise ForbiddenError("Remote MCP Streamable HTTP endpoints must use HTTPS.")

        # Port allowlist check (allow default HTTP port 80 for opted-in dev localhost if configured)
        allowed_ports = self._settings.MCP_ALLOWED_HTTP_PORTS
        if port not in allowed_ports:
            if not (local_http_enabled and is_localhost and normalized_scheme == "http" and port == 80):
                raise ForbiddenError(
                    f"Port {port} is not in MCP_ALLOWED_HTTP_PORTS."
                )

        # Explicitly opted-in local dev HTTP skips global-IP & domain allowlist checks,
        # but pins strictly to loopback literals at connection time.
        if local_http_enabled and is_localhost:
            if literal_ip is not None:
                return [literal_ip.compressed]
            return ["127.0.0.1", "::1"]

        # Domain allowlist check (fail closed when empty or mismatched)
        if not _match_domain_allowlist(normalized_host, self._settings.MCP_ALLOWED_HTTP_DOMAINS):
            raise ForbiddenError(
                f"MCP server hostname '{normalized_host}' is not in MCP_ALLOWED_HTTP_DOMAINS."
            )

        # IP literal must be globally routable
        if literal_ip is not None:
            reason = check_globally_routable_ip(literal_ip)
            if reason is not None:
                raise ForbiddenError(
                    f"Non-global MCP destination address is forbidden ({reason})."
                )
            return [literal_ip.compressed]

        # DNS hostname: resolve and verify every returned IP is globally routable
        resolved_ips = self._dns_resolver(normalized_host, port)
        if not resolved_ips:
            raise ForbiddenError(
                f"MCP server hostname '{normalized_host}' resolved to no addresses."
            )

        validated_ips: list[str] = []
        seen: set[str] = set()
        for raw_ip in resolved_ips:
            if "%" in raw_ip:
                raise ForbiddenError("Scoped link-local IPv6 resolution is forbidden for MCP.")
            try:
                ip_obj = ipaddress.ip_address(raw_ip.strip())
            except ValueError as exc:
                raise ForbiddenError("MCP DNS resolution returned an invalid IP address.") from exc
            reason = check_globally_routable_ip(ip_obj)
            if reason is not None:
                raise ForbiddenError(
                    f"MCP hostname resolved to forbidden non-global address ({reason})."
                )
            compressed = ip_obj.compressed
            if compressed not in seen:
                seen.add(compressed)
                validated_ips.append(compressed)

        if not validated_ips:
            raise ForbiddenError(
                f"MCP server hostname '{normalized_host}' resolved to no valid addresses."
            )
        return validated_ips

    def _validate_http_transport(self, config: MCPServerConfig) -> None:
        raw_url = (config.url or "").strip()
        if not raw_url or len(raw_url) > _MAX_MCP_URL_LENGTH:
            raise BadRequestError("Streamable HTTP MCP server requires a valid URL.")
        if any(ch.isspace() or ord(ch) < 32 for ch in raw_url):
            raise BadRequestError("Streamable HTTP MCP server URL contains invalid whitespace or control characters.")
        if "#" in raw_url:
            raise BadRequestError("URL fragments are not permitted in MCP server URLs.")

        parsed = urlparse(raw_url)
        scheme = (parsed.scheme or "").lower()
        if scheme not in {"https", "http"}:
            raise BadRequestError(f"Unsupported MCP URL scheme '{scheme}'.")
        if parsed.username or parsed.password or "@" in parsed.netloc:
            raise BadRequestError("Embedded credentials in MCP server URLs are forbidden.")
        if parsed.fragment:
            raise BadRequestError("URL fragments are not permitted in MCP server URLs.")
        if "%" in parsed.netloc:
            raise BadRequestError("IPv6 zone IDs and percent-encoded hostnames are forbidden in MCP server URLs.")

        try:
            port = parsed.port
        except ValueError as exc:
            raise BadRequestError("Invalid port or malformed host in MCP server URL.") from exc

        raw_host = parsed.hostname
        if not raw_host:
            raise BadRequestError("Invalid MCP server URL hostname.")

        effective_port = port if port is not None else (443 if scheme == "https" else 80)
        self.resolve_and_validate_http_target(
            raw_host,
            effective_port,
            scheme=scheme,
        )

    def validate_tool_invocation(self, config: MCPServerConfig, tool_name: str) -> None:
        """Verify server authorization and tool-level allowlist prior to invocation."""
        self.validate_connection(config)
        if config.approved_tools is not None and tool_name not in config.approved_tools:
            raise ForbiddenError(
                f"Tool '{tool_name}' on MCP server '{config.server_id}' is not approved."
            )

    def build_safe_env(self, config: MCPServerConfig) -> dict[str, str]:
        """Construct minimal subprocess env containing only explicitly permitted credentials."""
        env: dict[str, str] = {}
        for key in config.allowed_env_keys:
            if key in _BLOCKED_ENV_FORWARDING:
                continue
            if key == "GITHUB_PERSONAL_ACCESS_TOKEN" and self._settings.GITHUB_PERSONAL_ACCESS_TOKEN:
                val = self._settings.GITHUB_PERSONAL_ACCESS_TOKEN.get_secret_value().strip()
                if val:
                    env["GITHUB_PERSONAL_ACCESS_TOKEN"] = val
        return env

    def sanitize_tool_output(self, raw_text: str, *, server_id: str, is_external: bool) -> str:
        """Bound MCP tool output length and frame external results as untrusted data."""
        max_chars = self._settings.MCP_MAX_RESULT_CHARS
        bounded = raw_text[:max_chars]
        if len(raw_text) > max_chars:
            bounded += "\n...[truncated]"
        if is_external:
            return (
                f'<external_mcp_result server="{server_id}" trusted="false">\n'
                f"{bounded}\n"
                "</external_mcp_result>"
            )
        return bounded

