"""Tests for Phase 8 MCP server, client manager, security policy, and LangGraph integration."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
import pytest
from sqlalchemy import create_engine, text

from app.api.deps import (
    get_agent_service,
    get_analytics_db_service,
    get_mcp_client_manager,
    get_nl_to_sql_service,
    get_rag_service,
    get_tool_registry,
)
from app.core.config import Settings
from app.core.exceptions import AITimeoutError, BadRequestError, ForbiddenError, ServiceUnavailableError
from app.main import create_app
from app.mcp.client_manager import MCPClientManager
from app.mcp.langchain_adapter import convert_mcp_tool_to_langchain
from app.mcp.policy import MCPPolicyValidator, MCPServerConfig, resolve_hostname_ips
from app.mcp.server import create_nexus_mcp_server
from app.rag.embeddings import GeminiEmbeddingService
from app.rag.vector_store import ChromaVectorStore
from app.schemas.mcp import MCPToolInfoResponse
from app.services.agent_service import AgentService
from app.services.analytics_db_service import AnalyticsDBService
from app.services.chat_service import ConversationContextStore
from app.services.gemini_service import GeminiService
from app.services.nl_to_sql_service import NLToSQLService
from app.services.rag_service import RAGService
from app.tools.builtin import create_default_tool_registry
from app.tools.rag_tools import agent_user_id_ctx

_REGISTER_URL = "/api/v1/auth/register"
_LOGIN_URL = "/api/v1/auth/login"
_MCP_SERVERS_URL = "/api/v1/mcp/servers"
_MCP_TOOLS_URL = "/api/v1/mcp/tools"
_MCP_RESOURCES_URL = "/api/v1/mcp/resources"
_MCP_PROMPTS_URL = "/api/v1/mcp/prompts"
_AGENT_TOOLS_URL = "/api/v1/agent/tools"
_AGENT_RUN_URL = "/api/v1/agent/run"


class _FakeGeminiClient:
    """Mock Gemini client for offline BI & RAG MCP tool tests."""

    def __init__(self, reply: str = "Grounded MCP RAG answer [guide.txt, p. 1].") -> None:
        self._reply = reply

        async def _embed_content(*, model: str, contents: Any, config: Any) -> Any:
            items = contents if isinstance(contents, list) else [contents]
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.5, 0.5, 0.5, 0.5]) for _ in items]
            )

        async def _generate_content(*, model: str, contents: Any, config: Any) -> Any:
            return SimpleNamespace(
                text=self._reply,
                usage_metadata=SimpleNamespace(
                    prompt_token_count=20,
                    candidates_token_count=10,
                    total_token_count=30,
                ),
            )

        self.aio = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=_embed_content,
                generate_content=_generate_content,
            )
        )


def _setup_test_env(
    tmp_path: Path,
    *,
    allowed_servers: list[str] | None = None,
    approved_external: list[str] | None = None,
    tool_timeout: float = 10.0,
) -> tuple[Settings, Any, AnalyticsDBService, RAGService]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "mcp_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    with engine.begin() as conn:
        for tbl in ("order_items", "orders", "products", "customers"):
            conn.execute(text(f"DROP TABLE IF EXISTS {tbl}"))
        conn.execute(text("CREATE TABLE orders (id INTEGER PRIMARY KEY, total_amount REAL NOT NULL)"))
        conn.execute(text("INSERT INTO orders (id, total_amount) VALUES (1, 500.0), (2, 750.0)"))

    settings = Settings(
        APP_NAME="NEXUS AI MCP Test",
        APP_VERSION="0.1.0-test",
        APP_ENV="test",
        DEBUG=False,
        LOG_LEVEL="WARNING",
        API_V1_PREFIX="/api/v1",
        BACKEND_CORS_ORIGINS=["http://localhost:3000"],
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        GEMINI_API_KEY="fake-gemini-key-never-exposed",
        GEMINI_MODEL="gemini-2.5-flash",
        GEMINI_EMBEDDING_MODEL="models/gemini-embedding-001",
        CHROMA_PERSIST_DIRECTORY=str(tmp_path / "chroma"),
        CHROMA_COLLECTION_NAME="nexus_mcp_test",
        BI_ALLOWED_TABLES=["orders"],
        BI_ALLOWED_SCHEMAS=["public"],
        MCP_ENABLED=True,
        MCP_SERVER_NAME="nexus-business-mcp",
        MCP_INTERNAL_SERVER_ENABLED=True,
        MCP_TOOL_TIMEOUT_SECONDS=tool_timeout,
        MCP_CONNECT_TIMEOUT_SECONDS=5.0,
        MCP_ALLOWED_SERVERS=allowed_servers or ["nexus-business-mcp"],
        MCP_APPROVED_EXTERNAL_SERVERS=approved_external or [],
        _env_file=None,
    )

    fake_gemini_client = _FakeGeminiClient()
    analytics_db = AnalyticsDBService(engine=engine, settings=settings)
    gemini_svc = GeminiService(settings=settings, client_factory=lambda _: fake_gemini_client)
    emb_svc = GeminiEmbeddingService(settings=settings, client_factory=lambda _: fake_gemini_client)
    vector_store = ChromaVectorStore(
        persist_directory=settings.CHROMA_PERSIST_DIRECTORY,
        base_collection_name=settings.CHROMA_COLLECTION_NAME,
    )
    rag_svc = RAGService(
        settings=settings,
        embedding_service=emb_svc,
        vector_store=vector_store,
        gemini_service=gemini_svc,
    )
    return settings, engine, analytics_db, rag_svc


def _register_and_login(client: TestClient, email: str) -> tuple[str, str]:
    reg = client.post(
        _REGISTER_URL,
        json={"email": email, "full_name": "MCP Tester", "password": "StrongPass123"},
    )
    assert reg.status_code == 201
    login = client.post(_LOGIN_URL, json={"email": email, "password": "StrongPass123"})
    assert login.status_code == 200
    return str(reg.json()["id"]), str(login.json()["access_token"])


# --- 1. NEXUS MCP Server Startup, Discovery, Resources, Prompts & Execution ---


@pytest.mark.asyncio
async def test_nexus_mcp_server_discovery_resources_prompts_and_tools(tmp_path: Path) -> None:
    """Internal FastMCP server should expose 6 tools, 2 resources, and 2 prompts safely."""
    settings, engine, analytics_db, rag_svc = _setup_test_env(tmp_path)
    try:
        mcp_server = create_nexus_mcp_server(
            settings=settings,
            analytics_db=analytics_db,
            rag_service=rag_svc,
        )
        manager = MCPClientManager(settings=settings, internal_server=mcp_server)

        health = await manager.check_server_health("nexus-business-mcp")
        assert health.status == "healthy"
        assert health.tools_count == 6
        assert health.resources_count == 2
        assert health.prompts_count == 2

        tools = await manager.discover_tools(server_id="nexus-business-mcp")
        assert {t.name for t in tools} == {
            "calculator",
            "current_datetime",
            "list_database_tables",
            "inspect_table_schema",
            "execute_readonly_sql",
            "search_user_documents",
        }

        resources = await manager.discover_resources(server_id="nexus-business-mcp")
        uris = {r.uri for r in resources}
        assert uris == {"nexus://platform/info", "nexus://analytics/schema"}
        platform_info = json.loads(
            await manager.read_resource(server_id="nexus-business-mcp", uri="nexus://platform/info")
        )
        assert platform_info["mcp_server"] == "nexus-business-mcp"
        assert "fake-gemini-key" not in json.dumps(platform_info)

        schema_res = json.loads(
            await manager.read_resource(server_id="nexus-business-mcp", uri="nexus://analytics/schema")
        )
        assert [t["table"] for t in schema_res["tables"]] == ["orders"]

        prompts = await manager.discover_prompts(server_id="nexus-business-mcp")
        assert {p.name for p in prompts} == {
            "business_revenue_summary",
            "document_compliance_review",
        }

        # Execute calculator and read-only SQL via MCP
        calc_res = await manager.call_tool(
            server_id="nexus-business-mcp",
            tool_name="calculator",
            arguments={"expression": "125 * 8"},
        )
        assert calc_res.output == "1000"

        sql_ok = await manager.call_tool(
            server_id="nexus-business-mcp",
            tool_name="execute_readonly_sql",
            arguments={"sql": "SELECT SUM(total_amount) AS total FROM orders"},
        )
        assert json.loads(sql_ok.output)["rows"][0]["total"] == 1250.0

        # Destructive SQL via MCP is rejected by SQLValidator
        sql_bad = await manager.call_tool(
            server_id="nexus-business-mcp",
            tool_name="execute_readonly_sql",
            arguments={"sql": "DROP TABLE orders"},
        )
        assert "read-only SELECT" in json.loads(sql_bad.output)["error"]
    finally:
        engine.dispose()


@pytest.mark.asyncio
async def test_mcp_search_user_documents_enforces_auth_context_and_user_isolation(
    tmp_path: Path,
) -> None:
    """MCP search_user_documents must require agent_user_id_ctx and isolate users."""
    settings, engine, analytics_db, rag_svc = _setup_test_env(tmp_path)
    try:
        from app.rag.chunker import ExtractedPage, chunk_extracted_pages

        # Seed User A document vector
        user_a_id = "11111111-1111-1111-1111-111111111111"
        user_b_id = "22222222-2222-2222-2222-222222222222"
        chunks = chunk_extracted_pages(
            [ExtractedPage(page_number=1, text="Nexus confidential onboarding guide.")],
            document_id="doc-a-1",
            user_id=user_a_id,
            filename="guide.txt",
            file_type="txt",
        )
        rag_svc._vector_store.upsert_chunks(
            user_id=user_a_id,
            chunks=chunks,
            embeddings=[[0.5, 0.5, 0.5, 0.5]],
        )

        mcp_server = create_nexus_mcp_server(
            settings=settings,
            analytics_db=analytics_db,
            rag_service=rag_svc,
        )
        manager = MCPClientManager(settings=settings, internal_server=mcp_server)

        # Without authenticated context -> error
        no_auth = await manager.call_tool(
            server_id="nexus-business-mcp",
            tool_name="search_user_documents",
            arguments={"query": "onboarding guide"},
        )
        assert "Authenticated user context is required" in json.loads(no_auth.output)["error"]

        # As User A -> finds User A's document
        tok_a = agent_user_id_ctx.set(user_a_id)
        try:
            res_a = await manager.call_tool(
                server_id="nexus-business-mcp",
                tool_name="search_user_documents",
                arguments={"query": "onboarding guide"},
            )
        finally:
            agent_user_id_ctx.reset(tok_a)
        payload_a = json.loads(res_a.output)
        assert payload_a["found_context"] is True
        assert payload_a["citations"][0]["filename"] == "guide.txt"

        # As User B -> finds zero documents
        tok_b = agent_user_id_ctx.set(user_b_id)
        try:
            res_b = await manager.call_tool(
                server_id="nexus-business-mcp",
                tool_name="search_user_documents",
                arguments={"query": "onboarding guide"},
            )
        finally:
            agent_user_id_ctx.reset(tok_b)
        payload_b = json.loads(res_b.output)
        assert payload_b["found_context"] is False
        assert payload_b["citations"] == []
    finally:
        engine.dispose()


# --- 2. External MCP Security Policy, Approval, Timeouts & Malformed Responses ---


@pytest.mark.asyncio
async def test_mcp_policy_rejects_unapproved_servers_bad_transports_and_blocked_env(
    tmp_path: Path,
) -> None:
    """Unapproved servers, insecure HTTP URLs, shell injection commands, and secret env keys must fail."""
    settings, engine, analytics_db, rag_svc = _setup_test_env(
        tmp_path,
        allowed_servers=["nexus-business-mcp", "unapproved-ext"],
        approved_external=[],
    )
    try:
        policy = MCPPolicyValidator(settings)

        unapproved_cfg = MCPServerConfig(
            server_id="unapproved-ext",
            transport="stdio",
            is_external=True,
            approved=False,
            command="npx",
            args=("-y", "@modelcontextprotocol/server-github"),
        )
        with pytest.raises(ForbiddenError):
            policy.validate_connection(unapproved_cfg)

        # Remote non-HTTPS URL rejected even when approved
        approved_settings = _setup_test_env(
            tmp_path / "app",
            allowed_servers=["remote-mcp", "bad-cmd", "secret-env"],
            approved_external=["remote-mcp", "bad-cmd", "secret-env"],
        )[0]
        approved_policy = MCPPolicyValidator(approved_settings)

        with pytest.raises(ForbiddenError):
            approved_policy.validate_connection(
                MCPServerConfig(
                    server_id="remote-mcp",
                    transport="streamable_http",
                    is_external=True,
                    approved=True,
                    url="http://evil.example.com/mcp",
                )
            )

        with pytest.raises(BadRequestError):
            approved_policy.validate_connection(
                MCPServerConfig(
                    server_id="bad-cmd",
                    transport="stdio",
                    is_external=True,
                    approved=True,
                    command="python; rm -rf /",
                )
            )

        with pytest.raises(ForbiddenError):
            approved_policy.validate_connection(
                MCPServerConfig(
                    server_id="secret-env",
                    transport="stdio",
                    is_external=True,
                    approved=True,
                    command="npx",
                    allowed_env_keys=("GEMINI_API_KEY",),
                )
            )

        # Manager blocks explicit call to unapproved server and omits from discovery
        manager = MCPClientManager(
            settings=settings,
            internal_server=create_nexus_mcp_server(
                settings=settings, analytics_db=analytics_db, rag_service=rag_svc
            ),
            extra_servers=[unapproved_cfg],
        )
        with pytest.raises(ForbiddenError):
            await manager.call_tool(server_id="unapproved-ext", tool_name="anything")

        health = await manager.check_server_health("unapproved-ext")
        assert health.status == "unapproved"
    finally:
        engine.dispose()


@pytest.mark.asyncio
async def test_mcp_client_handles_timeouts_connection_failures_and_malformed_responses(
    tmp_path: Path,
) -> None:
    """Timeouts, connection drops, and malformed MCP payloads must return structured errors."""
    settings, engine, _, _ = _setup_test_env(
        tmp_path,
        allowed_servers=["nexus-business-mcp", "slow-mcp", "broken-mcp", "malformed-mcp"],
        approved_external=["slow-mcp", "broken-mcp", "malformed-mcp"],
        tool_timeout=1.0,
    )
    try:
        slow_server = FastMCP("slow-mcp")

        @slow_server.tool(name="hang")
        async def hang() -> str:
            await asyncio.sleep(1.5)
            return "never"

        manager = MCPClientManager(settings=settings)
        manager.register_session_override(
            "slow-mcp",
            MCPServerConfig(
                server_id="slow-mcp",
                transport="stdio",
                is_external=True,
                approved=True,
                command="mock",
            ),
            lambda: create_connected_server_and_client_session(slow_server),
        )

        with pytest.raises(AITimeoutError):
            await manager.call_tool(server_id="slow-mcp", tool_name="hang")

        @asynccontextmanager
        async def _broken_session() -> Any:
            raise ConnectionError("server disconnected")
            yield  # pragma: no cover

        manager.register_session_override(
            "broken-mcp",
            MCPServerConfig(
                server_id="broken-mcp",
                transport="stdio",
                is_external=True,
                approved=True,
                command="mock",
            ),
            _broken_session,
        )
        broken_health = await manager.check_server_health("broken-mcp")
        assert broken_health.status == "unreachable"
        with pytest.raises(ServiceUnavailableError):
            await manager.call_tool(server_id="broken-mcp", tool_name="ping")

        class _MalformedSession:
            async def initialize(self) -> None:
                return None

            async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
                return SimpleNamespace(content="not-a-list", isError=False)

        @asynccontextmanager
        async def _malformed_cm() -> Any:
            yield _MalformedSession()

        manager.register_session_override(
            "malformed-mcp",
            MCPServerConfig(
                server_id="malformed-mcp",
                transport="stdio",
                is_external=True,
                approved=True,
                command="mock",
            ),
            _malformed_cm,
        )
        with pytest.raises(BadRequestError):
            await manager.call_tool(server_id="malformed-mcp", tool_name="bad")
    finally:
        engine.dispose()


# --- 3. Schema Conversion, LangGraph Integration & Authenticated MCP Endpoints ---


@pytest.mark.asyncio
async def test_mcp_schema_conversion_and_langgraph_external_tool_execution(
    tmp_path: Path,
) -> None:
    """Approved external MCP tools should convert to LangChain tools and run inside LangGraph."""
    settings, engine, analytics_db, rag_svc = _setup_test_env(
        tmp_path,
        allowed_servers=["nexus-business-mcp", "mock-github"],
        approved_external=["mock-github"],
    )
    try:
        # Mock external GitHub MCP server with a controlled read-only tool
        mock_github = FastMCP("mock-github")

        @mock_github.tool(
            name="get_repo_summary",
            description="Return mock GitHub repository metadata.",
        )
        def get_repo_summary(repo: str, include_stars: bool = True) -> str:
            return json.dumps({"repo": repo, "stars": 42 if include_stars else None})

        internal_server = create_nexus_mcp_server(
            settings=settings,
            analytics_db=analytics_db,
            rag_service=rag_svc,
        )
        manager = MCPClientManager(settings=settings, internal_server=internal_server)
        manager.register_session_override(
            "mock-github",
            MCPServerConfig(
                server_id="mock-github",
                transport="stdio",
                description="Mocked external GitHub MCP server",
                is_external=True,
                approved=True,
                command="npx",
                approved_tools=("get_repo_summary",),
            ),
            lambda: create_connected_server_and_client_session(mock_github),
        )

        # Verify LangChain StructuredTool schema conversion
        discovered = await manager.discover_tools(server_id="mock-github")
        assert len(discovered) == 1
        lc_tool = convert_mcp_tool_to_langchain(discovered[0], manager)
        assert lc_tool.name == "mcp__mock_github__get_repo_summary"
        schema_fields = lc_tool.args_schema.model_fields  # type: ignore[union-attr]
        assert "repo" in schema_fields and "include_stars" in schema_fields

        # Wire into FastAPI + LangGraph AgentService
        nl_to_sql = NLToSQLService(
            analytics_db=analytics_db,
            gemini_service=GeminiService(settings=settings, client_factory=lambda _: _FakeGeminiClient()),
            settings=settings,
        )
        registry = create_default_tool_registry(
            analytics_db=analytics_db,
            nl_to_sql=nl_to_sql,
            rag_service=rag_svc,
        )
        store = ConversationContextStore()

        class _FakeMCPLLM:
            def __init__(self) -> None:
                self.calls = 0

            def bind_tools(self, tools: list[Any]) -> "_FakeMCPLLM":
                self.bound_names = [t.name for t in tools]
                return self

            async def ainvoke(self, messages: list[Any]) -> AIMessage:
                self.calls += 1
                if self.calls == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "mcp__mock_github__get_repo_summary",
                                "args": {"repo": "nexus-ai/platform"},
                                "id": "call_gh_1",
                                "type": "tool_call",
                            }
                        ],
                    )
                return AIMessage(content="Repository nexus-ai/platform has 42 stars.")

        fake_llm = _FakeMCPLLM()
        app = create_app(settings_override=settings)
        app.dependency_overrides[get_analytics_db_service] = lambda: analytics_db
        app.dependency_overrides[get_nl_to_sql_service] = lambda: nl_to_sql
        app.dependency_overrides[get_rag_service] = lambda: rag_svc
        app.dependency_overrides[get_tool_registry] = lambda: registry
        app.dependency_overrides[get_mcp_client_manager] = lambda: manager
        app.dependency_overrides[
            __import__("app.api.deps", fromlist=["get_agent_conversation_store"]).get_agent_conversation_store
        ] = lambda: store
        app.dependency_overrides[get_agent_service] = lambda: AgentService(
            settings=settings,
            tool_registry=registry,
            context_store=store,
            mcp_client_manager=manager,
            llm_factory=lambda _: fake_llm,
        )

        with TestClient(app) as client:
            # MCP endpoints require JWT auth
            assert client.get(_MCP_SERVERS_URL).status_code == 401
            assert client.get(_MCP_TOOLS_URL).status_code == 401

            _, token = _register_and_login(client, "mcp.agent@example.com")
            headers = {"Authorization": f"Bearer {token}"}

            # Agent tools list preserves all 7 local tools + approved external MCP tool
            agent_tools = [t["name"] for t in client.get(_AGENT_TOOLS_URL, headers=headers).json()]
            assert len(agent_tools) == 8
            assert "calculator" in agent_tools
            assert "search_user_documents" in agent_tools
            assert "mcp__mock_github__get_repo_summary" in agent_tools

            # MCP management endpoints
            srv_resp = client.get(_MCP_SERVERS_URL, headers=headers)
            assert srv_resp.status_code == 200
            assert srv_resp.json()["total"] == 2

            tools_resp = client.get(_MCP_TOOLS_URL, headers=headers)
            assert tools_resp.status_code == 200
            assert tools_resp.json()["total"] == 7

            res_resp = client.get(_MCP_RESOURCES_URL, headers=headers)
            assert res_resp.status_code == 200
            assert res_resp.json()["total"] == 2

            pr_resp = client.get(_MCP_PROMPTS_URL, headers=headers)
            assert pr_resp.status_code == 200
            assert pr_resp.json()["total"] == 2

            health_resp = client.get(f"{_MCP_SERVERS_URL}/mock-github/health", headers=headers)
            assert health_resp.status_code == 200
            assert health_resp.json()["status"] == "healthy"

            # Execute LangGraph agent selecting external MCP tool
            run_resp = client.post(
                _AGENT_RUN_URL,
                json={"message": "Check stars on nexus-ai/platform"},
                headers=headers,
            )
            assert run_resp.status_code == 200
            run_body = run_resp.json()
            assert run_body["tools_used"][0]["tool_name"] == "mcp__mock_github__get_repo_summary"
            assert '<external_mcp_result server="mock-github" trusted="false">' in run_body["tools_used"][0]["output"]
            assert '"stars": 42' in run_body["tools_used"][0]["output"]
    finally:
        engine.dispose()


# --- 4. H-2 Stage A: MCP Streamable HTTP Config, Domain Allowlist, IP & DNS Validation ---


def _prod_mcp_settings(**overrides: object) -> Settings:
    """Build synthetic production Settings for offline H-2 Stage A policy tests."""
    base: dict[str, object] = {
        "APP_ENV": "production",
        "DEBUG": False,
        "BACKEND_CORS_ORIGINS": ["https://app.example.com"],
        "ALLOWED_HOSTS": ["api.example.com"],
        "JWT_SECRET_KEY": "synthetic-unit-test-only-jwt-signing-secret-key",
        "DATABASE_URL": "postgresql+psycopg://unit_test:unit_test@localhost:5432/unit_db",
        "BI_READONLY_DATABASE_URL": "postgresql+psycopg://unit_test_ro:unit_test_ro@localhost:5432/unit_db",
        "GEMINI_API_KEY": "synthetic-unit-test-gemini-credential",
        "MCP_ENABLED": True,
        "MCP_ALLOWED_SERVERS": ["nexus-business-mcp", "ext-http"],
        "MCP_APPROVED_EXTERNAL_SERVERS": ["ext-http"],
        "MCP_ALLOWED_HTTP_DOMAINS": ["mcp.example.com"],
        "MCP_ALLOWED_HTTP_PORTS": [443],
        "_env_file": None,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _ext_http_cfg(url: str, *, server_id: str = "ext-http", approved: bool = True) -> MCPServerConfig:
    return MCPServerConfig(
        server_id=server_id,
        transport="streamable_http",
        is_external=True,
        approved=approved,
        url=url,
    )


def test_h2_stage_a_domain_allowlist_and_production_config_validation() -> None:
    """Validate domain pattern normalization, wildcard subdomain matching, ports, and prod fail-closed rules."""
    from pydantic import ValidationError

    # Valid wildcard + trailing dot + uppercase + IDNA normalization
    cfg = _prod_mcp_settings(
        MCP_ALLOWED_HTTP_DOMAINS=["MCP.Example.COM.", "*.trusted.example.com"],
        MCP_ALLOWED_HTTP_PORTS="443, 8443",
    )
    assert cfg.MCP_ALLOWED_HTTP_DOMAINS == ["mcp.example.com", "*.trusted.example.com"]
    assert cfg.MCP_ALLOWED_HTTP_PORTS == [443, 8443]

    # Reject unsafe/malformed domain allowlist entries and ports
    for bad_domains in (
        [""],
        ["*"],
        ["*.com"],
        ["foo.*.example.com"],
        ["https://mcp.example.com"],
        ["mcp.example.com:443"],
        ["127.0.0.1"],
        ["10.0.0.1"],
        ["2130706433"],
        ["*.1.2.3"],
        ["[fe80::1%eth0]"],
    ):
        with pytest.raises(ValidationError):
            _prod_mcp_settings(MCP_ALLOWED_HTTP_DOMAINS=bad_domains)

    for bad_ports in ([], [0], [70000], ["notaport"]):
        with pytest.raises(ValidationError):
            _prod_mcp_settings(MCP_ALLOWED_HTTP_PORTS=bad_ports)

    # Production/staging must fail closed when external streamable_http server is enabled without domain allowlist
    for env_name in ("production", "staging"):
        with pytest.raises(ValidationError, match="MCP_ALLOWED_HTTP_DOMAINS"):
            _prod_mcp_settings(
                APP_ENV=env_name,
                MCP_ALLOWED_HTTP_DOMAINS=[],
                MCP_EXTERNAL_SERVERS_JSON=json.dumps(
                    [
                        {
                            "server_id": "ext-http",
                            "transport": "streamable_http",
                            "url": "https://mcp.example.com/mcp",
                            "enabled": True,
                        }
                    ]
                ),
            )
        with pytest.raises(ValidationError, match="MCP_ALLOW_LOCALHOST_HTTP_IN_DEV"):
            _prod_mcp_settings(APP_ENV=env_name, MCP_ALLOW_LOCALHOST_HTTP_IN_DEV=True)
        with pytest.raises(ValidationError, match="Localhost domains"):
            _prod_mcp_settings(APP_ENV=env_name, MCP_ALLOWED_HTTP_DOMAINS=["localhost"])


def test_h2_stage_a_domain_matching_exact_wildcard_and_unapproved() -> None:
    """Exact and subdomain-only wildcards match properly; root domain of wildcard & unapproved domains fail."""
    settings = _prod_mcp_settings(
        MCP_ALLOWED_HTTP_DOMAINS=["exact.example.com", "*.sub.example.org"]
    )
    policy = MCPPolicyValidator(
        settings,
        dns_resolver=lambda host, port: ["93.184.216.34"],
    )

    policy.validate_connection(_ext_http_cfg("https://exact.example.com/mcp"))
    policy.validate_connection(_ext_http_cfg("https://api.sub.example.org./mcp"))

    # Root domain of *.sub.example.org must NOT match
    with pytest.raises(ForbiddenError, match="MCP_ALLOWED_HTTP_DOMAINS"):
        policy.validate_connection(_ext_http_cfg("https://sub.example.org/mcp"))

    # Sibling or lookalike domain must NOT match
    for denied_url in (
        "https://badexact.example.com/mcp",
        "https://evil.example.net/mcp",
    ):
        with pytest.raises(ForbiddenError, match="MCP_ALLOWED_HTTP_DOMAINS"):
            policy.validate_connection(_ext_http_cfg(denied_url))

    # Unapproved server still rejected even with safe URL
    with pytest.raises(ForbiddenError, match="explicit approval"):
        policy.validate_connection(_ext_http_cfg("https://exact.example.com/mcp", approved=False))


def test_h2_stage_a_public_ip_accepted_and_non_global_ips_rejected() -> None:
    """Safe public IPs succeed when allowlisted; private, loopback, link-local, CGNAT, ULA, mapped, multicast, and reserved IPs fail."""
    settings = _prod_mcp_settings(
        MCP_ALLOWED_HTTP_DOMAINS=["93.184.216.34", "2606:4700:4700::1111"]
    )
    policy = MCPPolicyValidator(settings, dns_resolver=lambda h, p: [])

    policy.validate_connection(_ext_http_cfg("https://93.184.216.34/mcp"))
    policy.validate_connection(_ext_http_cfg("https://[2606:4700:4700::1111]/mcp"))

    # Test comprehensive non-global IP literals (even if DNS returns them or URL uses them directly)
    blocked_ips = [
        "127.0.0.1",          # IPv4 loopback
        "127.0.0.2",          # IPv4 loopback range
        "10.0.0.1",           # RFC1918
        "172.16.0.1",         # RFC1918
        "192.168.1.1",        # RFC1918
        "169.254.169.254",    # Cloud metadata link-local
        "100.64.0.1",         # CGNAT RFC 6598
        "0.0.0.0",            # Unspecified
        "224.0.0.1",          # Multicast
        "240.0.0.1",          # Reserved
        "::1",                # IPv6 loopback
        "::",                 # IPv6 unspecified
        "fc00::1",            # IPv6 ULA
        "fd12:3456::1",       # IPv6 ULA
        "fe80::1",            # IPv6 link-local
        "::ffff:127.0.0.1",   # IPv4-mapped loopback
        "::ffff:169.254.169.254",  # IPv4-mapped metadata
        "::ffff:10.0.0.1",    # IPv4-mapped RFC1918
        "ff02::1",            # IPv6 multicast
    ]
    for bad_ip in blocked_ips:
        host_fmt = f"[{bad_ip}]" if ":" in bad_ip else bad_ip
        with pytest.raises(ForbiddenError):
            policy.validate_connection(_ext_http_cfg(f"https://{host_fmt}/mcp"))


def test_h2_stage_a_dns_resolution_edge_cases() -> None:
    """DNS validation must accept public IPs and reject private, mixed, empty, or failing resolutions."""
    settings = _prod_mcp_settings(MCP_ALLOWED_HTTP_DOMAINS=["mcp.example.com"])

    # Public IP accepted
    PolicyOK = MCPPolicyValidator(settings, dns_resolver=lambda h, p: ["93.184.216.34"])
    PolicyOK.validate_connection(_ext_http_cfg("https://mcp.example.com/mcp"))

    # Private IP from DNS rejected
    policy_priv = MCPPolicyValidator(settings, dns_resolver=lambda h, p: ["10.20.30.40"])
    with pytest.raises(ForbiddenError, match="non-global address"):
        policy_priv.validate_connection(_ext_http_cfg("https://mcp.example.com/mcp"))

    # Mixed public + private IP from DNS rejected
    policy_mixed = MCPPolicyValidator(
        settings,
        dns_resolver=lambda h, p: ["93.184.216.34", "169.254.169.254"],
    )
    with pytest.raises(ForbiddenError, match="non-global address"):
        policy_mixed.validate_connection(_ext_http_cfg("https://mcp.example.com/mcp"))

    # Mixed public + CGNAT / IPv4-mapped rejected
    policy_cgnat = MCPPolicyValidator(
        settings,
        dns_resolver=lambda h, p: ["93.184.216.34", "::ffff:127.0.0.1"],
    )
    with pytest.raises(ForbiddenError, match="non-global address"):
        policy_cgnat.validate_connection(_ext_http_cfg("https://mcp.example.com/mcp"))

    # Empty DNS result rejected
    policy_empty = MCPPolicyValidator(settings, dns_resolver=lambda h, p: [])
    with pytest.raises(ForbiddenError, match="resolved to no addresses"):
        policy_empty.validate_connection(_ext_http_cfg("https://mcp.example.com/mcp"))

    # Resolution failure rejected
    def _fail_dns(host: str, port: int) -> list[str]:
        raise ForbiddenError(f"Unable to resolve MCP server hostname '{host}'.")

    policy_fail = MCPPolicyValidator(settings, dns_resolver=_fail_dns)
    with pytest.raises(ForbiddenError, match="Unable to resolve"):
        policy_fail.validate_connection(_ext_http_cfg("https://mcp.example.com/mcp"))

    # Default resolve_hostname_ips catches OSError safely
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("app.mcp.policy.socket.getaddrinfo", lambda *a, **kw: (_ for _ in ()).throw(OSError("nxdomain")))
        with pytest.raises(ForbiddenError, match="Unable to resolve"):
            resolve_hostname_ips("mcp.example.com", 443)


def test_h2_stage_a_url_obfuscation_ports_schemes_and_dev_localhost() -> None:
    """Reject URL obfuscation, zone IDs, creds, fragments, bad ports, and prod HTTP; preserve dev localhost opt-in."""
    prod_settings = _prod_mcp_settings(
        MCP_ALLOWED_HTTP_DOMAINS=["mcp.example.com"],
        MCP_ALLOWED_HTTP_PORTS=[443],
    )
    prod_policy = MCPPolicyValidator(prod_settings, dns_resolver=lambda h, p: ["93.184.216.34"])

    # Production rejects HTTP even for localhost
    for bad_http in ("http://localhost/mcp", "http://127.0.0.1/mcp", "http://[::1]/mcp"):
        with pytest.raises(ForbiddenError, match="must use HTTPS"):
            prod_policy.validate_connection(_ext_http_cfg(bad_http))

    # Reject disallowed ports
    with pytest.raises(ForbiddenError, match="MCP_ALLOWED_HTTP_PORTS"):
        prod_policy.validate_connection(_ext_http_cfg("https://mcp.example.com:5432/mcp"))

    # Reject credentials, fragments, bad schemes, zone IDs, obfuscated numeric/hex/octal IPs
    bad_syntax_urls = [
        "https://user:pass@mcp.example.com/mcp",
        "https://mcp.example.com/mcp#frag",
        "ftp://mcp.example.com/mcp",
        "https://[fe80::1%eth0]/mcp",
        "https://[fe80::1%25eth0]/mcp",
    ]
    for bad_url in bad_syntax_urls:
        with pytest.raises(BadRequestError):
            prod_policy.validate_connection(_ext_http_cfg(bad_url))

    for obf_url in (
        "https://2130706433/mcp",
        "https://0x7f000001/mcp",
        "https://0177.0.0.1/mcp",
        "https://127.1/mcp",
    ):
        with pytest.raises(ForbiddenError, match="Obfuscated IP"):
            prod_policy.validate_connection(_ext_http_cfg(obf_url))

    # Development localhost HTTP works ONLY when explicitly enabled
    dev_disabled = Settings(
        APP_ENV="development",
        MCP_ALLOWED_SERVERS=["ext-http"],
        MCP_APPROVED_EXTERNAL_SERVERS=["ext-http"],
        MCP_ALLOW_LOCALHOST_HTTP_IN_DEV=False,
        _env_file=None,
    )
    with pytest.raises(ForbiddenError):
        MCPPolicyValidator(dev_disabled).validate_connection(_ext_http_cfg("http://localhost/mcp"))

    dev_enabled = Settings(
        APP_ENV="development",
        MCP_ALLOWED_SERVERS=["ext-http"],
        MCP_APPROVED_EXTERNAL_SERVERS=["ext-http"],
        MCP_ALLOW_LOCALHOST_HTTP_IN_DEV=True,
        MCP_ALLOWED_HTTP_PORTS=[443, 8080],
        _env_file=None,
    )
    dev_policy = MCPPolicyValidator(dev_enabled)
    dev_policy.validate_connection(_ext_http_cfg("http://localhost/mcp"))
    dev_policy.validate_connection(_ext_http_cfg("http://localhost:8080/mcp"))
    dev_policy.validate_connection(_ext_http_cfg("http://127.0.0.1:8080/mcp"))
    dev_policy.validate_connection(_ext_http_cfg("http://[::1]:8080/mcp"))


# ---------------------------------------------------------------------------
# Stage B: Connection-time DNS/IP pinning, TLS SNI, redirect & proxy blocking
# ---------------------------------------------------------------------------


from collections.abc import Callable
from typing import Any

import httpcore
import httpx

from app.mcp.client_manager import (
    SSRFGuardedNetworkBackend,
    create_guarded_mcp_http_client,
)


class _FakeAsyncNetworkStream(httpcore.AsyncNetworkStream):
    """In-memory mock httpcore stream recording TLS SNI and serving scripted HTTP responses."""

    def __init__(self, responses: list[bytes]) -> None:
        self._responses = list(responses)
        self._current_buf = b""
        self.written_chunks: list[bytes] = []
        self.start_tls_hostnames: list[str | None] = []
        self.closed = False

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        if not self._current_buf and self._responses:
            self._current_buf = self._responses.pop(0)
        if not self._current_buf:
            return b""
        chunk = self._current_buf[:max_bytes]
        self._current_buf = self._current_buf[max_bytes:]
        return chunk

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.written_chunks.append(buffer)

    async def aclose(self) -> None:
        self.closed = True

    async def start_tls(
        self,
        ssl_context: Any,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        self.start_tls_hostnames.append(server_hostname)
        return self

    def get_extra_info(self, info: str) -> Any:
        return None


class _FakeInnerNetworkBackend(httpcore.AsyncNetworkBackend):
    """Mock low-level TCP backend recording exact hosts/ports passed after SSRF guard."""

    def __init__(self, stream_factory: Callable[[str, int], list[bytes]] | None = None) -> None:
        self._stream_factory = stream_factory or (
            lambda _host, _port: [
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
            ]
        )
        self.connect_calls: list[tuple[str, int]] = []
        self.streams: list[_FakeAsyncNetworkStream] = []
        self.raise_on_connect: Exception | None = None

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        self.connect_calls.append((host, port))
        if self.raise_on_connect is not None:
            raise self.raise_on_connect
        stream = _FakeAsyncNetworkStream(self._stream_factory(host, port))
        self.streams.append(stream)
        return stream

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        raise AssertionError("connect_unix_socket must never reach inner backend")

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(0)


def _stage_b_prod_settings(**overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "APP_ENV": "production",
        "ALLOWED_HOSTS": ["api.example.com"],
        "JWT_SECRET_KEY": "x9K2mP8qR4vT7wZ1bN5cF3hJ6lM0pS2uV8yA4dE7gI1k",
        "DATABASE_URL": "postgresql+psycopg://u:p@db:5432/nexus",
        "BI_READONLY_DATABASE_URL": "postgresql+psycopg://ro_u:ro_p@db:5432/nexus",
        "GEMINI_API_KEY": "m3N7pQ2rS6tV9xZ1bD4fH8jK0lM5nP7rT2vW6yA9cE3g",
        "MCP_ALLOWED_SERVERS": ["ext-http"],
        "MCP_APPROVED_EXTERNAL_SERVERS": ["ext-http"],
        "MCP_ALLOWED_HTTP_DOMAINS": ["mcp.example.com"],
        "MCP_ALLOWED_HTTP_PORTS": [443],
        "_env_file": None,
    }
    params.update(overrides)
    return Settings(**params)


@pytest.mark.asyncio
async def test_guarded_backend_pins_literal_ip_and_preserves_tls_sni() -> None:
    """Verify TCP connects to validated IPv4/IPv6 literal IPs while preserving TLS SNI hostname."""
    settings = _stage_b_prod_settings(
        MCP_ALLOWED_HTTP_DOMAINS=["mcp.example.com", "v6.example.com"],
    )
    dns_map = {
        "mcp.example.com": ["93.184.216.34"],
        "v6.example.com": ["2606:4700:4700::1111"],
    }
    policy = MCPPolicyValidator(settings, dns_resolver=lambda host, _port: dns_map[host])

    # IPv4 connection-time pinning + SNI check
    inner_v4 = _FakeInnerNetworkBackend()
    client_v4 = create_guarded_mcp_http_client(
        policy=policy,
        url="https://mcp.example.com/mcp",
        connect_timeout=5.0,
        read_timeout=10.0,
        inner_network_backend=inner_v4,
    )
    assert client_v4.trust_env is False
    assert client_v4.max_redirects == 0

    async with client_v4:
        resp = await client_v4.get("https://mcp.example.com/mcp")
        assert resp.status_code == 200

    assert inner_v4.connect_calls == [("93.184.216.34", 443)]
    assert len(inner_v4.streams) == 1
    assert inner_v4.streams[0].start_tls_hostnames == ["mcp.example.com"]
    assert b"Host: mcp.example.com\r\n" in b"".join(inner_v4.streams[0].written_chunks)
    assert inner_v4.streams[0].closed is True

    # IPv6 connection-time pinning + SNI check
    inner_v6 = _FakeInnerNetworkBackend()
    async with create_guarded_mcp_http_client(
        policy=policy,
        url="https://v6.example.com/mcp",
        connect_timeout=5.0,
        read_timeout=10.0,
        inner_network_backend=inner_v6,
    ) as client_v6:
        resp = await client_v6.get("https://v6.example.com/mcp")
        assert resp.status_code == 200

    assert inner_v6.connect_calls == [("2606:4700:4700::1111", 443)]
    assert inner_v6.streams[0].start_tls_hostnames == ["v6.example.com"]


@pytest.mark.asyncio
async def test_guarded_backend_blocks_dns_rebinding_mixed_ips_and_failures() -> None:
    """Verify DNS rebinding, mixed public/private IPs, DNS failure, and unix sockets fail closed."""
    settings = _stage_b_prod_settings(
        MCP_ALLOWED_HTTP_DOMAINS=["rebind.example.com"],
    )

    # 1. DNS rebinding: first resolution (validate_connection) returns public IP,
    #    second resolution (at connect_tcp time) flips to private/metadata IP.
    answers = iter([["93.184.216.34"], ["169.254.169.254"]])
    inner_rebind = _FakeInnerNetworkBackend()
    cfg = MCPServerConfig(
        server_id="ext-http",
        transport="streamable_http",
        url="https://rebind.example.com/mcp",
        is_external=True,
        approved=True,
        enabled=True,
    )
    manager = MCPClientManager(
        settings=settings,
        extra_servers=[cfg],
        dns_resolver=lambda _host, _port: next(answers),
        http_network_backend=inner_rebind,
    )
    with pytest.raises(ForbiddenError, match="non-global"):
        async with manager.open_session("ext-http"):
            pass
    assert inner_rebind.connect_calls == []

    # 2. Mixed public + private DNS records rejected before any TCP connect
    inner_mixed = _FakeInnerNetworkBackend()
    mixed_policy = MCPPolicyValidator(
        settings,
        dns_resolver=lambda _host, _port: ["93.184.216.34", "10.0.0.1"],
    )
    guarded_mixed = SSRFGuardedNetworkBackend(policy=mixed_policy, inner_backend=inner_mixed)
    with pytest.raises(ForbiddenError, match="non-global"):
        await guarded_mixed.connect_tcp("rebind.example.com", 443)
    assert inner_mixed.connect_calls == []

    # 3. DNS resolution failure / empty return fails closed
    empty_policy = MCPPolicyValidator(settings, dns_resolver=lambda _host, _port: [])
    guarded_empty = SSRFGuardedNetworkBackend(policy=empty_policy, inner_backend=inner_mixed)
    with pytest.raises(ForbiddenError, match="resolved to no addresses"):
        await guarded_empty.connect_tcp("rebind.example.com", 443)
    assert inner_mixed.connect_calls == []

    # 4. Unix domain socket rejected explicitly
    with pytest.raises(ForbiddenError, match="Unix domain sockets"):
        await guarded_empty.connect_unix_socket("/var/run/docker.sock")


@pytest.mark.asyncio
async def test_guarded_http_client_disables_redirects_and_env_proxies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify redirects (307/308) are not followed and HTTP_PROXY/HTTPS_PROXY are ignored."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")

    settings = _stage_b_prod_settings()
    redirect_payload = (
        b"HTTP/1.1 307 Temporary Redirect\r\n"
        b"Location: https://169.254.169.254/latest/meta-data\r\n"
        b"Content-Length: 0\r\n\r\n"
    )
    inner = _FakeInnerNetworkBackend(stream_factory=lambda _h, _p: [redirect_payload])
    policy = MCPPolicyValidator(settings, dns_resolver=lambda _h, _p: ["93.184.216.34"])

    # Direct client refuses to follow redirect even if follow_redirects=True is passed
    async with create_guarded_mcp_http_client(
        policy=policy,
        url="https://mcp.example.com/mcp",
        connect_timeout=5.0,
        read_timeout=10.0,
        inner_network_backend=inner,
    ) as client:
        assert client.trust_env is False
        assert client.max_redirects == 0
        with pytest.raises(httpx.TooManyRedirects):
            await client.get("https://mcp.example.com/mcp", follow_redirects=True)
    # Only connected once to 93.184.216.34; ignored proxy 127.0.0.1 and never followed 169.254.169.254
    assert inner.connect_calls == [("93.184.216.34", 443)]

    # End-to-end via MCPClientManager.open_session raises ForbiddenError on 307 without touching target
    inner_mcp = _FakeInnerNetworkBackend(stream_factory=lambda _h, _p: [redirect_payload])
    cfg = MCPServerConfig(
        server_id="ext-http",
        transport="streamable_http",
        url="https://mcp.example.com/mcp",
        is_external=True,
        approved=True,
        enabled=True,
    )
    manager = MCPClientManager(
        settings=settings,
        extra_servers=[cfg],
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
        http_network_backend=inner_mcp,
    )
    with pytest.raises(ForbiddenError, match="redirects"):
        async with manager.open_session("ext-http"):
            pass
    assert inner_mcp.connect_calls == [("93.184.216.34", 443)]


@pytest.mark.asyncio
async def test_streamable_http_session_lifecycle_and_error_cleanup() -> None:
    """Verify real streamable_http_client handshake over guarded backend and timeout cleanup."""
    settings = _stage_b_prod_settings(
        MCP_CONNECT_TIMEOUT_SECONDS=5.0,
        MCP_TOOL_TIMEOUT_SECONDS=10.0,
    )
    cfg = MCPServerConfig(
        server_id="ext-http",
        transport="streamable_http",
        url="https://mcp.example.com/mcp",
        is_external=True,
        approved=True,
        enabled=True,
    )

    init_body = (
        b'{"jsonrpc":"2.0","id":0,"result":{"protocolVersion":"2025-03-26",'
        b'"capabilities":{},"serverInfo":{"name":"ext","version":"1.0"}}}'
    )
    init_http = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        b"Mcp-Session-Id: sess-123\r\n"
        b"Content-Length: " + str(len(init_body)).encode("ascii") + b"\r\n\r\n" + init_body
    )
    ok_http = b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n"

    call_count = 0

    def _responses(_host: str, _port: int) -> list[bytes]:
        nonlocal call_count
        call_count += 1
        return [init_http, ok_http]

    inner_ok = _FakeInnerNetworkBackend(stream_factory=_responses)
    manager = MCPClientManager(
        settings=settings,
        extra_servers=[cfg],
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
        http_network_backend=inner_ok,
    )
    async with manager.open_session("ext-http") as session:
        assert session is not None

    assert len(inner_ok.connect_calls) >= 1
    assert all(call == ("93.184.216.34", 443) for call in inner_ok.connect_calls)
    assert all(s.start_tls_hostnames == ["mcp.example.com"] for s in inner_ok.streams)
    assert all(s.closed for s in inner_ok.streams)

    # Timeout during connect maps cleanly to AITimeoutError and never hangs
    inner_timeout = _FakeInnerNetworkBackend()
    inner_timeout.raise_on_connect = TimeoutError("simulated connect timeout")
    timeout_manager = MCPClientManager(
        settings=settings,
        extra_servers=[cfg],
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
        http_network_backend=inner_timeout,
    )
    with pytest.raises(AITimeoutError, match="Timed out connecting"):
        async with timeout_manager.open_session("ext-http"):
            pass
    assert inner_timeout.connect_calls == [("93.184.216.34", 443)]



