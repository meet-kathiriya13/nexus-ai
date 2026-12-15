"""Tests for Phase 6 Business Intelligence SQL validation, read-only DB, NL-to-SQL, and tools."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from app.api.deps import get_agent_service, get_analytics_db_service, get_nl_to_sql_service, get_tool_registry
from app.core.config import Settings
from app.core.exceptions import AITimeoutError, BadRequestError
from app.main import create_app
from app.services.agent_service import AgentService
from app.services.analytics_db_service import AnalyticsDBService
from app.services.chat_service import ConversationContextStore
from app.services.gemini_service import GeminiService
from app.services.nl_to_sql_service import NLToSQLService
from app.services.sql_validator import SQLValidationError, SQLValidator
from app.tools.builtin import create_default_tool_registry

_REGISTER_URL = "/api/v1/auth/register"
_LOGIN_URL = "/api/v1/auth/login"
_AGENT_RUN_URL = "/api/v1/agent/run"
_AGENT_TOOLS_URL = "/api/v1/agent/tools"


class _ScriptedGeminiClient:
    """Mock `google.genai.Client` returning scripted responses for NL-to-SQL tests."""

    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self.calls: list[dict[str, Any]] = []

        async def _generate_content(*, model: str, contents: Any, config: Any) -> Any:
            self.calls.append({"model": model, "contents": contents, "config": config})
            reply = self._texts.pop(0) if self._texts else "{}"
            return SimpleNamespace(
                text=reply,
                usage_metadata=SimpleNamespace(
                    prompt_token_count=30,
                    candidates_token_count=15,
                    total_token_count=45,
                ),
            )

        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))


class _FakeToolCallingLLM:
    """Scripted LangChain model for verifying agent selection of BI tools."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.bound_tools: list[Any] = []
        self.invocations: list[list[Any]] = []

    def bind_tools(self, tools: list[Any]) -> "_FakeToolCallingLLM":
        self.bound_tools = list(tools)
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.invocations.append(list(messages))
        return self._responses.pop(0)


def _create_isolated_bi_db(tmp_path: Path) -> tuple[Settings, Any]:
    """Create a temporary SQLite DB migrated with `users` + seeded business tables."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "bi_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    with engine.begin() as conn:
        for tbl in ("order_items", "orders", "products", "customers"):
            conn.execute(text(f"DROP TABLE IF EXISTS {tbl}"))
        conn.execute(
            text(
                """
                CREATE TABLE customers (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    tier TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE products (
                    id INTEGER PRIMARY KEY,
                    sku TEXT NOT NULL,
                    name TEXT NOT NULL,
                    unit_price REAL NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE orders (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    product_id INTEGER NOT NULL,
                    quantity INTEGER NOT NULL,
                    total_amount REAL NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text("INSERT INTO customers (id, name, tier) VALUES (1, 'Acme Corp', 'Enterprise'), (2, 'Beta LLC', 'Growth')")
        )
        conn.execute(
            text("INSERT INTO products (id, sku, name, unit_price) VALUES (1, 'NX-100', 'Analytics Suite', 500.0), (2, 'NX-200', 'Agent Core', 250.0)")
        )
        conn.execute(
            text(
                "INSERT INTO orders (id, customer_id, product_id, quantity, total_amount, status) VALUES "
                "(1, 1, 1, 2, 1000.0, 'completed'), "
                "(2, 1, 2, 1, 250.0, 'completed'), "
                "(3, 2, 2, 3, 750.0, 'pending')"
            )
        )

    settings = Settings(
        APP_NAME="NEXUS AI BI Test",
        APP_VERSION="0.1.0-test",
        APP_ENV="test",
        DEBUG=False,
        LOG_LEVEL="WARNING",
        API_V1_PREFIX="/api/v1",
        BACKEND_CORS_ORIGINS=["http://localhost:3000"],
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        GEMINI_API_KEY="fake-gemini-key",
        GEMINI_MODEL="gemini-2.5-flash",
        SQL_QUERY_ROW_LIMIT=2,
        SQL_QUERY_TIMEOUT_SECONDS=5,
        BI_ALLOWED_TABLES=["customers", "products", "orders", "users", "alembic_version"],
        BI_ALLOWED_SCHEMAS=["public"],
        _env_file=None,
    )
    return settings, engine


def _register_and_login(client: TestClient, email: str) -> str:
    reg = client.post(
        _REGISTER_URL,
        json={"email": email, "full_name": "BI Analyst", "password": "StrongPass123"},
    )
    assert reg.status_code == 201
    login = client.post(_LOGIN_URL, json={"email": email, "password": "StrongPass123"})
    assert login.status_code == 200
    return str(login.json()["access_token"])


# --- 1. SQLValidator Allowlist & Security Tests ---


def test_sql_validator_allows_select_cte_and_enforces_row_limit() -> None:
    """Validator should permit safe SELECT/CTE queries and clamp LIMIT to max_rows."""
    validator = SQLValidator(
        allowed_tables=["customers", "orders"],
        allowed_schemas=["public"],
        max_rows=50,
    )

    simple = validator.validate("SELECT id, total_amount FROM orders WHERE status = 'completed';")
    assert simple.tables_accessed == ("orders",)
    assert "LIMIT 50" in simple.sql.upper()

    clamped = validator.validate("SELECT id FROM orders LIMIT 500")
    assert "LIMIT 50" in clamped.sql.upper()
    assert "500" not in clamped.sql

    within_limit = validator.validate("SELECT id FROM orders LIMIT 10")
    assert "LIMIT 10" in within_limit.sql.upper()

    cte = validator.validate(
        """
        WITH customer_totals AS (
            SELECT customer_id, SUM(total_amount) AS rev
            FROM orders
            GROUP BY customer_id
        )
        SELECT c.name, ct.rev
        FROM customers c
        JOIN customer_totals ct ON ct.customer_id = c.id
        """
    )
    assert cte.had_cte is True
    assert set(cte.tables_accessed) == {"orders", "customers"}


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "",
        "   ",
        "INSERT INTO orders (id, total_amount) VALUES (99, 10)",
        "UPDATE orders SET total_amount = 0",
        "DELETE FROM orders WHERE id = 1",
        "DROP TABLE orders",
        "ALTER TABLE orders ADD COLUMN hack TEXT",
        "TRUNCATE TABLE orders",
        "CREATE TABLE evil (id INT)",
        "GRANT ALL ON orders TO PUBLIC",
        "REVOKE ALL ON orders FROM nexus_user",
        "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
        "SELECT * INTO new_orders FROM orders",
        "SELECT * FROM orders FOR UPDATE",
        "SELECT * FROM orders; DROP TABLE orders",
        "SELECT * FROM orders; SELECT * FROM customers",
        "SELECT * FROM users",
        "SELECT * FROM alembic_version",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM secret_payroll",
        "SELECT pg_sleep(10) FROM orders",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT * FROM nexus_ai.public.orders",
        "SELECT * FROM pg_statistic",
        "EXPLAIN ANALYZE DELETE FROM orders",
    ],
)
def test_sql_validator_rejects_dangerous_and_unpermitted_queries(unsafe_sql: str) -> None:
    """Validator must block all write, multi-statement, catalog, and non-allowlisted SQL."""
    validator = SQLValidator(
        allowed_tables=["customers", "orders", "users", "alembic_version", "pg_statistic"],
        allowed_schemas=["public"],
        max_rows=100,
    )
    assert "pg_statistic" not in validator.allowed_tables
    with pytest.raises(SQLValidationError):
        validator.validate(unsafe_sql)


# --- 2. Read-Only AnalyticsDBService & Schema Discovery Tests ---


def test_analytics_db_schema_discovery_and_readonly_execution(tmp_path: Path) -> None:
    """Schema discovery and query execution must exclude sensitive tables and enforce row limits."""
    settings, engine = _create_isolated_bi_db(tmp_path)
    try:
        analytics_db = AnalyticsDBService(engine=engine, settings=settings)

        # Even though `users` and `alembic_version` were passed in BI_ALLOWED_TABLES,
        # SQLValidator hard-blocks them from discovery and querying.
        tables = [t.table_name for t in analytics_db.list_permitted_tables()]
        assert tables == ["customers", "orders", "products"]
        assert "users" not in tables
        assert "alembic_version" not in tables

        schema = analytics_db.inspect_table_schema("orders")
        col_names = [c.name for c in schema.columns]
        assert "total_amount" in col_names

        with pytest.raises(BadRequestError):
            analytics_db.inspect_table_schema("users")

        # SQL_QUERY_ROW_LIMIT=2 on 3 seeded orders -> returns 2 rows cleanly
        res = analytics_db.execute_readonly_sql(
            "SELECT id, total_amount FROM orders ORDER BY id ASC"
        )
        assert res.row_count == 2
        assert res.rows == [
            {"id": 1, "total_amount": 1000.0},
            {"id": 2, "total_amount": 250.0},
        ]

        # Parameterized query support
        param_res = analytics_db.execute_readonly_sql(
            "SELECT id, status FROM orders WHERE status = :status ORDER BY id ASC",
            params={"status": "pending"},
        )
        assert param_res.row_count == 1
        assert param_res.rows[0]["status"] == "pending"

        # Invalid parameter name rejected
        with pytest.raises(SQLValidationError):
            analytics_db.execute_readonly_sql(
                "SELECT id FROM orders",
                params={"bad-param;": 1},
            )
    finally:
        engine.dispose()


def test_analytics_db_handles_statement_timeout_safely(tmp_path: Path) -> None:
    """Database statement timeout errors must map to AITimeoutError without leaking credentials."""
    settings, engine = _create_isolated_bi_db(tmp_path)
    try:
        class _FakeConn:
            dialect = SimpleNamespace(name="postgresql")

            def execute(self, stmt: Any, params: Any = None) -> Any:
                sql_str = str(stmt)
                if "SELECT" in sql_str and "orders" in sql_str:
                    raise OperationalError(
                        "SELECT * FROM orders",
                        {},
                        RuntimeError("canceling statement due to statement timeout postgresql://secret:pw@host"),
                    )
                return SimpleNamespace(keys=lambda: [], fetchmany=lambda n: [])

            def rollback(self) -> None:
                return None

            def __enter__(self) -> "_FakeConn":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

        fake_engine = SimpleNamespace(connect=lambda: _FakeConn(), dialect=SimpleNamespace(name="postgresql"))
        analytics_db = AnalyticsDBService(engine=fake_engine, settings=settings)  # type: ignore[arg-type]

        with pytest.raises(AITimeoutError) as exc_info:
            analytics_db.execute_readonly_sql("SELECT id FROM orders")
        assert "secret:pw" not in exc_info.value.message
    finally:
        engine.dispose()


# --- 3. NL-to-SQL Service Tests (Mocked Gemini) ---


@pytest.mark.asyncio
async def test_nl_to_sql_generates_validates_executes_and_explains(tmp_path: Path) -> None:
    """NLToSQLService should pass permitted schema only, validate SQL, execute, and explain."""
    settings, engine = _create_isolated_bi_db(tmp_path)
    try:
        analytics_db = AnalyticsDBService(engine=engine, settings=settings)
        fake_client = _ScriptedGeminiClient(
            [
                json.dumps(
                    {
                        "sql": (
                            "SELECT c.name, SUM(o.total_amount) AS revenue "
                            "FROM orders o JOIN customers c ON c.id = o.customer_id "
                            "GROUP BY c.name ORDER BY revenue DESC LIMIT 10"
                        )
                    }
                ),
                "Acme Corp leads revenue with $1,250.00 across completed orders.",
            ]
        )
        gemini = GeminiService(settings=settings, client_factory=lambda _: fake_client)
        nl_to_sql = NLToSQLService(
            analytics_db=analytics_db,
            gemini_service=gemini,
            settings=settings,
        )

        answer = await nl_to_sql.answer_question("Which customer has the highest revenue?")
        assert "Acme Corp" in answer.answer
        assert answer.row_count == 2
        assert answer.rows[0]["name"] == "Acme Corp"
        assert answer.rows[0]["revenue"] == 1250.0
        assert set(answer.tables_accessed) == {"orders", "customers"}

        # Ensure sensitive table `users` was NOT included in the schema sent to Gemini
        gen_prompt_text = fake_client.calls[0]["contents"][0].parts[0].text
        assert "orders" in gen_prompt_text
        assert "users" not in gen_prompt_text
    finally:
        engine.dispose()


@pytest.mark.asyncio
async def test_nl_to_sql_blocks_malicious_sql_from_llm_before_execution(tmp_path: Path) -> None:
    """Even if the LLM outputs destructive SQL, SQLValidator must reject it before execution."""
    settings, engine = _create_isolated_bi_db(tmp_path)
    try:
        analytics_db = AnalyticsDBService(engine=engine, settings=settings)
        fake_client = _ScriptedGeminiClient(
            ['{"sql": "DELETE FROM orders; SELECT * FROM users"}']
        )
        gemini = GeminiService(settings=settings, client_factory=lambda _: fake_client)
        nl_to_sql = NLToSQLService(
            analytics_db=analytics_db,
            gemini_service=gemini,
            settings=settings,
        )

        with pytest.raises(SQLValidationError):
            await nl_to_sql.answer_question("Delete all orders")

        # Verify orders rows were untouched
        check = analytics_db.execute_readonly_sql("SELECT COUNT(*) AS cnt FROM orders")
        assert check.rows[0]["cnt"] == 3
    finally:
        engine.dispose()


# --- 4. BI Tools Registration & LangGraph Agent Integration Tests ---


def test_agent_integrates_bi_tools_preserves_phase5_and_isolates_users(
    tmp_path: Path,
) -> None:
    """Agent should list all 6 tools, invoke BI tools safely, contain SQL errors, and isolate users."""
    settings, bi_engine = _create_isolated_bi_db(tmp_path)
    try:
        analytics_db = AnalyticsDBService(engine=bi_engine, settings=settings)
        fake_gemini_client = _ScriptedGeminiClient(
            [
                '{"sql": "SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status ORDER BY status"}',
                "There are 2 completed orders and 1 pending order.",
            ]
        )
        gemini = GeminiService(settings=settings, client_factory=lambda _: fake_gemini_client)
        nl_to_sql = NLToSQLService(
            analytics_db=analytics_db,
            gemini_service=gemini,
            settings=settings,
        )
        registry = create_default_tool_registry(analytics_db=analytics_db, nl_to_sql=nl_to_sql)
        store = ConversationContextStore()

        fake_llm = _FakeToolCallingLLM(
            responses=[
                # User A asks about business data -> agent selects ask_business_data
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "ask_business_data",
                            "args": {"question": "How many orders do we have by status?"},
                            "id": "call_bi_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="There are 2 completed orders and 1 pending order."),
                # User B asks with same conversation_id -> isolated, selects calculator (preserved!)
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculator",
                            "args": {"expression": "10 + 5"},
                            "id": "call_calc_b",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="10 + 5 equals 15."),
            ]
        )

        app = create_app(settings_override=settings)
        app.dependency_overrides[get_analytics_db_service] = lambda: analytics_db
        app.dependency_overrides[get_nl_to_sql_service] = lambda: nl_to_sql
        app.dependency_overrides[get_tool_registry] = lambda: registry
        app.dependency_overrides[get_agent_conversation_store_override := __import__("app.api.deps", fromlist=["get_agent_conversation_store"]).get_agent_conversation_store] = lambda: store
        app.dependency_overrides[get_agent_service] = lambda: AgentService(
            settings=settings,
            tool_registry=registry,
            context_store=store,
            llm_factory=lambda _: fake_llm,
        )

        with TestClient(app) as client:
            token_a = _register_and_login(client, "bi.a@example.com")
            token_b = _register_and_login(client, "bi.b@example.com")

            # 1. Tool discovery includes Phase 5 + Phase 6 tools
            tools_resp = client.get(
                _AGENT_TOOLS_URL,
                headers={"Authorization": f"Bearer {token_a}"},
            )
            assert tools_resp.status_code == 200
            names = [item["name"] for item in tools_resp.json()]
            assert names == [
                "calculator",
                "current_datetime",
                "list_database_tables",
                "inspect_table_schema",
                "execute_readonly_sql",
                "ask_business_data",
            ]

            # 2. User A business question invokes ask_business_data
            resp_a = client.post(
                _AGENT_RUN_URL,
                json={
                    "message": "How many orders do we have by status?",
                    "conversation_id": "shared-conv-id",
                },
                headers={"Authorization": f"Bearer {token_a}"},
            )
            assert resp_a.status_code == 200
            data_a = resp_a.json()
            assert data_a["status"] == "completed"
            assert data_a["tools_used"][0]["tool_name"] == "ask_business_data"
            assert data_a["tools_used"][0]["status"] == "success"
            tool_payload = json.loads(data_a["tools_used"][0]["output"])
            assert tool_payload["row_count"] == 2

            # 3. User B using same conversation_id stays isolated and still uses calculator
            resp_b = client.post(
                _AGENT_RUN_URL,
                json={
                    "message": "What is 10 + 5?",
                    "conversation_id": "shared-conv-id",
                },
                headers={"Authorization": f"Bearer {token_b}"},
            )
            assert resp_b.status_code == 200
            data_b = resp_b.json()
            assert data_b["tools_used"][0]["tool_name"] == "calculator"
            assert data_b["tools_used"][0]["output"] == "15"
            # User B's LLM invocation has only SystemMessage + User B's single HumanMessage
            assert len(fake_llm.invocations[2]) == 2
    finally:
        bi_engine.dispose()


@pytest.mark.asyncio
async def test_execute_readonly_sql_tool_contains_validation_errors(tmp_path: Path) -> None:
    """ToolRegistry executing execute_readonly_sql with unsafe SQL returns contained error output."""
    settings, engine = _create_isolated_bi_db(tmp_path)
    try:
        analytics_db = AnalyticsDBService(engine=engine, settings=settings)
        gemini = GeminiService(settings=settings)
        nl_to_sql = NLToSQLService(
            analytics_db=analytics_db,
            gemini_service=gemini,
            settings=settings,
        )
        registry = create_default_tool_registry(analytics_db=analytics_db, nl_to_sql=nl_to_sql)

        res = await registry.execute(
            "execute_readonly_sql",
            {"sql": "DROP TABLE orders"},
            call_id="call_bad_sql",
        )
        assert res.status == "error"
        assert "read-only SELECT" in res.output
    finally:
        engine.dispose()

