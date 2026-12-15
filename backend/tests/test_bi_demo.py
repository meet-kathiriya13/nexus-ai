"""Tests for Phase 6/10.2 BI demo migration, seed integrity, discovery, and security hardening."""

from decimal import Decimal
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.services.analytics_db_service import AnalyticsDBService
from app.services.sql_validator import SQLValidationError, SQLValidator

_INTERNAL_APP_TABLES = [
    "users",
    "alembic_version",
    "documents",
    "conversations",
    "conversation_messages",
    "approval_requests",
    "approval_audit_events",
    "user_memories",
    "agent_checkpoints",
    "agent_checkpoint_writes",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
    "checkpoint_migrations",
]


def _setup_migrated_db(tmp_path: Path) -> tuple[Config, Settings, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "bi_demo_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    settings = Settings(
        APP_NAME="NEXUS AI BI Demo Test",
        APP_VERSION="0.1.0-test",
        APP_ENV="test",
        DEBUG=False,
        LOG_LEVEL="WARNING",
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        SQL_QUERY_ROW_LIMIT=100,
        SQL_QUERY_TIMEOUT_SECONDS=5,
        _env_file=None,
    )
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    return alembic_cfg, settings, engine


def test_bi_migration_tables_constraints_and_seed_integrity(tmp_path: Path) -> None:
    """Verify BI table creation, FK/check constraints, and synthetic dataset integrity."""
    _, _, engine = _setup_migrated_db(tmp_path)
    inspector = inspect(engine)
    table_names = set(inspector.get_table_names())
    assert {"customers", "products", "orders", "order_items"}.issubset(table_names)

    order_fks = {fk["referred_table"] for fk in inspector.get_foreign_keys("orders")}
    item_fks = {fk["referred_table"] for fk in inspector.get_foreign_keys("order_items")}
    assert order_fks == {"customers"}
    assert item_fks == {"orders", "products"}

    with engine.connect() as conn:
        cust_count = conn.execute(text("SELECT COUNT(*) FROM customers")).scalar_one()
        prod_count = conn.execute(text("SELECT COUNT(*) FROM products")).scalar_one()
        ord_count = conn.execute(text("SELECT COUNT(*) FROM orders")).scalar_one()
        item_count = conn.execute(text("SELECT COUNT(*) FROM order_items")).scalar_one()

        assert 6 <= cust_count <= 8
        assert 5 <= prod_count <= 6
        assert 12 <= ord_count <= 15
        assert 20 <= item_count <= 30

        mismatches = conn.execute(
            text(
                """
                SELECT o.id, o.total_amount, COALESCE(SUM(oi.line_total), 0) AS calc_total
                FROM orders o
                LEFT JOIN order_items oi ON oi.order_id = o.id
                GROUP BY o.id, o.total_amount
                HAVING ROUND(o.total_amount, 2) <> ROUND(COALESCE(SUM(oi.line_total), 0), 2)
                """
            )
        ).all()
        assert mismatches == []

    # Check constraint rejects negative unit_price / invalid status
    with engine.begin() as conn:
        if engine.dialect.name == "sqlite":
            conn.execute(text("PRAGMA foreign_keys = ON"))
        with pytest.raises(IntegrityError):
            conn.execute(
                text(
                    "INSERT INTO products (sku, name, category, unit_price, is_active) "
                    "VALUES ('BAD-1', 'Invalid', 'Analytics', -10.00, 1)"
                )
            )


def test_bi_discovery_and_readonly_analytics_queries(tmp_path: Path) -> None:
    """Verify default BI discovery exposes all 4 demo tables and read-only queries execute cleanly."""
    _, settings, engine = _setup_migrated_db(tmp_path)
    analytics = AnalyticsDBService(engine=engine, settings=settings)

    discovered = analytics.list_permitted_tables()
    assert sorted(item.table_name for item in discovered) == [
        "customers",
        "order_items",
        "orders",
        "products",
    ]

    schema_info = analytics.inspect_table_schema("order_items")
    col_names = {c.name for c in schema_info.columns}
    assert {"id", "order_id", "product_id", "quantity", "unit_price", "line_total"}.issubset(
        col_names
    )

    # Regional completed revenue query joining customers and orders
    region_res = analytics.execute_readonly_sql(
        """
        SELECT c.region, SUM(o.total_amount) AS completed_revenue
        FROM orders o
        JOIN customers c ON c.id = o.customer_id
        WHERE o.status = 'completed'
        GROUP BY c.region
        ORDER BY completed_revenue DESC
        """
    )
    assert region_res.row_count == 3
    assert set(region_res.tables_accessed) == {"orders", "customers"}
    na_row = next(r for r in region_res.rows if r["region"] == "North America")
    assert Decimal(str(na_row["completed_revenue"])) > Decimal("0")

    # CTE + JOIN across order_items and products
    top_products = analytics.execute_readonly_sql(
        """
        WITH product_sales AS (
            SELECT p.name AS product_name, SUM(oi.line_total) AS revenue
            FROM order_items oi
            JOIN products p ON p.id = oi.product_id
            JOIN orders o ON o.id = oi.order_id
            WHERE o.status = 'completed'
            GROUP BY p.name
        )
        SELECT product_name, revenue FROM product_sales ORDER BY revenue DESC LIMIT 3
        """
    )
    assert top_products.row_count == 3


@pytest.mark.parametrize("internal_table", _INTERNAL_APP_TABLES)
def test_internal_application_tables_are_hard_blocked(
    tmp_path: Path, internal_table: str
) -> None:
    """Verify every internal auth/RAG/HITL/memory/checkpoint table is rejected even if allowlisted."""
    _, settings, engine = _setup_migrated_db(tmp_path)
    validator = SQLValidator(
        allowed_tables=[*settings.BI_ALLOWED_TABLES, internal_table],
        allowed_schemas=["public"],
        max_rows=100,
    )
    assert internal_table not in validator.allowed_tables

    analytics = AnalyticsDBService(engine=engine, settings=settings, validator=validator)
    with pytest.raises(SQLValidationError):
        analytics.execute_readonly_sql(f"SELECT * FROM {internal_table}")
    with pytest.raises(BadRequestError):
        analytics.inspect_table_schema(internal_table)


@pytest.mark.parametrize(
    "mutating_sql",
    [
        "INSERT INTO customers (company_name, segment, region, industry) VALUES ('X', 'smb', 'EMEA', 'Tech')",
        "UPDATE products SET unit_price = 0 WHERE id = 1",
        "DELETE FROM orders WHERE id = 1",
        "DROP TABLE order_items",
        "ALTER TABLE customers ADD COLUMN extra TEXT",
        "TRUNCATE TABLE orders",
        "CREATE TABLE rogue (id INT)",
    ],
)
def test_bi_rejects_mutating_and_ddl_statements(tmp_path: Path, mutating_sql: str) -> None:
    """Verify INSERT, UPDATE, DELETE, and DDL statements are rejected before execution."""
    _, settings, engine = _setup_migrated_db(tmp_path)
    analytics = AnalyticsDBService(engine=engine, settings=settings)

    with pytest.raises(SQLValidationError):
        analytics.execute_readonly_sql(mutating_sql)


def test_bi_migration_downgrade_and_reupgrade_preserves_app_data(tmp_path: Path) -> None:
    """Verify reversible downgrade removes only BI tables and preserves existing application records."""
    alembic_cfg, _, engine = _setup_migrated_db(tmp_path)

    # Seed an application user record that must survive BI downgrade + upgrade
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO users (id, email, full_name, hashed_password, is_active)
                VALUES ('11111111-1111-1111-1111-111111111111', 'keep@example.com', 'Keep User', 'hash', 1)
                """
            )
        )

    command.downgrade(alembic_cfg, "0003_phase9_approval_memory")
    insp_after_down = inspect(engine)
    down_tables = set(insp_after_down.get_table_names())
    assert "users" in down_tables
    assert {"customers", "products", "orders", "order_items"}.isdisjoint(down_tables)

    with engine.connect() as conn:
        kept = conn.execute(
            text("SELECT email FROM users WHERE email = 'keep@example.com'")
        ).scalar_one()
        assert kept == "keep@example.com"

    command.upgrade(alembic_cfg, "head")
    insp_after_up = inspect(engine)
    up_tables = set(insp_after_up.get_table_names())
    assert {"customers", "products", "orders", "order_items", "users"}.issubset(up_tables)

    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM customers")).scalar_one() == 7
        assert conn.execute(text("SELECT COUNT(*) FROM orders")).scalar_one() == 14
        kept = conn.execute(
            text("SELECT email FROM users WHERE email = 'keep@example.com'")
        ).scalar_one()
        assert kept == "keep@example.com"
