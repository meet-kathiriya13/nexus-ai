"""Create BI demo tables (customers, products, orders, order_items) and synthetic data.

Revision ID: 0004_create_bi_demo_tables
Revises: 0003_phase9_approval_memory
Create Date: 2026-12-09

"""

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0004_create_bi_demo_tables"
down_revision: Union[str, None] = "0003_phase9_approval_memory"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_SEED_TS = datetime(2026, 1, 15, 9, 0, 0, tzinfo=timezone.utc)


def upgrade() -> None:
    customers_table = op.create_table(
        "customers",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("company_name", sa.String(length=150), nullable=False),
        sa.Column("segment", sa.String(length=50), nullable=False),
        sa.Column("region", sa.String(length=64), nullable=False),
        sa.Column("industry", sa.String(length=80), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_customers")),
    )
    op.create_index("ix_customers_region", "customers", ["region"], unique=False)
    op.create_index("ix_customers_segment", "customers", ["segment"], unique=False)

    products_table = op.create_table(
        "products",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("sku", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=150), nullable=False),
        sa.Column("category", sa.String(length=80), nullable=False),
        sa.Column("unit_price", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("unit_price >= 0", name=op.f("ck_products_unit_price_non_negative")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_products")),
        sa.UniqueConstraint("sku", name=op.f("uq_products_sku")),
    )
    op.create_index("ix_products_category", "products", ["category"], unique=False)

    orders_table = op.create_table(
        "orders",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("order_number", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("order_date", sa.Date(), nullable=False),
        sa.Column("total_amount", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("total_amount >= 0", name=op.f("ck_orders_total_amount_non_negative")),
        sa.CheckConstraint(
            "status IN ('completed', 'pending', 'refunded')",
            name=op.f("ck_orders_valid_status"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.id"],
            name=op.f("fk_orders_customer_id_customers"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_orders")),
        sa.UniqueConstraint("order_number", name=op.f("uq_orders_order_number")),
    )
    op.create_index("ix_orders_customer_id", "orders", ["customer_id"], unique=False)
    op.create_index("ix_orders_status_date", "orders", ["status", "order_date"], unique=False)

    order_items_table = op.create_table(
        "order_items",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("order_id", sa.Integer(), nullable=False),
        sa.Column("product_id", sa.Integer(), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("unit_price", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("line_total", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("quantity > 0", name=op.f("ck_order_items_quantity_positive")),
        sa.CheckConstraint("unit_price >= 0", name=op.f("ck_order_items_unit_price_non_negative")),
        sa.CheckConstraint("line_total >= 0", name=op.f("ck_order_items_line_total_non_negative")),
        sa.ForeignKeyConstraint(
            ["order_id"],
            ["orders.id"],
            name=op.f("fk_order_items_order_id_orders"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["product_id"],
            ["products.id"],
            name=op.f("fk_order_items_product_id_products"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_order_items")),
    )
    op.create_index("ix_order_items_order_id", "order_items", ["order_id"], unique=False)
    op.create_index("ix_order_items_product_id", "order_items", ["product_id"], unique=False)

    # Synthetic demo dataset: 7 customers, 6 products, 14 orders, 24 order items
    op.bulk_insert(
        customers_table,
        [
            {"id": 1, "company_name": "Apex Logistics", "segment": "enterprise", "region": "North America", "industry": "Supply Chain", "created_at": _SEED_TS},
            {"id": 2, "company_name": "Meridian Retail", "segment": "mid_market", "region": "EMEA", "industry": "E-Commerce", "created_at": _SEED_TS},
            {"id": 3, "company_name": "Horizon BioLabs", "segment": "enterprise", "region": "APAC", "industry": "Biotech", "created_at": _SEED_TS},
            {"id": 4, "company_name": "Northstar FinTech", "segment": "enterprise", "region": "North America", "industry": "Financial Services", "created_at": _SEED_TS},
            {"id": 5, "company_name": "Solstice Energy", "segment": "mid_market", "region": "EMEA", "industry": "Clean Energy", "created_at": _SEED_TS},
            {"id": 6, "company_name": "Pacific Freight", "segment": "smb", "region": "APAC", "industry": "Maritime", "created_at": _SEED_TS},
            {"id": 7, "company_name": "Crescent Media", "segment": "smb", "region": "North America", "industry": "Digital Media", "created_at": _SEED_TS},
        ],
    )

    op.bulk_insert(
        products_table,
        [
            {"id": 1, "sku": "NX-CORE-100", "name": "Nexus Core License", "category": "Analytics", "unit_price": Decimal("1200.00"), "is_active": True, "created_at": _SEED_TS},
            {"id": 2, "sku": "NX-FLOW-200", "name": "Workflow Orchestrator", "category": "Automation", "unit_price": Decimal("850.00"), "is_active": True, "created_at": _SEED_TS},
            {"id": 3, "sku": "NX-SEC-300", "name": "Compliance Audit Pack", "category": "Security", "unit_price": Decimal("600.00"), "is_active": True, "created_at": _SEED_TS},
            {"id": 4, "sku": "NX-RAG-400", "name": "Document Intelligence Add-On", "category": "Analytics", "unit_price": Decimal("450.00"), "is_active": True, "created_at": _SEED_TS},
            {"id": 5, "sku": "NX-MCP-500", "name": "Enterprise MCP Connector", "category": "Automation", "unit_price": Decimal("500.00"), "is_active": True, "created_at": _SEED_TS},
            {"id": 6, "sku": "NX-GOV-600", "name": "HITL Governance Suite", "category": "Security", "unit_price": Decimal("750.00"), "is_active": True, "created_at": _SEED_TS},
        ],
    )

    op.bulk_insert(
        orders_table,
        [
            {"id": 1, "customer_id": 1, "order_number": "ORD-2026-001", "status": "completed", "order_date": date(2026, 1, 10), "total_amount": Decimal("4100.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 2, "customer_id": 2, "order_number": "ORD-2026-002", "status": "completed", "order_date": date(2026, 1, 18), "total_amount": Decimal("2400.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 3, "customer_id": 3, "order_number": "ORD-2026-003", "status": "completed", "order_date": date(2026, 2, 4), "total_amount": Decimal("4350.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 4, "customer_id": 4, "order_number": "ORD-2026-004", "status": "completed", "order_date": date(2026, 2, 19), "total_amount": Decimal("3900.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 5, "customer_id": 5, "order_number": "ORD-2026-005", "status": "completed", "order_date": date(2026, 3, 2), "total_amount": Decimal("1800.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 6, "customer_id": 6, "order_number": "ORD-2026-006", "status": "refunded", "order_date": date(2026, 3, 12), "total_amount": Decimal("900.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 7, "customer_id": 7, "order_number": "ORD-2026-007", "status": "completed", "order_date": date(2026, 3, 25), "total_amount": Decimal("1350.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 8, "customer_id": 1, "order_number": "ORD-2026-008", "status": "completed", "order_date": date(2026, 4, 5), "total_amount": Decimal("2900.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 9, "customer_id": 2, "order_number": "ORD-2026-009", "status": "pending", "order_date": date(2026, 4, 14), "total_amount": Decimal("1600.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 10, "customer_id": 3, "order_number": "ORD-2026-010", "status": "completed", "order_date": date(2026, 4, 22), "total_amount": Decimal("3150.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 11, "customer_id": 4, "order_number": "ORD-2026-011", "status": "completed", "order_date": date(2026, 5, 3), "total_amount": Decimal("3700.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 12, "customer_id": 5, "order_number": "ORD-2026-012", "status": "pending", "order_date": date(2026, 5, 11), "total_amount": Decimal("1950.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 13, "customer_id": 6, "order_number": "ORD-2026-013", "status": "completed", "order_date": date(2026, 5, 20), "total_amount": Decimal("1700.00"), "currency": "USD", "created_at": _SEED_TS},
            {"id": 14, "customer_id": 7, "order_number": "ORD-2026-014", "status": "completed", "order_date": date(2026, 6, 1), "total_amount": Decimal("2100.00"), "currency": "USD", "created_at": _SEED_TS},
        ],
    )

    op.bulk_insert(
        order_items_table,
        [
            {"id": 1, "order_id": 1, "product_id": 1, "quantity": 2, "unit_price": Decimal("1200.00"), "line_total": Decimal("2400.00"), "created_at": _SEED_TS},
            {"id": 2, "order_id": 1, "product_id": 2, "quantity": 2, "unit_price": Decimal("850.00"), "line_total": Decimal("1700.00"), "created_at": _SEED_TS},
            {"id": 3, "order_id": 2, "product_id": 2, "quantity": 1, "unit_price": Decimal("850.00"), "line_total": Decimal("850.00"), "created_at": _SEED_TS},
            {"id": 4, "order_id": 2, "product_id": 3, "quantity": 1, "unit_price": Decimal("600.00"), "line_total": Decimal("600.00"), "created_at": _SEED_TS},
            {"id": 5, "order_id": 2, "product_id": 4, "quantity": 1, "unit_price": Decimal("450.00"), "line_total": Decimal("450.00"), "created_at": _SEED_TS},
            {"id": 6, "order_id": 2, "product_id": 5, "quantity": 1, "unit_price": Decimal("500.00"), "line_total": Decimal("500.00"), "created_at": _SEED_TS},
            {"id": 7, "order_id": 3, "product_id": 1, "quantity": 3, "unit_price": Decimal("1200.00"), "line_total": Decimal("3600.00"), "created_at": _SEED_TS},
            {"id": 8, "order_id": 3, "product_id": 6, "quantity": 1, "unit_price": Decimal("750.00"), "line_total": Decimal("750.00"), "created_at": _SEED_TS},
            {"id": 9, "order_id": 4, "product_id": 1, "quantity": 2, "unit_price": Decimal("1200.00"), "line_total": Decimal("2400.00"), "created_at": _SEED_TS},
            {"id": 10, "order_id": 4, "product_id": 6, "quantity": 2, "unit_price": Decimal("750.00"), "line_total": Decimal("1500.00"), "created_at": _SEED_TS},
            {"id": 11, "order_id": 5, "product_id": 3, "quantity": 3, "unit_price": Decimal("600.00"), "line_total": Decimal("1800.00"), "created_at": _SEED_TS},
            {"id": 12, "order_id": 6, "product_id": 4, "quantity": 2, "unit_price": Decimal("450.00"), "line_total": Decimal("900.00"), "created_at": _SEED_TS},
            {"id": 13, "order_id": 7, "product_id": 2, "quantity": 1, "unit_price": Decimal("850.00"), "line_total": Decimal("850.00"), "created_at": _SEED_TS},
            {"id": 14, "order_id": 7, "product_id": 5, "quantity": 1, "unit_price": Decimal("500.00"), "line_total": Decimal("500.00"), "created_at": _SEED_TS},
            {"id": 15, "order_id": 8, "product_id": 1, "quantity": 1, "unit_price": Decimal("1200.00"), "line_total": Decimal("1200.00"), "created_at": _SEED_TS},
            {"id": 16, "order_id": 8, "product_id": 2, "quantity": 2, "unit_price": Decimal("850.00"), "line_total": Decimal("1700.00"), "created_at": _SEED_TS},
            {"id": 17, "order_id": 9, "product_id": 3, "quantity": 1, "unit_price": Decimal("600.00"), "line_total": Decimal("600.00"), "created_at": _SEED_TS},
            {"id": 18, "order_id": 9, "product_id": 5, "quantity": 2, "unit_price": Decimal("500.00"), "line_total": Decimal("1000.00"), "created_at": _SEED_TS},
            {"id": 19, "order_id": 10, "product_id": 1, "quantity": 2, "unit_price": Decimal("1200.00"), "line_total": Decimal("2400.00"), "created_at": _SEED_TS},
            {"id": 20, "order_id": 10, "product_id": 6, "quantity": 1, "unit_price": Decimal("750.00"), "line_total": Decimal("750.00"), "created_at": _SEED_TS},
            {"id": 21, "order_id": 11, "product_id": 1, "quantity": 2, "unit_price": Decimal("1200.00"), "line_total": Decimal("2400.00"), "created_at": _SEED_TS},
            {"id": 22, "order_id": 11, "product_id": 4, "quantity": 1, "unit_price": Decimal("450.00"), "line_total": Decimal("450.00"), "created_at": _SEED_TS},
            {"id": 23, "order_id": 11, "product_id": 2, "quantity": 1, "unit_price": Decimal("850.00"), "line_total": Decimal("850.00"), "created_at": _SEED_TS},
            {"id": 24, "order_id": 12, "product_id": 1, "quantity": 1, "unit_price": Decimal("1200.00"), "line_total": Decimal("1200.00"), "created_at": _SEED_TS},
            {"id": 25, "order_id": 12, "product_id": 6, "quantity": 1, "unit_price": Decimal("750.00"), "line_total": Decimal("750.00"), "created_at": _SEED_TS},
            {"id": 26, "order_id": 13, "product_id": 2, "quantity": 2, "unit_price": Decimal("850.00"), "line_total": Decimal("1700.00"), "created_at": _SEED_TS},
            {"id": 27, "order_id": 14, "product_id": 1, "quantity": 1, "unit_price": Decimal("1200.00"), "line_total": Decimal("1200.00"), "created_at": _SEED_TS},
            {"id": 28, "order_id": 14, "product_id": 4, "quantity": 2, "unit_price": Decimal("450.00"), "line_total": Decimal("900.00"), "created_at": _SEED_TS},
        ],
    )

    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        for tbl in ("customers", "products", "orders", "order_items"):
            op.execute(
                sa.text(
                    f"SELECT setval(pg_get_serial_sequence('{tbl}', 'id'), COALESCE((SELECT MAX(id) FROM {tbl}), 1), true)"
                )
            )


def downgrade() -> None:
    op.drop_index("ix_order_items_product_id", table_name="order_items")
    op.drop_index("ix_order_items_order_id", table_name="order_items")
    op.drop_table("order_items")
    op.drop_index("ix_orders_status_date", table_name="orders")
    op.drop_index("ix_orders_customer_id", table_name="orders")
    op.drop_table("orders")
    op.drop_index("ix_products_category", table_name="products")
    op.drop_table("products")
    op.drop_index("ix_customers_segment", table_name="customers")
    op.drop_index("ix_customers_region", table_name="customers")
    op.drop_table("customers")
