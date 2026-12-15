"""Alembic migration environment configured from NEXUS AI Settings."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.core.config import get_settings
from app.database.base import Base
import app.models  # noqa: F401 - ensures all ORM models register with Base.metadata

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_database_url() -> str:
    """Resolve database URL from Alembic config override or application environment."""
    configured_url = config.get_main_option("sqlalchemy.url")
    if configured_url:
        return configured_url

    settings = get_settings()
    if settings.DATABASE_URL is None or not settings.DATABASE_URL.get_secret_value().strip():
        raise RuntimeError(
            "DATABASE_URL is not set. Configure backend/.env or environment variables before running Alembic."
        )
    return settings.DATABASE_URL.get_secret_value().strip()


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (SQL script generation)."""
    url = config.get_main_option("sqlalchemy.url")
    if not url:
        settings = get_settings()
        if settings.DATABASE_URL is not None and settings.DATABASE_URL.get_secret_value().strip():
            url = settings.DATABASE_URL.get_secret_value().strip()
        else:
            url = "postgresql+psycopg://localhost:5432/nexus_ai"

    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode using an active database connection."""
    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = _get_database_url()

    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

