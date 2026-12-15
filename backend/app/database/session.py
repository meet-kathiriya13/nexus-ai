"""SQLAlchemy 2.x database engine, session factory, and lifecycle management."""

from collections.abc import Generator
from typing import Any

from urllib.parse import urlsplit

from fastapi import Request
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings, is_placeholder_secret
from app.core.exceptions import ConfigurationError
from app.core.logging import get_logger

logger = get_logger(__name__)


def create_db_engine(
    database_url: str,
    settings: Settings,
    *,
    pool_size: int | None = None,
    max_overflow: int | None = None,
) -> Engine:
    """Create a SQLAlchemy 2.x Engine configured for PostgreSQL (psycopg 3) or test SQLite."""
    engine_kwargs: dict[str, Any] = {
        "echo": settings.DB_ECHO,
        "pool_pre_ping": True,
    }

    if database_url.startswith("sqlite"):
        engine_kwargs["connect_args"] = {"check_same_thread": False}
        if database_url in {"sqlite://", "sqlite:///:memory:"}:
            engine_kwargs["poolclass"] = StaticPool
    else:
        engine_kwargs["pool_size"] = pool_size if pool_size is not None else settings.DB_POOL_SIZE
        engine_kwargs["max_overflow"] = (
            max_overflow if max_overflow is not None else settings.DB_MAX_OVERFLOW
        )
        engine_kwargs["pool_timeout"] = settings.DB_POOL_TIMEOUT_SECONDS
        engine_kwargs["pool_recycle"] = settings.DB_POOL_RECYCLE_SECONDS

    return create_engine(database_url, **engine_kwargs)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a configured SQLAlchemy sessionmaker bound to the provided engine."""
    return sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        class_=Session,
    )


def init_database(settings: Settings) -> tuple[Engine | None, sessionmaker[Session] | None]:
    """Initialize engine and session factory if DATABASE_URL is configured."""
    if settings.DATABASE_URL is None:
        logger.info("DATABASE_URL not configured; skipping database engine initialization")
        return None, None

    db_url = settings.DATABASE_URL.get_secret_value().strip()
    if not db_url:
        logger.info("DATABASE_URL is empty; skipping database engine initialization")
        return None, None

    engine = create_db_engine(db_url, settings)
    session_factory = create_session_factory(engine)
    if engine.dialect.name == "postgresql" and settings.estimated_max_pg_connections > 90:
        logger.warning(
            "Configured PostgreSQL connection pools may exceed PostgreSQL default max_connections=100",
            extra={
                "uvicorn_workers": settings.UVICORN_WORKERS,
                "max_connections_per_worker": settings.max_pg_connections_per_worker,
                "estimated_total_connections": settings.estimated_max_pg_connections,
            },
        )
    logger.info("SQLAlchemy database engine initialized", extra={"dialect": engine.dialect.name})
    return engine, session_factory


def init_bi_database(
    settings: Settings,
    *,
    primary_engine: Engine | None,
) -> tuple[Engine | None, bool]:
    """Return a dedicated BI read-only Engine; fail closed in prod/staging if missing or non-distinct."""
    is_prod_or_staging = settings.APP_ENV in {"production", "staging"}
    ro_url = (
        settings.BI_READONLY_DATABASE_URL.get_secret_value().strip()
        if settings.BI_READONLY_DATABASE_URL is not None
        else ""
    )
    parsed_ro = urlsplit(ro_url) if ro_url else None
    has_placeholder = bool(
        not ro_url
        or is_placeholder_secret(ro_url)
        or "CHANGE_ME" in ro_url
        or (parsed_ro is not None and parsed_ro.password is not None and is_placeholder_secret(parsed_ro.password))
    )

    if not has_placeholder:
        if is_prod_or_staging and settings.DATABASE_URL is not None:
            db_url = settings.DATABASE_URL.get_secret_value().strip()
            parsed_db = urlsplit(db_url)
            if ro_url == db_url or (
                parsed_ro is not None
                and parsed_ro.scheme.lower().startswith("postgresql")
                and parsed_db.scheme.lower().startswith("postgresql")
                and (parsed_ro.username or "") == (parsed_db.username or "")
            ):
                raise ConfigurationError(
                    "BI_READONLY_DATABASE_URL must use dedicated read-only credentials distinct from DATABASE_URL."
                )

        bi_engine = create_db_engine(
            ro_url,
            settings,
            pool_size=settings.BI_DB_POOL_SIZE,
            max_overflow=settings.BI_DB_MAX_OVERFLOW,
        )
        logger.info(
            "Dedicated BI read-only database engine initialized",
            extra={"dialect": bi_engine.dialect.name},
        )
        return bi_engine, True

    if is_prod_or_staging:
        raise ConfigurationError(
            "BI_READONLY_DATABASE_URL is required in production and staging and cannot fall back to DATABASE_URL."
        )

    if primary_engine is not None:
        logger.warning(
            "BI_READONLY_DATABASE_URL is not configured; using primary database engine with session-level READ ONLY enforcement (development/test only)"
        )
    return primary_engine, False


def dispose_database(engine: Engine | None) -> None:
    """Dispose SQLAlchemy connection pool cleanly on application shutdown."""
    if engine is not None:
        engine.dispose()
        logger.info("SQLAlchemy database engine disposed")


def get_db(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session per request."""
    session_factory: sessionmaker[Session] | None = getattr(
        request.app.state, "session_factory", None
    )
    if session_factory is None:
        raise ConfigurationError("Database is not configured. Set DATABASE_URL in environment.")

    db = session_factory()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_database_connectivity(db: Session) -> bool:
    """Execute a lightweight query to verify active database connectivity."""
    db.execute(text("SELECT 1"))
    return True


def check_session_factory_connectivity(
    session_factory: sessionmaker[Session],
    *,
    timeout_seconds: float = 2.0,
) -> bool:
    """Check database readiness using an isolated short-lived Session and bounded timeout."""
    timeout_ms = max(500, int(timeout_seconds * 1000))
    with session_factory() as db:
        if db.bind is not None and db.bind.dialect.name == "postgresql":
            db.execute(text("SELECT set_config('statement_timeout', :ms, true)"), {"ms": str(timeout_ms)})
        return check_database_connectivity(db)

