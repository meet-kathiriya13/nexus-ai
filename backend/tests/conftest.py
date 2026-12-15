"""Shared pytest fixtures for NEXUS AI backend tests."""

from collections.abc import Iterator
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.main import create_app


@pytest.fixture()
def test_settings() -> Settings:
    """Return isolated Phase 2 test configuration without relying on local `.env` files."""
    return Settings(
        APP_NAME="NEXUS AI Test",
        APP_VERSION="0.1.0-test",
        APP_ENV="test",
        DEBUG=False,
        LOG_LEVEL="WARNING",
        API_V1_PREFIX="/api/v1",
        BACKEND_CORS_ORIGINS=["http://localhost:3000"],
        _env_file=None,
    )


@pytest.fixture()
def client(test_settings: Settings) -> Iterator[TestClient]:
    """Provide a FastAPI TestClient wired with isolated test settings."""
    app = create_app(settings_override=test_settings)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture()
def db_settings(tmp_path: Path) -> Settings:
    """Return isolated test settings backed by a temporary per-test database migrated via Alembic."""
    db_file = tmp_path / "nexus_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    return Settings(
        APP_NAME="NEXUS AI Test",
        APP_VERSION="0.1.0-test",
        APP_ENV="test",
        DEBUG=False,
        LOG_LEVEL="WARNING",
        API_V1_PREFIX="/api/v1",
        BACKEND_CORS_ORIGINS=["http://localhost:3000"],
        DATABASE_URL=db_url,
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        JWT_ALGORITHM="HS256",
        ACCESS_TOKEN_EXPIRE_MINUTES=30,
        _env_file=None,
    )


@pytest.fixture()
def auth_client(db_settings: Settings) -> Iterator[TestClient]:
    """Provide a FastAPI TestClient backed by an isolated migrated test database."""
    app = create_app(settings_override=db_settings)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
