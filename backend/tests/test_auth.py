"""Tests for Phase 3 PostgreSQL/SQLAlchemy database models, Alembic, and JWT/Argon2 auth."""

from datetime import timedelta
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core.config import Settings
from app.core.security import create_access_token
from app.models.user import User

_REGISTER_URL = "/api/v1/auth/register"
_LOGIN_URL = "/api/v1/auth/login"
_ME_URL = "/api/v1/auth/me"


def _valid_user_payload(
    email: str = "Alice.Admin@Example.com",
    full_name: str = "Alice Admin",
    password: str = "StrongPass123",
) -> dict[str, str]:
    return {
        "email": email,
        "full_name": full_name,
        "password": password,
    }


def test_register_success_uses_argon2_and_hides_password_hash(
    auth_client: TestClient,
) -> None:
    """POST /api/v1/auth/register should create user, normalize email, hash with Argon2, and omit hash."""
    response = auth_client.post(_REGISTER_URL, json=_valid_user_payload())
    assert response.status_code == 201
    body = response.json()

    assert uuid.UUID(body["id"])
    assert body["email"] == "alice.admin@example.com"
    assert body["full_name"] == "Alice Admin"
    assert body["is_active"] is True
    assert "hashed_password" not in body
    assert "password" not in body
    assert "created_at" in body
    assert "updated_at" in body

    session_factory = auth_client.app.state.session_factory  # type: ignore[attr-defined]
    with session_factory() as session:
        user = session.scalar(select(User).where(User.email == "alice.admin@example.com"))
        assert user is not None
        assert user.hashed_password.startswith("$argon2")
        assert user.hashed_password != "StrongPass123"


def test_register_duplicate_email_returns_conflict(auth_client: TestClient) -> None:
    """Duplicate email registration (case-insensitive) must return 409 Conflict."""
    first = auth_client.post(_REGISTER_URL, json=_valid_user_payload())
    assert first.status_code == 201

    duplicate = auth_client.post(
        _REGISTER_URL,
        json=_valid_user_payload(email="alice.admin@example.com", full_name="Other Name"),
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "conflict"


def test_register_rejects_weak_password(auth_client: TestClient) -> None:
    """Weak passwords must be rejected with 422 validation error."""
    weak_payload = _valid_user_payload(password="weakpass")
    response = auth_client.post(_REGISTER_URL, json=weak_payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_login_success_and_me_profile_retrieval(auth_client: TestClient) -> None:
    """Registered user can log in for a JWT and access protected /api/v1/auth/me."""
    reg = auth_client.post(_REGISTER_URL, json=_valid_user_payload())
    assert reg.status_code == 201

    login_resp = auth_client.post(
        _LOGIN_URL,
        json={"email": "ALICE.ADMIN@example.com", "password": "StrongPass123"},
    )
    assert login_resp.status_code == 200
    token_body = login_resp.json()
    assert token_body["token_type"] == "bearer"
    assert token_body["expires_in"] == 1800
    assert token_body["access_token"]
    assert "hashed_password" not in token_body["user"]

    me_resp = auth_client.get(
        _ME_URL,
        headers={"Authorization": f"Bearer {token_body['access_token']}"},
    )
    assert me_resp.status_code == 200
    me_body = me_resp.json()
    assert me_body["id"] == reg.json()["id"]
    assert me_body["email"] == "alice.admin@example.com"
    assert me_body["full_name"] == "Alice Admin"
    assert "hashed_password" not in me_body


def test_login_wrong_password_and_unknown_email_return_generic_error(
    auth_client: TestClient,
) -> None:
    """Wrong password and unknown email must return the exact same generic 401 message."""
    reg = auth_client.post(_REGISTER_URL, json=_valid_user_payload())
    assert reg.status_code == 201

    wrong_pw = auth_client.post(
        _LOGIN_URL,
        json={"email": "alice.admin@example.com", "password": "WrongPassword99"},
    )
    unknown_email = auth_client.post(
        _LOGIN_URL,
        json={"email": "nobody@example.com", "password": "StrongPass123"},
    )

    assert wrong_pw.status_code == 401
    assert unknown_email.status_code == 401
    assert wrong_pw.json()["error"]["message"] == unknown_email.json()["error"]["message"]
    assert wrong_pw.json()["error"]["message"] == "Invalid email or password."


def test_protected_endpoint_rejects_missing_invalid_and_expired_jwt(
    auth_client: TestClient,
    db_settings: Settings,
) -> None:
    """GET /api/v1/auth/me must reject missing, malformed, tampered, and expired JWTs."""
    reg = auth_client.post(_REGISTER_URL, json=_valid_user_payload())
    assert reg.status_code == 201
    user_id = reg.json()["id"]

    # Missing Authorization header
    missing = auth_client.get(_ME_URL)
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "Bearer"

    # Malformed token
    invalid = auth_client.get(_ME_URL, headers={"Authorization": "Bearer not.a.valid.jwt"})
    assert invalid.status_code == 401

    # Expired token
    expired_token, _ = create_access_token(
        subject=user_id,
        settings=db_settings,
        expires_delta=timedelta(seconds=-10),
    )
    expired = auth_client.get(_ME_URL, headers={"Authorization": f"Bearer {expired_token}"})
    assert expired.status_code == 401

    # Token for non-existent user UUID
    ghost_token, _ = create_access_token(
        subject=str(uuid.uuid4()),
        settings=db_settings,
    )
    ghost = auth_client.get(_ME_URL, headers={"Authorization": f"Bearer {ghost_token}"})
    assert ghost.status_code == 401


def test_inactive_user_cannot_login_or_use_existing_token(
    auth_client: TestClient,
    db_settings: Settings,
) -> None:
    """Deactivated users must be denied both login and protected endpoints."""
    reg = auth_client.post(_REGISTER_URL, json=_valid_user_payload())
    assert reg.status_code == 201
    user_id = uuid.UUID(reg.json()["id"])

    token, _ = create_access_token(subject=str(user_id), settings=db_settings)

    session_factory = auth_client.app.state.session_factory  # type: ignore[attr-defined]
    with session_factory() as session:
        user = session.scalar(select(User).where(User.id == user_id))
        assert user is not None
        user.is_active = False
        session.commit()

    login_resp = auth_client.post(
        _LOGIN_URL,
        json={"email": "alice.admin@example.com", "password": "StrongPass123"},
    )
    assert login_resp.status_code == 401
    assert login_resp.json()["error"]["message"] == "Invalid email or password."

    me_resp = auth_client.get(_ME_URL, headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 401


def test_openapi_documents_auth_endpoints_and_bearer_security(
    auth_client: TestClient,
) -> None:
    """OpenAPI schema should expose auth endpoints and HTTPBearer security scheme."""
    resp = auth_client.get("/openapi.json")
    assert resp.status_code == 200
    spec = resp.json()

    assert "/api/v1/auth/register" in spec["paths"]
    assert "/api/v1/auth/login" in spec["paths"]
    assert "/api/v1/auth/me" in spec["paths"]
    security_schemes = spec.get("components", {}).get("securitySchemes", {})
    assert "HTTPBearer" in security_schemes

