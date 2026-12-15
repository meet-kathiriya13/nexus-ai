"""Argon2 password hashing and JWT access token security utilities."""

from datetime import datetime, timedelta, timezone
from typing import Any
import uuid

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
import jwt
from jwt import InvalidTokenError

from app.core.config import ALLOWED_JWT_ALGORITHMS, Settings, is_placeholder_secret
from app.core.exceptions import ConfigurationError, UnauthorizedError

_password_hasher = PasswordHasher()


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    try:
        return _password_hasher.verify(hashed_password, plain_password)
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        return False


def password_needs_rehash(hashed_password: str) -> bool:
    """Check whether a stored Argon2 hash should be upgraded to current parameters."""
    try:
        return _password_hasher.check_needs_rehash(hashed_password)
    except InvalidHashError:
        return False


def _get_jwt_secret(settings: Settings) -> str:
    """Resolve and validate the JWT signing secret from application settings."""
    if settings.JWT_ALGORITHM not in ALLOWED_JWT_ALGORITHMS:
        raise ConfigurationError("Unsupported JWT_ALGORITHM configuration.")
    if settings.JWT_SECRET_KEY is None:
        raise ConfigurationError("JWT_SECRET_KEY is not configured.")
    secret = settings.JWT_SECRET_KEY.get_secret_value().strip()
    if not secret:
        raise ConfigurationError("JWT_SECRET_KEY must not be empty.")
    if is_placeholder_secret(secret):
        raise ConfigurationError("JWT_SECRET_KEY must not use a placeholder value.")
    if settings.APP_ENV in {"production", "staging"} and len(secret) < 32:
        raise ConfigurationError("JWT_SECRET_KEY must be at least 32 characters.")
    return secret


def create_access_token(
    *,
    subject: str,
    settings: Settings,
    expires_delta: timedelta | None = None,
) -> tuple[str, int]:
    """Create a signed JWT access token and return `(token, expires_in_seconds)`."""
    secret = _get_jwt_secret(settings)
    lifetime = expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    expires_in = max(int(lifetime.total_seconds()), 1)

    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": subject,
        "type": "access",
        "jti": str(uuid.uuid4()),
        "iat": now,
        "exp": now + lifetime,
    }
    token = jwt.encode(payload, secret, algorithm=settings.JWT_ALGORITHM)
    return token, expires_in


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    """Validate and decode a JWT access token, raising UnauthorizedError on failure."""
    secret = _get_jwt_secret(settings)
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[settings.JWT_ALGORITHM],
            options={"require": ["sub", "exp", "iat", "type", "jti"]},
        )
    except InvalidTokenError as exc:
        raise UnauthorizedError("Could not validate credentials.") from exc

    if (
        payload.get("type") != "access"
        or not isinstance(payload.get("sub"), str)
        or not isinstance(payload.get("jti"), str)
        or not payload["jti"].strip()
    ):
        raise UnauthorizedError("Could not validate credentials.")

    return payload

