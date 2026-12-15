"""Authentication and user account business logic."""

import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ConflictError, UnauthorizedError
from app.core.logging import get_logger
from app.core.security import (
    create_access_token,
    hash_password,
    password_needs_rehash,
    verify_password,
)
from app.models.user import User
from app.schemas.auth import UserLoginRequest, UserRegisterRequest

logger = get_logger(__name__)

# Pre-computed dummy Argon2 hash used to keep timing consistent when an email does not exist.
_DUMMY_ARGON2_HASH = hash_password("NexusAI-Timing-Dummy-Password-1!")


def get_user_by_email(db: Session, email: str) -> User | None:
    """Fetch a user record by normalized lowercase email."""
    normalized = email.strip().lower()
    return db.scalar(select(User).where(User.email == normalized))


def get_user_by_id(db: Session, user_id: uuid.UUID) -> User | None:
    """Fetch a user record by primary key UUID."""
    return db.scalar(select(User).where(User.id == user_id))


def register_user(db: Session, payload: UserRegisterRequest) -> User:
    """Register a new user after validating uniqueness and hashing the password."""
    existing = get_user_by_email(db, payload.email)
    if existing is not None:
        raise ConflictError("An account with this email already exists.")

    user = User(
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        is_active=True,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("An account with this email already exists.") from exc

    db.refresh(user)
    logger.info("Registered new user", extra={"user_id": str(user.id)})
    return user


def authenticate_user(db: Session, payload: UserLoginRequest) -> User:
    """Validate credentials and return the active User or raise a generic UnauthorizedError."""
    user = get_user_by_email(db, payload.email)
    if user is None:
        verify_password(payload.password, _DUMMY_ARGON2_HASH)
        raise UnauthorizedError("Invalid email or password.")

    if not verify_password(payload.password, user.hashed_password):
        raise UnauthorizedError("Invalid email or password.")

    if not user.is_active:
        raise UnauthorizedError("Invalid email or password.")

    if password_needs_rehash(user.hashed_password):
        user.hashed_password = hash_password(payload.password)
        db.commit()
        db.refresh(user)

    return user


def issue_user_token(user: User, settings: Settings) -> tuple[str, int]:
    """Generate a JWT access token for an authenticated user."""
    return create_access_token(subject=str(user.id), settings=settings)

