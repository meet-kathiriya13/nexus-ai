"""Authentication endpoints for user registration, login, and profile retrieval."""

from fastapi import APIRouter, Depends, Request, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_token_revocation_store, require_crud_rate_limit
from app.core.config import Settings, get_settings
from app.core.exceptions import UnauthorizedError
from app.core.logging import get_logger
from app.core.rate_limit import (
    RateLimiterBackend,
    build_login_account_rule,
    enforce_login_ip_rate_limit,
    enforce_register_rate_limit,
    get_rate_limiter,
    login_account_guard,
)
from app.core.token_revocation import TokenRevocationStore
from app.database.session import get_db
from app.models.user import User
from app.schemas.auth import (
    LogoutResponse,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from app.services.auth_service import authenticate_user, issue_user_token, register_user

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
    dependencies=[Depends(enforce_register_rate_limit)],
)
async def register(
    payload: UserRegisterRequest,
    db: Session = Depends(get_db),
) -> UserResponse:
    """Create a new active user account with an Argon2-hashed password."""
    user = await run_in_threadpool(register_user, db, payload)
    return UserResponse.model_validate(user)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate and issue JWT access token",
    dependencies=[Depends(enforce_login_ip_rate_limit)],
)
async def login(
    payload: UserLoginRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
) -> TokenResponse:
    """Authenticate user credentials and return a signed bearer access token."""
    account_rule = build_login_account_rule(payload.email, settings)
    account_err = "Too many failed login attempts. Please try again later."
    if settings.RATE_LIMIT_ENABLED:
        await limiter.check_many((account_rule,), error_message=account_err)

    async with login_account_guard(email=payload.email, limiter=limiter, settings=settings):
        if settings.RATE_LIMIT_ENABLED:
            # Re-check under the per-account guard so concurrent invalid credentials cannot race past 5/15m.
            await limiter.check_many((account_rule,), error_message=account_err)
        try:
            user = await run_in_threadpool(authenticate_user, db, payload)
        except UnauthorizedError:
            if settings.RATE_LIMIT_ENABLED:
                await limiter.record(account_rule)
            raise

    access_token, expires_in = issue_user_token(user, settings)
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=expires_in,
        user=UserResponse.model_validate(user),
    )


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get authenticated user profile",
)
def read_current_user(
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    """Return the profile of the currently authenticated user."""
    return UserResponse.model_validate(current_user)


@router.post(
    "/logout",
    response_model=LogoutResponse,
    status_code=status.HTTP_200_OK,
    summary="Logout and revoke current access token",
    dependencies=[Depends(require_crud_rate_limit)],
)
async def logout(
    request: Request,
    current_user: User = Depends(get_current_user),
    revocation_store: TokenRevocationStore = Depends(get_token_revocation_store),
) -> LogoutResponse:
    """Revoke the caller's current JWT access token until its natural expiration."""
    jti = getattr(request.state, "auth_jti", None)
    exp = getattr(request.state, "auth_exp", None)
    if not isinstance(jti, str) or exp is None:
        raise UnauthorizedError("Could not validate credentials.")

    await revocation_store.revoke(jti, exp)
    logger.info("Revoked user access token", extra={"user_id": str(current_user.id)})
    return LogoutResponse()

