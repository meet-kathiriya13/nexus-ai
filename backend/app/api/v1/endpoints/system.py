"""System, liveness, and dependency-verified readiness endpoints for API v1."""

import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.database.session import check_session_factory_connectivity
from app.schemas.common import (
    ApiV1IndexResponse,
    HealthResponse,
    ReadinessDependencyStatus,
    ReadinessResponse,
)

logger = get_logger(__name__)

router = APIRouter(tags=["System"])


@router.get("/", response_model=ApiV1IndexResponse, summary="API v1 status")
async def api_v1_index(settings: Settings = Depends(get_settings)) -> ApiV1IndexResponse:
    """Return metadata and status for the v1 API surface."""
    return ApiV1IndexResponse(
        service=settings.APP_NAME,
        health_endpoint=f"{settings.API_V1_PREFIX}/health",
    )


@router.get("/health", response_model=HealthResponse, summary="API v1 health check")
async def api_v1_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Lightweight liveness check under the versioned API prefix."""
    return HealthResponse(
        status="healthy",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.APP_ENV,
        timestamp=datetime.now(timezone.utc),
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="API v1 readiness check",
    responses={
        200: {"description": "All required dependencies (DB and Redis if configured) are ready."},
        503: {"description": "One or more critical dependencies are unavailable."},
    },
)
async def api_v1_ready(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ReadinessResponse | JSONResponse:
    """Verify PostgreSQL connectivity and Redis availability (when enabled) with bounded timeouts."""
    timeout = settings.READINESS_CHECK_TIMEOUT_SECONDS
    checks: dict[str, ReadinessDependencyStatus] = {}
    all_ready = True

    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        checks["database"] = ReadinessDependencyStatus(status="unavailable")
        all_ready = False
    else:
        try:
            db_ok = await asyncio.wait_for(
                asyncio.to_thread(
                    check_session_factory_connectivity,
                    session_factory,
                    timeout_seconds=timeout,
                ),
                timeout=timeout,
            )
            checks["database"] = ReadinessDependencyStatus(
                status="ready" if db_ok else "unavailable"
            )
            if not db_ok:
                all_ready = False
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Database readiness check failed",
                extra={"error_type": type(exc).__name__},
            )
            checks["database"] = ReadinessDependencyStatus(status="unavailable")
            all_ready = False

    if settings.RATE_LIMIT_BACKEND == "redis":
        rate_limiter = getattr(request.app.state, "rate_limiter", None)
        ping_fn = getattr(rate_limiter, "ping", None)
        if not callable(ping_fn):
            checks["redis"] = ReadinessDependencyStatus(status="unavailable")
            all_ready = False
        else:
            try:
                redis_ok = bool(await asyncio.wait_for(ping_fn(), timeout=timeout))
                checks["redis"] = ReadinessDependencyStatus(
                    status="ready" if redis_ok else "unavailable"
                )
                if not redis_ok:
                    all_ready = False
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Redis readiness check failed",
                    extra={"error_type": type(exc).__name__},
                )
                checks["redis"] = ReadinessDependencyStatus(status="unavailable")
                all_ready = False
    else:
        checks["redis"] = ReadinessDependencyStatus(status="skipped")

    payload = ReadinessResponse(
        status="ready" if all_ready else "not_ready",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.APP_ENV,
        timestamp=datetime.now(timezone.utc),
        checks=checks,
    )
    if not all_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=jsonable_encoder(payload),
        )
    return payload


