from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from fastapi import APIRouter, Request

from eduvia_ai.shared.presentation.http.schemas import DependencyHealth, HealthResponse

if TYPE_CHECKING:
    from eduvia_ai.container import AppContainer

router = APIRouter(tags=["health"])


@router.get("/health/live")
async def liveness_check() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    container: AppContainer = request.app.state.container
    settings = container.settings
    llm_router = container.llm_router
    nestjs_client = container.nestjs_client
    redis_client = container.redis_client
    es_client = container.elasticsearch_client

    configured_providers = llm_router.configured_provider_names()
    llm_ok = await llm_router.health_check()

    dependencies: dict[str, DependencyHealth] = {
        "llm": DependencyHealth(
            status="ok" if llm_ok else "unavailable",
            detail=",".join(configured_providers) if configured_providers else "no provider keys",
        ),
        "eduvia_backend": DependencyHealth(
            status="ok" if await nestjs_client.ping_health() else "degraded",
        ),
    }

    if redis_client is not None:
        try:
            await redis_client.ping()
            dependencies["redis"] = DependencyHealth(status="ok")
        except Exception as exc:
            dependencies["redis"] = DependencyHealth(status="degraded", detail=str(exc))
    else:
        dependencies["redis"] = DependencyHealth(status="not_configured")

    if es_client is not None:
        try:
            es_ok = await es_client.ping()
            dependencies["elasticsearch"] = DependencyHealth(
                status="ok" if es_ok else "degraded"
            )
        except Exception as exc:
            dependencies["elasticsearch"] = DependencyHealth(status="degraded", detail=str(exc))
    else:
        dependencies["elasticsearch"] = DependencyHealth(status="not_configured")

    overall_status: Literal["ok", "degraded"] = "ok" if llm_ok else "degraded"

    return HealthResponse(
        status=overall_status,
        service=settings.app_name,
        environment=settings.app_env,
        configured_llm_providers=configured_providers,
        dependencies=dependencies,
    )
