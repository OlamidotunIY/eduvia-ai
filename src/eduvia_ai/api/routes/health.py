from typing import Any

from fastapi import APIRouter, Depends, Request

from eduvia_ai.api.deps import verify_service_auth
from eduvia_ai.api.schemas.health import DependencyHealth, HealthResponse
from eduvia_ai.core.runtime import AppRuntime

health_router = APIRouter(tags=["health"])
metrics_router = APIRouter(
    tags=["observability"],
    dependencies=[Depends(verify_service_auth)],
)


@health_router.get("/health", response_model=HealthResponse)
async def get_health(request: Request) -> HealthResponse:
    runtime: AppRuntime = request.app.state.runtime
    dependencies: dict[str, DependencyHealth] = {}

    if runtime.redis_client is not None:
        try:
            await runtime.redis_client.ping()
            dependencies["redis"] = DependencyHealth(status="ok")
        except Exception as exc:
            dependencies["redis"] = DependencyHealth(status="unavailable", detail=str(exc))
    else:
        dependencies["redis"] = DependencyHealth(status="unavailable", detail="Not connected")

    providers = sorted(runtime.model_factory.configured_providers())
    dependencies["llm"] = (
        DependencyHealth(status="ok", detail=f"providers={','.join(providers)}")
        if providers
        else DependencyHealth(status="degraded", detail="no API keys configured")
    )

    if runtime.elasticsearch_client is not None:
        try:
            ok = await runtime.elasticsearch_client.ping()
            dependencies["elasticsearch"] = DependencyHealth(status="ok" if ok else "unavailable")
        except Exception as exc:
            dependencies["elasticsearch"] = DependencyHealth(status="unavailable", detail=str(exc))
    else:
        dependencies["elasticsearch"] = DependencyHealth(status="degraded", detail="Not connected")

    overall_ok = dependencies["redis"].status == "ok"
    return HealthResponse(
        status="ok" if overall_ok else "degraded",
        service=runtime.settings.app_name,
        env=runtime.settings.app_env,
        dependencies=dependencies,
    )


@metrics_router.get("/metrics")
async def get_metrics(request: Request) -> dict[str, Any]:
    runtime: AppRuntime = request.app.state.runtime
    return runtime.metrics.snapshot()
