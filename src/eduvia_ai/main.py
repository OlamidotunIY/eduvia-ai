from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from elasticsearch import AsyncElasticsearch
from fastapi import APIRouter, FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from eduvia_ai.api import (
    agent_router,
    health_router,
    knowledge_router,
    math_router,
    metrics_router,
    register_correlation_middleware,
    register_exception_handlers,
    voice_router,
)
from eduvia_ai.core import Settings, configure_logging, configure_otel, get_logger, get_settings
from eduvia_ai.core.runtime import AppRuntime

logger = get_logger("app")


def create_app(
    settings: Settings | None = None,
    *,
    runtime_override: AppRuntime | None = None,
    connect_elasticsearch: bool = True,
) -> FastAPI:
    """Create and configure the Eduvia AI FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, json_logs=cfg.log_json)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        runtime = runtime_override or await AppRuntime.build(cfg)
        application.state.runtime = runtime

        if connect_elasticsearch and runtime_override is None and cfg.app_env != "test":
            try:
                es_key = (
                    cfg.elasticsearch_api_key.get_secret_value()
                    if cfg.elasticsearch_api_key
                    else None
                )
                es_client = (
                    AsyncElasticsearch(hosts=[cfg.elasticsearch_url], api_key=es_key)
                    if es_key
                    else AsyncElasticsearch(hosts=[cfg.elasticsearch_url])
                )
                await runtime.attach_elasticsearch(es_client)
                await runtime.seed_baseline_knowledge()
            except Exception as exc:
                logger.warning("elasticsearch_startup_unavailable", error=str(exc))
                with suppress(Exception):
                    await runtime.seed_baseline_knowledge()

        try:
            yield
        finally:
            if runtime_override is None:
                await runtime.aclose()

    application = FastAPI(
        title="Eduvia AI Service",
        version="0.2.0",
        description="LangGraph & LangChain Teacher AI Assistant Orchestration Service for Eduvia",
        lifespan=lifespan,
    )

    register_correlation_middleware(application)
    register_exception_handlers(application)

    v1_router = APIRouter(prefix="/v1")
    v1_router.include_router(health_router)
    v1_router.include_router(metrics_router)
    v1_router.include_router(agent_router)
    v1_router.include_router(knowledge_router)
    v1_router.include_router(math_router)
    v1_router.include_router(voice_router)
    application.include_router(v1_router)

    @application.get("/metrics", include_in_schema=False)
    async def prometheus_metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    configure_otel(application, service_name=cfg.app_name)
    return application


app = create_app()
