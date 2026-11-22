from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from elasticsearch import AsyncElasticsearch
from fastapi import APIRouter, FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis

from eduvia_ai.container import AppContainer
from eduvia_ai.modules.agent.presentation import agent_router
from eduvia_ai.modules.knowledge.presentation import knowledge_router
from eduvia_ai.modules.mathematics.presentation import math_router
from eduvia_ai.modules.voice.presentation import voice_router
from eduvia_ai.shared.infrastructure.config import Settings, get_settings
from eduvia_ai.shared.infrastructure.logging import configure_logging, get_logger
from eduvia_ai.shared.infrastructure.observability.otel_setup import configure_otel
from eduvia_ai.shared.infrastructure.security import RedisReplayStore
from eduvia_ai.shared.presentation.http import (
    health_router,
    metrics_router,
    register_correlation_middleware,
    register_exception_handlers,
)

logger = get_logger("app")


def create_app(settings: Settings | None = None, *, connect_infra: bool = True) -> FastAPI:
    """Create and configure the Eduvia AI FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, json_logs=cfg.log_json)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        container = AppContainer.build(cfg)
        application.state.container = container

        if connect_infra and cfg.app_env != "test":
            try:
                redis_client: Redis = Redis.from_url(cfg.redis_url, decode_responses=True)
                await redis_client.ping()
                container.redis_client = redis_client
                container.service_auth.set_replay_store(RedisReplayStore(redis_client))
            except Exception as exc:
                logger.warning("redis_startup_unavailable", error=str(exc))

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
                await container.attach_elasticsearch(es_client)
                await container.seed_baseline_knowledge()
            except Exception as exc:
                logger.warning("elasticsearch_startup_unavailable", error=str(exc))
                with suppress(Exception):
                    await container.seed_baseline_knowledge()

        try:
            yield
        finally:
            await container.nestjs_client.aclose()
            if container.redis_client is not None:
                await container.redis_client.aclose()
            if container.elasticsearch_client is not None:
                await container.elasticsearch_client.close()

    application = FastAPI(
        title="Eduvia AI Service",
        version="0.1.0",
        description="Teacher AI Assistant Orchestration Service for Eduvia",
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
