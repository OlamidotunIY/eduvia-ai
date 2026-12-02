import pytest
import pytest_asyncio
from redis.asyncio import Redis

from eduvia_ai.agent.checkpointer import create_redis_checkpointer
from eduvia_ai.core.config import Settings
from eduvia_ai.integrations.replay_store import RedisReplayStore
from eduvia_ai.integrations.service_auth import ServiceAuthManager
from eduvia_ai.integrations.teacher_context import TeacherContextVerifier


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        redis_url="redis://localhost:6379/0",
        gemini_api_key="test-gemini-key",
        groq_api_key="test-groq-key",
        openai_api_key="test-openai-key",
        allow_paid_models=True,
    )


@pytest_asyncio.fixture
async def redis_client(test_settings: Settings) -> Redis:
    client: Redis = Redis.from_url(test_settings.redis_url, decode_responses=True)
    await client.ping()
    try:
        yield client
    finally:
        await client.aclose()


@pytest_asyncio.fixture
async def redis_checkpointer(test_settings: Settings):
    saver = await create_redis_checkpointer(test_settings)
    try:
        yield saver
    finally:
        await saver.__aexit__(None, None, None)


@pytest.fixture
def service_auth(test_settings: Settings, redis_client: Redis) -> ServiceAuthManager:
    return ServiceAuthManager(test_settings, replay_store=RedisReplayStore(redis_client))


@pytest.fixture
def teacher_verifier(test_settings: Settings) -> TeacherContextVerifier:
    return TeacherContextVerifier(test_settings)
