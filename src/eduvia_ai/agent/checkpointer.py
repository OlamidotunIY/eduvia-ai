from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from eduvia_ai.core.config import Settings
from eduvia_ai.core.logging import get_logger

logger = get_logger("agent.checkpointer")


async def create_redis_checkpointer(settings: Settings) -> AsyncRedisSaver:
    """Create and initialize the required Redis-backed LangGraph checkpointer."""
    saver = AsyncRedisSaver(
        redis_url=settings.redis_url,
        ttl={
            "default_ttl": settings.redis_checkpoint_ttl_minutes,
            "refresh_on_read": True,
        },
        checkpoint_prefix="eduvia:ai:checkpoint",
        checkpoint_write_prefix="eduvia:ai:checkpoint_write",
    )
    await saver.asetup()
    logger.info(
        "redis_checkpointer_ready",
        ttl_minutes=settings.redis_checkpoint_ttl_minutes,
    )
    return saver
