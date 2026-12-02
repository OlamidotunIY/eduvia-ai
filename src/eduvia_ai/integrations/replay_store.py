from typing import Any, Protocol


class ReplayStoreProtocol(Protocol):
    async def mark_used_if_fresh(self, jti: str, ttl_seconds: int) -> bool: ...


class RedisReplayStore:
    """Redis-backed atomic single-use JTI replay store using SET NX EX."""

    def __init__(self, redis_client: Any, key_prefix: str = "eduvia:ai:jti:") -> None:
        self._redis = redis_client
        self._prefix = key_prefix

    async def mark_used_if_fresh(self, jti: str, ttl_seconds: int) -> bool:
        key = f"{self._prefix}{jti}"
        was_set = await self._redis.set(key, "1", ex=ttl_seconds, nx=True)
        return bool(was_set)
