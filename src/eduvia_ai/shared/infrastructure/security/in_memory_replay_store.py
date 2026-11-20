import time


class InMemoryReplayStore:
    """Single-process TTL replay store (unit tests / local dev)."""

    def __init__(self) -> None:
        self._seen: dict[str, float] = {}

    async def mark_used_if_fresh(self, jti: str, ttl_seconds: int) -> bool:
        now = time.monotonic()
        expired = [k for k, exp in self._seen.items() if exp <= now]
        for k in expired:
            del self._seen[k]

        if jti in self._seen:
            return False
        self._seen[jti] = now + ttl_seconds
        return True
