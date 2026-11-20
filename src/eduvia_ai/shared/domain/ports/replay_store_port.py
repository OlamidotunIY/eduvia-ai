from typing import Protocol


class ReplayStore(Protocol):
    """Single-use JTI replay protection port."""

    async def mark_used_if_fresh(self, jti: str, ttl_seconds: int) -> bool:
        """Return True if jti is fresh and recorded; False if already seen."""
        ...
