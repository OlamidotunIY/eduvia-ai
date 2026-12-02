import time
from collections.abc import Callable
from typing import Any

from eduvia_ai.agent.state import EduviaAgentState


def make_finalize_node() -> Callable[[EduviaAgentState], dict[str, Any]]:
    """Build the finalize node that records total latency and finalizes turn metadata."""

    def finalize_node(state: EduviaAgentState) -> dict[str, Any]:
        started_at = state.get("started_at")
        latency_ms = int((time.perf_counter() - started_at) * 1000) if started_at else 0
        finish_reason = state.get("finish_reason") or "stop"
        if finish_reason == "in_progress":
            finish_reason = "stop"
        return {
            "latency_ms": latency_ms,
            "finish_reason": finish_reason,
        }

    return finalize_node
