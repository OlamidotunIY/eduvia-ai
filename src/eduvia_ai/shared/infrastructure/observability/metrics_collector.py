from math import ceil
from threading import Lock
from typing import Any

from prometheus_client import Counter, Histogram

from eduvia_ai.shared.infrastructure.logging import get_logger

logger = get_logger("observability.metrics")

_AI_TURNS_TOTAL = Counter(
    "eduvia_ai_turns_total",
    "Total Eduvia AI turns processed",
    ["out_of_scope"],
)
_AI_TOKENS_TOTAL = Counter(
    "eduvia_ai_tokens_total",
    "Total LLM tokens consumed by Eduvia AI",
)
_AI_TURN_LATENCY_SECONDS = Histogram(
    "eduvia_ai_turn_latency_seconds",
    "Eduvia AI turn latency in seconds",
)


class MetricsCollector:
    """In-memory structured telemetry & budget-threshold alarm collector."""

    def __init__(
        self,
        *,
        latency_warn_ms: float = 5000.0,
        cost_warn_usd: float = 0.05,
        token_warn_threshold: int = 8000,
    ) -> None:
        self._lock = Lock()
        self._latency_warn_ms = latency_warn_ms
        self._cost_warn_usd = cost_warn_usd
        self._token_warn_threshold = token_warn_threshold
        self._total_turns = 0
        self._out_of_scope_turns = 0
        self._error_turns = 0
        self._total_tokens = 0
        self._total_cost_usd = 0.0
        self._budget_warnings_emitted = 0
        self._latencies_ms: list[float] = []

    def record_turn(
        self,
        *,
        latency_ms: float,
        total_tokens: int,
        estimated_cost_usd: float,
        out_of_scope: bool,
        org_id: str,
        correlation_id: str | None = None,
    ) -> None:
        with self._lock:
            self._total_turns += 1
            if out_of_scope:
                self._out_of_scope_turns += 1
            _AI_TURNS_TOTAL.labels(out_of_scope=str(out_of_scope).lower()).inc()
            safe_tokens = max(0, total_tokens)
            self._total_tokens += safe_tokens
            _AI_TOKENS_TOTAL.inc(safe_tokens)
            _AI_TURN_LATENCY_SECONDS.observe(max(0.0, latency_ms) / 1000.0)
            self._total_cost_usd += max(0.0, estimated_cost_usd)
            self._latencies_ms.append(max(0.0, latency_ms))
            if len(self._latencies_ms) > 1000:
                self._latencies_ms = self._latencies_ms[-1000:]

            if (
                latency_ms >= self._latency_warn_ms
                or estimated_cost_usd >= self._cost_warn_usd
                or total_tokens >= self._token_warn_threshold
            ):
                self._budget_warnings_emitted += 1
                logger.warning(
                    "ai_turn_budget_threshold_exceeded",
                    org_id=org_id,
                    correlation_id=correlation_id,
                    latency_ms=round(latency_ms, 2),
                    total_tokens=total_tokens,
                    estimated_cost_usd=round(estimated_cost_usd, 6),
                )

    def record_error(self) -> None:
        with self._lock:
            self._error_turns += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            sorted_lat = sorted(self._latencies_ms)
            p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
            p95_idx = (
                min(len(sorted_lat) - 1, ceil(len(sorted_lat) * 0.95) - 1)
                if sorted_lat
                else 0
            )
            p95 = sorted_lat[p95_idx] if sorted_lat else 0.0
            return {
                "total_turns": self._total_turns,
                "out_of_scope_turns": self._out_of_scope_turns,
                "error_turns": self._error_turns,
                "total_tokens": self._total_tokens,
                "total_estimated_cost_usd": round(self._total_cost_usd, 6),
                "budget_warnings_emitted": self._budget_warnings_emitted,
                "p50_latency_ms": round(p50, 2),
                "p95_latency_ms": round(p95, 2),
            }
