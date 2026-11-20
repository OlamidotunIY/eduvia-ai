import time
from dataclasses import dataclass


@dataclass
class CircuitBreakerState:
    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    consecutive_failures: int = 0
    open_until_monotonic: float = 0.0

    def is_open(self) -> bool:
        return time.monotonic() < self.open_until_monotonic

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.open_until_monotonic = 0.0

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.open_until_monotonic = time.monotonic() + self.cooldown_seconds
