from typing import Any

from eduvia_ai.shared.domain.errors.base_error import EduviaAiError


class ProviderUnavailableError(EduviaAiError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="LLM_PROVIDER_UNAVAILABLE",
            status_code=503,
            details=details,
        )
