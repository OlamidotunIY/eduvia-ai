from typing import Any

from eduvia_ai.shared.domain.errors.base_error import EduviaAiError


class ProviderTimeoutError(EduviaAiError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="LLM_PROVIDER_TIMEOUT",
            status_code=504,
            details=details,
        )
