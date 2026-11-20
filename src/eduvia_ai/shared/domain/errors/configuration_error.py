from typing import Any

from eduvia_ai.shared.domain.errors.base_error import EduviaAiError


class ConfigurationError(EduviaAiError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="CONFIGURATION_ERROR",
            status_code=500,
            details=details,
        )
