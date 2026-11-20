from typing import Any

from eduvia_ai.shared.domain.errors.base_error import EduviaAiError


class ExternalServiceError(EduviaAiError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "BACKEND_GATEWAY_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)
