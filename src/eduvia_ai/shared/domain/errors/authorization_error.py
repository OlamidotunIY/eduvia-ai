from eduvia_ai.shared.domain.errors.base_error import EduviaAiError


class AuthorizationError(EduviaAiError):
    def __init__(self, message: str = "Forbidden", code: str = "FORBIDDEN") -> None:
        super().__init__(message, code=code, status_code=403)
