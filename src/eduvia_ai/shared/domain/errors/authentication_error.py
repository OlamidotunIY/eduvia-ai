from eduvia_ai.shared.domain.errors.base_error import EduviaAiError


class AuthenticationError(EduviaAiError):
    def __init__(
        self,
        message: str = "Authentication failed",
        code: str = "UNAUTHORIZED",
    ) -> None:
        super().__init__(message, code=code, status_code=401)
