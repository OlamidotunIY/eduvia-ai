from typing import Any


class EduviaAiError(Exception):
    """Base application exception carrying an HTTP status code and machine-readable code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "EDUVIA_AI_ERROR",
        status_code: int = 500,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class AuthenticationError(EduviaAiError):
    def __init__(self, message: str = "Authentication failed.") -> None:
        super().__init__(message, code="AUTHENTICATION_FAILED", status_code=401)


class AuthorizationError(EduviaAiError):
    def __init__(self, message: str = "Forbidden.") -> None:
        super().__init__(message, code="AUTHORIZATION_FAILED", status_code=403)


class ReplayDetectedError(EduviaAiError):
    def __init__(self, message: str = "Replay detected for service request.") -> None:
        super().__init__(message, code="REPLAY_DETECTED", status_code=401)


class ConfigurationError(EduviaAiError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="CONFIGURATION_ERROR", status_code=500)


class OutOfScopeError(EduviaAiError):
    def __init__(self, message: str = "Request is outside Eduvia AI scope.") -> None:
        super().__init__(message, code="OUT_OF_SCOPE", status_code=400)


class ProviderTimeoutError(EduviaAiError):
    def __init__(self, message: str = "LLM provider timed out.") -> None:
        super().__init__(message, code="PROVIDER_TIMEOUT", status_code=504)


class ProviderUnavailableError(EduviaAiError):
    def __init__(self, message: str = "No LLM provider is available.") -> None:
        super().__init__(message, code="PROVIDER_UNAVAILABLE", status_code=503)


class ExternalServiceError(EduviaAiError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "EXTERNAL_SERVICE_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)
