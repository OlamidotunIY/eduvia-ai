from eduvia_ai.shared.domain.errors.authentication_error import AuthenticationError
from eduvia_ai.shared.domain.errors.authorization_error import AuthorizationError
from eduvia_ai.shared.domain.errors.base_error import EduviaAiError
from eduvia_ai.shared.domain.errors.configuration_error import ConfigurationError
from eduvia_ai.shared.domain.errors.external_service_error import ExternalServiceError
from eduvia_ai.shared.domain.errors.out_of_scope_error import OutOfScopeError
from eduvia_ai.shared.domain.errors.provider_timeout_error import ProviderTimeoutError
from eduvia_ai.shared.domain.errors.provider_unavailable_error import ProviderUnavailableError
from eduvia_ai.shared.domain.errors.replay_detected_error import ReplayDetectedError

__all__ = [
    "AuthenticationError",
    "AuthorizationError",
    "ConfigurationError",
    "EduviaAiError",
    "ExternalServiceError",
    "OutOfScopeError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "ReplayDetectedError",
]
