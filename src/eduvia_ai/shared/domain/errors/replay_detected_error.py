from eduvia_ai.shared.domain.errors.authentication_error import AuthenticationError


class ReplayDetectedError(AuthenticationError):
    def __init__(self, message: str = "Replayed service request detected") -> None:
        super().__init__(message, code="REPLAY_DETECTED")
