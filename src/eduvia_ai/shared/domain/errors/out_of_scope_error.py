from eduvia_ai.shared.domain.errors.base_error import EduviaAiError


class OutOfScopeError(EduviaAiError):
    def __init__(
        self,
        message: str = (
            "I am Eduvia's Teacher Assistant and can only help with Eduvia classrooms, "
            "lessons, students, assignments, assessments, reports, and organization workflows."
        ),
    ) -> None:
        super().__init__(message, code="OUT_OF_SCOPE", status_code=200)
