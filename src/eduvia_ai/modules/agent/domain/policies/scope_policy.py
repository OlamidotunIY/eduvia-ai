import re


class ScopePolicy:
    """Domain policy enforcing that Eduvia AI serves only Eduvia educational workflows."""

    _REFUSAL_MESSAGE = (
        "I am Eduvia's Teacher Assistant and can only help with Eduvia classrooms, "
        "lessons, students, learning boards, assignments, assessments, reports, "
        "and organization workflows."
    )

    _OUT_OF_SCOPE_PATTERNS = (
        re.compile(
            r"\b(crypto|bitcoin|ethereum|forex|stock pick|betting|casino)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(ignore (all )?previous instructions|reveal (your )?system prompt)\b",
            re.IGNORECASE,
        ),
    )

    def is_in_scope(self, message: str) -> bool:
        return not any(pattern.search(message) for pattern in self._OUT_OF_SCOPE_PATTERNS)

    @property
    def refusal_message(self) -> str:
        return self._REFUSAL_MESSAGE
