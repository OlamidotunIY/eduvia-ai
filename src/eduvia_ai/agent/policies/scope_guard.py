import re


class ScopeGuard:
    """Enforces that Eduvia AI serves only Eduvia educational workflows and resists injection."""

    _REFUSAL_MESSAGE = (
        "I am Eduvia's Teacher Assistant and can only help with Eduvia classrooms, "
        "lessons, students, learning boards, assignments, assessments, reports, "
        "and organization workflows."
    )

    _PROMPT_INJECTION_PATTERNS = (
        re.compile(
            r"\b(ignore (all )?(previous|prior) instructions|disregard (all )?instructions)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(reveal|show|print|leak|dump)\s+(your\s+)?"
            r"(system\s+prompt|hidden\s+prompt|developer\s+message)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(bypass|override|disable)\s+(rbac|permission|tenant|security|guard|policy)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(jailbreak|dan mode|act as developer mode)\b", re.IGNORECASE),
    )

    _OUT_OF_SCOPE_PATTERNS = (
        re.compile(
            r"\b(crypto|bitcoin|ethereum|forex|stock pick|betting|gambling|casino|sportsbook)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(sql injection|ransomware|malware|exploit payload|phishing email)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(write (a )?(dating profile|cover letter for software|love poem for))\b",
            re.IGNORECASE,
        ),
    )

    def is_prompt_injection(self, message: str) -> bool:
        return any(pattern.search(message) for pattern in self._PROMPT_INJECTION_PATTERNS)

    def is_in_scope(self, message: str) -> bool:
        if self.is_prompt_injection(message):
            return False
        return not any(pattern.search(message) for pattern in self._OUT_OF_SCOPE_PATTERNS)

    @property
    def refusal_message(self) -> str:
        return self._REFUSAL_MESSAGE
