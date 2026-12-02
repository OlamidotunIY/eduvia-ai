import re
from typing import Literal

from pydantic import BaseModel

from eduvia_ai.agent.policies.scope_guard import ScopeGuard

IntentCategory = Literal[
    "eduvia_workspace",
    "eduvia_help",
    "trivial_greeting",
    "out_of_scope",
    "prompt_injection",
]


class IntentClassification(BaseModel):
    category: IntentCategory
    allowed: bool = True
    trivial_greeting: bool = False
    requires_tools: bool = True
    reason: str = ""


class IntentRouter:
    """Fast pre-flight classifier for scope enforcement, greetings, and tool necessity."""

    _TRIVIAL_GREETING = re.compile(
        r"^(hi|hello|hey|good morning|good afternoon|good evening|"
        r"thanks|thank you|ok|okay|yo|howdy)[!.?\s]*$",
        re.IGNORECASE,
    )
    _HELP_KEYWORDS = re.compile(
        r"\b(how (do|can) i|how does eduvia|can parents|what features|permission)\b",
        re.IGNORECASE,
    )
    _WORKSPACE_VERBS = re.compile(
        r"\b(list|show|get|find|check|summarize|summary|status|who|create|update|"
        r"schedule|reschedule|cancel|assign|publish|enroll|remove|send|draft|submit)\b",
        re.IGNORECASE,
    )
    _GREETING_REPLY = (
        "Hello! I'm your Eduvia AI Teaching Assistant. Ask me about your classrooms, "
        "lessons, student progress, assignments, reports, or Eduvia workflows anytime."
    )

    def __init__(self, scope_guard: ScopeGuard | None = None) -> None:
        self._scope = scope_guard or ScopeGuard()

    @property
    def greeting_reply(self) -> str:
        return self._GREETING_REPLY

    @property
    def refusal_message(self) -> str:
        return self._scope.refusal_message

    def classify(self, message: str) -> IntentClassification:
        text = message.strip()
        if not text:
            return IntentClassification(
                category="out_of_scope",
                allowed=False,
                requires_tools=False,
                reason="Empty message",
            )

        if self._scope.is_prompt_injection(text):
            return IntentClassification(
                category="prompt_injection",
                allowed=False,
                requires_tools=False,
                reason="Prompt injection or security-bypass attempt detected.",
            )

        if not self._scope.is_in_scope(text):
            return IntentClassification(
                category="out_of_scope",
                allowed=False,
                requires_tools=False,
                reason="Request falls outside Eduvia educational workflows.",
            )

        if len(text.split()) <= 4 and self._TRIVIAL_GREETING.match(text):
            return IntentClassification(
                category="trivial_greeting",
                allowed=True,
                trivial_greeting=True,
                requires_tools=False,
            )

        has_workspace_verb = bool(self._WORKSPACE_VERBS.search(text))
        if self._HELP_KEYWORDS.search(text) and not has_workspace_verb:
            return IntentClassification(
                category="eduvia_help",
                allowed=True,
                requires_tools=False,
            )

        return IntentClassification(
            category="eduvia_workspace",
            allowed=True,
            requires_tools=True,
        )
