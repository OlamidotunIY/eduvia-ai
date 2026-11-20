import re

from eduvia_ai.modules.agent.domain.models.intent_classification import IntentClassification
from eduvia_ai.modules.agent.domain.policies.scope_policy import ScopePolicy


class IntentClassifier:
    """Classifies teacher prompts into safe operational categories before LLM invocation."""

    _HELP_KEYWORDS = re.compile(
        r"\b(how (do|can) i|how does eduvia|can parents|what features|permission)\b",
        re.IGNORECASE,
    )
    _WORKSPACE_LOOKUP_VERBS = re.compile(
        r"\b(list|show|get|find|check|summarize|summary|status|who)\b",
        re.IGNORECASE,
    )

    def __init__(self, scope_policy: ScopePolicy | None = None) -> None:
        self._scope_policy = scope_policy or ScopePolicy()

    def classify(self, message: str) -> IntentClassification:
        text = message.strip()
        if not text:
            return IntentClassification(
                category="out_of_scope",
                allowed=False,
                reason="Empty message",
            )

        if self._scope_policy.is_prompt_injection(text):
            return IntentClassification(
                category="prompt_injection",
                allowed=False,
                reason="Prompt injection or security-bypass attempt detected.",
            )

        if not self._scope_policy.is_in_scope(text):
            return IntentClassification(
                category="out_of_scope",
                allowed=False,
                reason="Request falls outside Eduvia educational workflows.",
            )

        has_lookup_verb = bool(self._WORKSPACE_LOOKUP_VERBS.search(text))
        if self._HELP_KEYWORDS.search(text) and not has_lookup_verb:
            return IntentClassification(
                category="eduvia_help",
                allowed=True,
                requires_read_tools=False,
            )

        return IntentClassification(
            category="eduvia_workspace",
            allowed=True,
            requires_read_tools=has_lookup_verb,
        )
