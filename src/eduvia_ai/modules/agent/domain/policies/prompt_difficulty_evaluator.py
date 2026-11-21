import re

from eduvia_ai.modules.agent.domain.models import IntentClassification, PromptEvaluation
from eduvia_ai.shared.domain.models import ModelTierLevel


class PromptDifficultyEvaluator:
    """Zero-latency weighted scorer routing prompts to LOW / MEDIUM / HIGH model tiers."""

    _TRIVIAL_GREETING_PATTERN = re.compile(
        r"^(hi|hello|hey|good morning|good afternoon|good evening|"
        r"thanks|thank you|ok|okay|yo|howdy)[!.?\s]*$",
        re.IGNORECASE,
    )
    _HIGH_REASONING_VERBS = re.compile(
        r"\b(analy[sz]e|diagnose|compare|contrast|trend|root cause|differentiate|"
        r"remediation|across all|correlation|audit|evaluate|curriculum alignment|"
        r"multi[- ]week)\b",
        re.IGNORECASE,
    )
    _MEDIUM_TASK_VERBS = re.compile(
        r"\b(summarize|summary|draft|explain|review|outline|feedback|"
        r"create|prepare|suggest|help me|plan|generate)\b",
        re.IGNORECASE,
    )
    _DOMAIN_SIGNALS = (
        re.compile(r"\bclassrooms?\b", re.IGNORECASE),
        re.compile(r"\blesson(s| plans?)?\b", re.IGNORECASE),
        re.compile(r"\bstudents?|learners?\b", re.IGNORECASE),
        re.compile(r"\bboards?|assignments?|homework\b", re.IGNORECASE),
        re.compile(r"\bassessments?|mastery|quiz|scores?|grades?\b", re.IGNORECASE),
        re.compile(r"\breports?\b", re.IGNORECASE),
        re.compile(r"\banalytics|churn\b", re.IGNORECASE),
        re.compile(r"\bmessages?|conversations?\b", re.IGNORECASE),
    )
    _WORKSPACE_LOOKUP_VERBS = re.compile(
        r"\b(list|show|get|find|check|summarize|summary|status|who|analyze|diagnose|"
        r"compare|submissions?|missing|analytics|performance|trends?|progress|mastery|"
        r"students?|classrooms?|lessons?|messages?)\b",
        re.IGNORECASE,
    )
    _WORKSPACE_WRITE_VERBS = re.compile(
        r"\b(create|update|pause|close|enroll|add student|remove|schedule|"
        r"reschedule|start|complete|cancel|assign|publish|attach|cover|save|"
        r"draft|submit|post|send|notify|propose)\b",
        re.IGNORECASE,
    )

    _GREETING_REPLY = (
        "Hello! I'm your Eduvia AI Teaching Assistant. Ask me about your classrooms, "
        "lessons, student progress, assignments, reports, or Eduvia workflows anytime."
    )

    @property
    def trivial_greeting_reply(self) -> str:
        return self._GREETING_REPLY

    def evaluate(
        self,
        *,
        message: str,
        classification: IntentClassification,
        history_count: int = 0,
        has_summary: bool = False,
        max_allowed_tier: ModelTierLevel = "high",
    ) -> PromptEvaluation:
        cleaned = message.strip()
        words = cleaned.split()
        word_count = len(words)

        if word_count <= 4 and self._TRIVIAL_GREETING_PATTERN.match(cleaned):
            return PromptEvaluation(
                tier="low",
                score=0,
                trivial_greeting=True,
                attach_tools=False,
                max_output_tokens=160,
                reasons=["trivial_greeting_fast_path"],
            )

        score = 0
        reasons: list[str] = []

        if self._HIGH_REASONING_VERBS.search(cleaned):
            score += 35
            reasons.append("high_reasoning_verbs")
        elif classification.category == "eduvia_help" and word_count < 25:
            score += 5
            reasons.append("simple_help_query")
        elif self._MEDIUM_TASK_VERBS.search(cleaned):
            score += 20
            reasons.append("medium_task_verbs")
        else:
            score += 5

        domain_hits = sum(1 for pat in self._DOMAIN_SIGNALS if pat.search(cleaned))
        if domain_hits >= 3:
            score += 25
            reasons.append("cross_domain_synthesis")
        elif domain_hits == 2:
            score += 18
            reasons.append("dual_domain")
        elif domain_hits == 1:
            score += 8

        clause_markers = cleaned.count("?") + cleaned.count("\n") + len(
            re.findall(
                r"\b(and also|with criteria|step by step|for each)\b",
                cleaned,
                re.IGNORECASE,
            )
        )
        if word_count >= 60 or clause_markers >= 3:
            score += 22
            reasons.append("dense_prompt")
        elif word_count >= 25 or clause_markers >= 1:
            score += 12
            reasons.append("multi_clause")
        else:
            score += 3

        if history_count >= 8 or has_summary:
            score += 15
            reasons.append("deep_context")
        elif history_count >= 4:
            score += 8

        if classification.category == "eduvia_help":
            attach_tools = False
        else:
            attach_tools = (
                classification.requires_read_tools
                or bool(self._WORKSPACE_LOOKUP_VERBS.search(cleaned))
                or bool(self._WORKSPACE_WRITE_VERBS.search(cleaned))
            )

        if score >= 65:
            computed_tier: ModelTierLevel = "high"
            max_output_tokens = 2048
        elif score >= 28:
            computed_tier = "medium"
            max_output_tokens = 1200
        else:
            computed_tier = "low"
            max_output_tokens = 512

        tier_rank = {"low": 1, "medium": 2, "high": 3}
        effective_tier = (
            computed_tier
            if tier_rank[computed_tier] <= tier_rank[max_allowed_tier]
            else max_allowed_tier
        )
        if effective_tier != computed_tier:
            reasons.append(f"capped_to_org_max_{max_allowed_tier}")

        return PromptEvaluation(
            tier=effective_tier,
            score=min(score, 100),
            trivial_greeting=False,
            attach_tools=attach_tools,
            max_output_tokens=max_output_tokens,
            reasons=reasons,
        )
