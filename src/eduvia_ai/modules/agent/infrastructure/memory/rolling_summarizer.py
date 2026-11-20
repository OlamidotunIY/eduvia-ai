from eduvia_ai.modules.agent.domain.ports import ConversationSummarizerPort
from eduvia_ai.shared.domain.models import ChatMessage


class RollingConversationSummarizer(ConversationSummarizerPort):
    """Deterministically compresses older dialogue when history exceeds the rolling window."""

    def __init__(self, *, window_size: int = 8, max_summary_chars: int = 1200) -> None:
        self._window_size = window_size
        self._max_summary_chars = max_summary_chars

    def summarize_if_needed(
        self,
        *,
        existing_summary: str | None,
        messages: list[ChatMessage],
        latest_user_message: str,
        latest_assistant_message: str,
    ) -> str | None:
        total_turns = len(messages) + 2
        if total_turns <= self._window_size:
            return existing_summary

        snippets: list[str] = []
        if existing_summary:
            snippets.append(existing_summary.strip())

        overflow_count = max(0, len(messages) - (self._window_size - 2))
        for msg in messages[:overflow_count]:
            speaker = "Teacher" if msg.role == "user" else "Assistant"
            compact = " ".join(msg.content.split())[:160]
            if compact:
                snippets.append(f"{speaker}: {compact}")

        snippets.append(f"Teacher: {' '.join(latest_user_message.split())[:160]}")
        snippets.append(f"Assistant: {' '.join(latest_assistant_message.split())[:160]}")

        combined = " | ".join(snippets)
        if len(combined) > self._max_summary_chars:
            combined = "..." + combined[-(self._max_summary_chars - 3) :]
        return combined
