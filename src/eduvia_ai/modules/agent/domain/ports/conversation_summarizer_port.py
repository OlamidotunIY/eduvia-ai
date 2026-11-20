from abc import ABC, abstractmethod

from eduvia_ai.shared.domain.models import ChatMessage


class ConversationSummarizerPort(ABC):
    """Port compressing older conversation messages into a compact rolling summary."""

    @abstractmethod
    def summarize_if_needed(
        self,
        *,
        existing_summary: str | None,
        messages: list[ChatMessage],
        latest_user_message: str,
        latest_assistant_message: str,
    ) -> str | None:
        raise NotImplementedError
