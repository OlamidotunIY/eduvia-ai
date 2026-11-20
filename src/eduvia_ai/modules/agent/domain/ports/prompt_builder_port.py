from abc import ABC, abstractmethod

from eduvia_ai.modules.agent.domain.models import AgentTurnInput
from eduvia_ai.shared.domain.models import ChatMessage


class SystemPromptBuilderPort(ABC):
    """Port for constructing bounded system context messages for a teacher AI turn."""

    @abstractmethod
    def build_messages(self, turn_input: AgentTurnInput) -> list[ChatMessage]:
        ...
