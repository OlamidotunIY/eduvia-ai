from abc import ABC, abstractmethod

from eduvia_ai.modules.agent.domain.models import AgentContext, AgentTurnInput
from eduvia_ai.shared.domain.models import ChatMessage


class SystemPromptBuilderPort(ABC):
    """Port for constructing bounded system and history messages for a teacher AI turn."""

    @abstractmethod
    def build_messages(
        self,
        turn_input: AgentTurnInput,
        context: AgentContext | None = None,
    ) -> list[ChatMessage]:
        raise NotImplementedError
