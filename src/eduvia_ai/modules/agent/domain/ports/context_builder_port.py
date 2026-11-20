from abc import ABC, abstractmethod

from eduvia_ai.modules.agent.domain.models import AgentContext, AgentTurnInput


class ContextBuilderPort(ABC):
    """Port hydrating teacher/org/conversation context before prompt assembly."""

    @abstractmethod
    async def build_context(self, turn_input: AgentTurnInput) -> AgentContext:
        raise NotImplementedError
