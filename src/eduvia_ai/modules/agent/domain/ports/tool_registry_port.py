from abc import ABC, abstractmethod
from typing import Any

from eduvia_ai.modules.agent.domain.models import AgentTurnInput, ToolSpec


class ToolRegistryPort(ABC):
    """Port listing read-only tools and safely executing permitted read tools."""

    @abstractmethod
    async def list_read_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
        raise NotImplementedError

    @abstractmethod
    async def execute_read_tool(
        self,
        *,
        turn_input: AgentTurnInput,
        tool_name: str,
        arguments: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        raise NotImplementedError
