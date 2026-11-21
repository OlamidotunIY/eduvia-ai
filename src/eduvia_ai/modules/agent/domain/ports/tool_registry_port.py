from abc import ABC, abstractmethod
from typing import Any

from eduvia_ai.modules.agent.domain.models import AgentTurnInput, ToolSpec
from eduvia_ai.shared.domain.errors import AuthorizationError


class ToolRegistryPort(ABC):
    """Port listing authorized tools and routing read vs write-proposal execution."""

    @abstractmethod
    async def list_read_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
        raise NotImplementedError

    async def list_permitted_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
        return await self.list_read_tools(turn_input)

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

    async def propose_write_action(
        self,
        *,
        turn_input: AgentTurnInput,
        tool_name: str,
        arguments: dict[str, Any],
        human_summary: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        raise AuthorizationError(
            f"Write action '{tool_name}' requires an action proposal-enabled registry."
        )
