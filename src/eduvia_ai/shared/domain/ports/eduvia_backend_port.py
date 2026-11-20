from abc import ABC, abstractmethod
from typing import Any


class EduviaBackendPort(ABC):
    """Port defining internal communication with the authoritative NestJS backend."""

    @abstractmethod
    async def ping_health(self) -> bool:
        ...

    @abstractmethod
    async def get_context(
        self,
        *,
        teacher_context_token: str,
        conversation_id: str,
        correlation_id: str,
        include_workspace_summary: bool = True,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    async def get_tools_catalog(
        self,
        *,
        teacher_context_token: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    async def execute_tool(
        self,
        *,
        teacher_context_token: str,
        tool_name: str,
        arguments: dict[str, Any],
        idempotency_key: str,
        correlation_id: str,
        proposal_id: str | None = None,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    async def propose_action(
        self,
        *,
        teacher_context_token: str,
        tool_name: str,
        arguments: dict[str, Any],
        human_summary: str,
        idempotency_key: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    async def append_conversation_message(
        self,
        *,
        teacher_context_token: str,
        conversation_id: str,
        role: str,
        content: str,
        input_mode: str,
        metadata: dict[str, Any] | None = None,
        summary_update: str | None = None,
        idempotency_key: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        ...
