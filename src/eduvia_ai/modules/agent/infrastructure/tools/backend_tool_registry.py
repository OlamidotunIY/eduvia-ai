from typing import Any

from eduvia_ai.modules.agent.domain.models import AgentTurnInput, ToolSpec
from eduvia_ai.modules.agent.domain.policies import ArgumentSanitizer, ToolArgumentValidator
from eduvia_ai.modules.agent.domain.ports import ToolRegistryPort
from eduvia_ai.shared.domain.errors import AuthorizationError, ExternalServiceError
from eduvia_ai.shared.domain.ports import EduviaBackendPort
from eduvia_ai.shared.infrastructure.logging import get_logger

logger = get_logger("agent.tool_registry")


class BackendToolRegistry(ToolRegistryPort):
    """Fetches permitted tools from NestJS and enforces Dual-Gate read/write boundaries."""

    def __init__(
        self,
        *,
        backend_port: EduviaBackendPort | None = None,
        argument_sanitizer: ArgumentSanitizer | None = None,
        argument_validator: ToolArgumentValidator | None = None,
        read_only: bool = False,
    ) -> None:
        self._backend = backend_port
        self._sanitizer = argument_sanitizer or ArgumentSanitizer()
        self._validator = argument_validator or ToolArgumentValidator()
        self._read_only = read_only

    def parse_raw_tools(
        self,
        raw_tools: list[dict[str, Any]],
        *,
        include_write: bool = True,
    ) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        for raw in raw_tools:
            spec = ToolSpec(
                name=str(raw.get("name") or ""),
                description=str(raw.get("description") or ""),
                parameters_schema=dict(
                    raw.get("parametersSchema") or raw.get("parameters_schema") or {}
                ),
                mode="write" if raw.get("mode") == "write" else "read",
                required_permission=(
                    raw.get("requiredPermission") or raw.get("required_permission")
                ),
                category=raw.get("category"),
                risk_level=raw.get("riskLevel") or raw.get("risk_level"),
                always_require_approval=bool(
                    raw.get("alwaysRequireApproval")
                    or raw.get("always_require_approval")
                    or False
                ),
            )
            if not include_write and spec.mode != "read":
                continue
            specs.append(spec)
        return specs

    async def _fetch_raw_catalog(self, turn_input: AgentTurnInput) -> list[dict[str, Any]]:
        if turn_input.permitted_tools is not None:
            return list(turn_input.permitted_tools)

        if self._backend is None or not turn_input.raw_teacher_context_token:
            return []

        try:
            catalog = await self._backend.get_tools_catalog(
                teacher_context_token=turn_input.raw_teacher_context_token,
                correlation_id=(
                    turn_input.correlation_id or turn_input.teacher_context.correlation_id or ""
                ),
            )
        except ExternalServiceError as exc:
            logger.warning(
                "tool_catalog_unavailable",
                conversation_id=turn_input.conversation_id,
                error=str(exc),
            )
            return []

        return list(catalog.get("tools") or [])

    async def list_read_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
        raw_tools = await self._fetch_raw_catalog(turn_input)
        return self.parse_raw_tools(raw_tools, include_write=False)

    async def list_permitted_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
        raw_tools = await self._fetch_raw_catalog(turn_input)
        return self.parse_raw_tools(raw_tools, include_write=not self._read_only)

    async def execute_read_tool(
        self,
        *,
        turn_input: AgentTurnInput,
        tool_name: str,
        arguments: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        if self._backend is None or not turn_input.raw_teacher_context_token:
            return {"status": "unavailable", "reason": "Backend connection is not configured."}

        allowed_tools = {spec.name: spec for spec in await self.list_read_tools(turn_input)}
        spec = allowed_tools.get(tool_name)
        if spec is None or spec.mode != "read":
            raise AuthorizationError(
                f"Tool '{tool_name}' is not permitted for direct read execution."
            )

        sanitized_args = self._sanitizer.sanitize(arguments)
        validation_errors = self._validator.validate(spec, sanitized_args)
        if validation_errors:
            return {
                "status": "invalid_arguments",
                "tool": tool_name,
                "errors": validation_errors,
            }

        return await self._backend.execute_tool(
            teacher_context_token=turn_input.raw_teacher_context_token,
            tool_name=tool_name,
            arguments=sanitized_args,
            idempotency_key=idempotency_key,
            correlation_id=(
                turn_input.correlation_id or turn_input.teacher_context.correlation_id or ""
            ),
        )

    async def propose_write_action(
        self,
        *,
        turn_input: AgentTurnInput,
        tool_name: str,
        arguments: dict[str, Any],
        human_summary: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        if self._read_only:
            raise AuthorizationError(
                f"Write tool '{tool_name}' is disabled while registry is in Read-Only mode."
            )
        if self._backend is None or not turn_input.raw_teacher_context_token:
            return {"status": "unavailable", "reason": "Backend connection is not configured."}

        allowed_write = {
            spec.name: spec
            for spec in await self.list_permitted_tools(turn_input)
            if spec.mode == "write"
        }
        spec = allowed_write.get(tool_name)
        if spec is None:
            raise AuthorizationError(
                f"Write tool '{tool_name}' is not authorized for this teacher."
            )

        sanitized_args = self._sanitizer.sanitize(arguments)
        validation_errors = self._validator.validate(spec, sanitized_args)
        if validation_errors:
            return {
                "status": "invalid_arguments",
                "tool": tool_name,
                "errors": validation_errors,
            }

        return await self._backend.propose_action(
            teacher_context_token=turn_input.raw_teacher_context_token,
            tool_name=tool_name,
            arguments=sanitized_args,
            human_summary=human_summary,
            idempotency_key=idempotency_key,
            correlation_id=(
                turn_input.correlation_id or turn_input.teacher_context.correlation_id or ""
            ),
        )
