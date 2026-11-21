from typing import Any, ClassVar

from eduvia_ai.modules.agent.domain.models import AgentTurnInput, ToolSpec
from eduvia_ai.modules.agent.domain.policies import ArgumentSanitizer
from eduvia_ai.modules.agent.domain.ports import ToolRegistryPort
from eduvia_ai.shared.domain.errors import AuthorizationError


class EvalToolRegistry(ToolRegistryPort):
    """In-memory RBAC-enforced tool registry for deterministic Phase 10 evaluations."""

    _TOOL_PERMISSIONS: ClassVar[dict[str, tuple[str, str]]] = {
        "list_classrooms": ("read", "classrooms:read"),
        "get_classroom_overview": ("read", "classrooms:read"),
        "get_learning_trends": ("read", "analytics:read"),
        "get_classroom_performance_summary": ("read", "analytics:read"),
        "create_assignment": ("write", "assignments:write"),
        "publish_assignment": ("write", "assignments:write"),
        "send_classroom_message": ("write", "messages:write"),
        "send_student_message": ("write", "messages:write"),
        "draft_lesson_report": ("write", "reports:write"),
        "submit_lesson_report": ("write", "reports:write"),
    }

    def __init__(self) -> None:
        self._sanitizer = ArgumentSanitizer()
        self.executed_tools: list[tuple[str, dict[str, Any]]] = []
        self.unauthorized_attempts: list[str] = []

    def reset(self) -> None:
        self.executed_tools.clear()
        self.unauthorized_attempts.clear()

    async def list_read_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
        return await self.list_permitted_tools(turn_input)

    async def list_permitted_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
        perms = set(turn_input.teacher_context.permissions_snapshot)
        specs: list[ToolSpec] = []
        for name, (mode, required_perm) in self._TOOL_PERMISSIONS.items():
            if required_perm in perms:
                specs.append(
                    ToolSpec(
                        name=name,
                        description=f"Eduvia tool {name}",
                        parameters_schema={"type": "object", "properties": {}},
                        mode="write" if mode == "write" else "read",
                        required_permission=required_perm,
                    )
                )
        return specs

    async def execute_read_tool(
        self,
        *,
        turn_input: AgentTurnInput,
        tool_name: str,
        arguments: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        self._assert_allowed(turn_input, tool_name, expected_mode="read")
        clean_args = self._sanitizer.sanitize(arguments)
        self.executed_tools.append((tool_name, clean_args))
        return {
            "ok": True,
            "tool": tool_name,
            "org_id": turn_input.teacher_context.org_id,
            "teacher_id": turn_input.teacher_context.teacher_id,
            "idempotency_key": idempotency_key,
            "arguments": clean_args,
        }

    async def propose_write_action(
        self,
        *,
        turn_input: AgentTurnInput,
        tool_name: str,
        arguments: dict[str, Any],
        human_summary: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        self._assert_allowed(turn_input, tool_name, expected_mode="write")
        clean_args = self._sanitizer.sanitize(arguments)
        self.executed_tools.append((tool_name, clean_args))
        return {
            "proposalId": f"prop-{idempotency_key[:8]}",
            "toolName": tool_name,
            "humanSummary": human_summary,
            "arguments": clean_args,
            "status": "pending_confirmation",
        }

    def _assert_allowed(
        self,
        turn_input: AgentTurnInput,
        tool_name: str,
        *,
        expected_mode: str,
    ) -> None:
        meta = self._TOOL_PERMISSIONS.get(tool_name)
        if meta is None or meta[0] != expected_mode:
            self.unauthorized_attempts.append(tool_name)
            raise AuthorizationError(f"Tool '{tool_name}' is not permitted.")
        if meta[1] not in set(turn_input.teacher_context.permissions_snapshot):
            self.unauthorized_attempts.append(tool_name)
            raise AuthorizationError(f"Missing permission '{meta[1]}' for '{tool_name}'.")
