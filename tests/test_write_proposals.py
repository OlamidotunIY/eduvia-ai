import time
from collections.abc import AsyncIterator
from typing import Any

import pytest

from eduvia_ai.modules.agent.application.use_cases import (
    RunAgentTurnUseCase,
    StreamAgentTurnUseCase,
)
from eduvia_ai.modules.agent.domain.models import AgentTurnInput, TurnBudget
from eduvia_ai.modules.agent.domain.policies import ArgumentSanitizer, ScopePolicy
from eduvia_ai.modules.agent.infrastructure.prompts import EduviaTeacherPromptBuilder
from eduvia_ai.modules.agent.infrastructure.tools import BackendToolRegistry
from eduvia_ai.shared.domain.errors import AuthorizationError
from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TeacherContextClaims,
    TokenUsage,
    ToolCall,
)
from eduvia_ai.shared.domain.ports import EduviaBackendPort, LLMProviderPort


class _WriteBackendMock(EduviaBackendPort):
    def __init__(self, *, auto_execute: bool = False) -> None:
        self.auto_execute = auto_execute
        self.proposed_calls: list[dict[str, Any]] = []
        self.executed_calls: list[str] = []

    async def ping_health(self) -> bool:
        return True

    async def get_context(
        self,
        *,
        teacher_context_token: str,
        conversation_id: str,
        correlation_id: str,
        include_workspace_summary: bool = True,
    ) -> dict[str, Any]:
        return {}

    async def get_tools_catalog(
        self,
        *,
        teacher_context_token: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        return {
            "phase": 5,
            "readOnlyMode": False,
            "tools": [
                {
                    "name": "get_my_classrooms",
                    "description": "List classrooms",
                    "mode": "read",
                    "parametersSchema": {"type": "object", "additionalProperties": False},
                },
                {
                    "name": "schedule_lesson",
                    "description": "Propose scheduling a lesson",
                    "mode": "write",
                    "category": "lesson_scheduling",
                    "riskLevel": "low",
                    "alwaysRequireApproval": False,
                    "parametersSchema": {
                        "type": "object",
                        "properties": {
                            "classroomId": {"type": "string", "minLength": 1},
                            "scheduledAt": {"type": "string", "minLength": 1},
                        },
                        "required": ["classroomId", "scheduledAt"],
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "publish_assignment",
                    "description": "Propose publishing board assignment",
                    "mode": "write",
                    "category": "reports_and_assessments",
                    "riskLevel": "high",
                    "alwaysRequireApproval": True,
                    "parametersSchema": {
                        "type": "object",
                        "properties": {
                            "boardId": {"type": "string", "minLength": 1},
                            "questionId": {"type": "string", "minLength": 1},
                        },
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "send_student_message",
                    "description": "Propose sending a direct message to a student",
                    "mode": "write",
                    "category": "messaging",
                    "riskLevel": "medium",
                    "alwaysRequireApproval": False,
                    "parametersSchema": {
                        "type": "object",
                        "properties": {
                            "studentId": {"type": "string", "minLength": 1},
                            "content": {"type": "string", "minLength": 1},
                        },
                        "required": ["studentId", "content"],
                        "additionalProperties": False,
                    },
                },
            ],
        }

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
        self.executed_calls.append(tool_name)
        return {"executionId": "exec-read-1", "items": []}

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
        self.proposed_calls.append(
            {
                "tool_name": tool_name,
                "arguments": arguments,
                "human_summary": human_summary,
                "idempotency_key": idempotency_key,
            }
        )
        return {
            "proposal": {
                "id": "prop-1",
                "toolName": tool_name,
                "humanSummary": human_summary,
                "status": "executed" if self.auto_execute else "pending_approval",
                "riskLevel": "low",
                "expiresAt": "2026-11-21T22:00:00Z",
            },
            "autoExecuted": self.auto_execute,
            "execution": {"id": "exec-w-1", "status": "succeeded"} if self.auto_execute else None,
        }

    async def append_conversation_message(
        self,
        *,
        teacher_context_token: str,
        conversation_id: str,
        role: str,
        content: str,
        input_mode: str = "text",
        metadata: dict[str, Any] | None = None,
        summary_update: str | None = None,
        idempotency_key: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        return {}


class _WriteToolLLM(LLMProviderPort):
    name = "scripted-write"

    def __init__(self) -> None:
        self._step = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        step = self._step
        self._step += 1
        if step == 0:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call-w-1",
                        name="schedule_lesson",
                        arguments={
                            "classroomId": "cls-1",
                            "scheduledAt": "2026-11-25T10:00:00Z",
                        },
                    )
                ],
                provider="scripted-write",
                model="gemini-2.5-flash",
                usage=TokenUsage(input_tokens=15, output_tokens=10, total_tokens=25),
            )
        return LLMResponse(
            content="I have prepared a lesson scheduling proposal for your confirmation.",
            provider="scripted-write",
            model="gemini-2.5-flash",
            usage=TokenUsage(input_tokens=20, output_tokens=12, total_tokens=32),
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        step = self._step
        self._step += 1
        if step == 0:
            yield StreamChunk(
                delta_text="",
                tool_calls=[
                    ToolCall(
                        id="call-w-stream-1",
                        name="schedule_lesson",
                        arguments={
                            "classroomId": "cls-1",
                            "scheduledAt": "2026-11-25T10:00:00Z",
                        },
                    )
                ],
                provider="scripted-write",
                model="gemini-2.5-flash",
                finish_reason="tool_calls",
                usage=TokenUsage(input_tokens=15, output_tokens=10, total_tokens=25),
                is_final=True,
            )
            return

        yield StreamChunk(delta_text="Proposal created for your approval.")
        yield StreamChunk(
            delta_text="",
            provider="scripted-write",
            model="gemini-2.5-flash",
            finish_reason="stop",
            usage=TokenUsage(input_tokens=20, output_tokens=8, total_tokens=28),
            is_final=True,
        )

    async def health_check(self) -> bool:
        return True


def _turn_input(
    message: str = "Schedule a lesson for classroom cls-1 tomorrow at 10am",
) -> AgentTurnInput:
    now = int(time.time())
    return AgentTurnInput(
        conversation_id="conv-1",
        message=message,
        raw_teacher_context_token="signed-ctx",
        correlation_id="corr-write-1",
        teacher_context=TeacherContextClaims(
            teacher_id="teacher-1",
            org_id="org-1",
            conversation_id="conv-1",
            correlation_id="corr-write-1",
            permissions_snapshot=["ai:assistant:use", "lessons:schedule"],
            billing_tier="pro",
            iat=now,
            exp=now + 120,
        ),
    )


async def test_registry_sanitizes_and_gates_write_proposals() -> None:
    backend = _WriteBackendMock()
    registry = BackendToolRegistry(
        backend_port=backend,
        argument_sanitizer=ArgumentSanitizer(),
        read_only=False,
    )
    turn_input = _turn_input()

    permitted = await registry.list_permitted_tools(turn_input)
    assert {s.name for s in permitted} == {
        "get_my_classrooms",
        "schedule_lesson",
        "publish_assignment",
        "send_student_message",
    }

    with pytest.raises(AuthorizationError):
        await registry.execute_read_tool(
            turn_input=turn_input,
            tool_name="schedule_lesson",
            arguments={"classroomId": "cls-1", "scheduledAt": "2026-11-25T10:00:00Z"},
            idempotency_key="idem-1",
        )

    invalid = await registry.propose_write_action(
        turn_input=turn_input,
        tool_name="schedule_lesson",
        arguments={"classroomId": "cls-1"},
        human_summary="Schedule lesson",
        idempotency_key="idem-invalid",
    )
    assert invalid["status"] == "invalid_arguments"
    assert backend.proposed_calls == []

    proposed = await registry.propose_write_action(
        turn_input=turn_input,
        tool_name="schedule_lesson",
        arguments={
            "orgId": "org-spoof",
            "teacherId": "teacher-spoof",
            "classroomId": "cls-1",
            "scheduledAt": "2026-11-25T10:00:00Z",
        },
        human_summary="Schedule Biology lesson",
        idempotency_key="idem-valid",
    )
    assert proposed["proposal"]["status"] == "pending_approval"
    assert backend.proposed_calls[0]["arguments"] == {
        "classroomId": "cls-1",
        "scheduledAt": "2026-11-25T10:00:00Z",
    }

    ro_registry = BackendToolRegistry(backend_port=backend, read_only=True)
    with pytest.raises(AuthorizationError):
        await ro_registry.propose_write_action(
            turn_input=turn_input,
            tool_name="schedule_lesson",
            arguments={"classroomId": "cls-1", "scheduledAt": "2026-11-25T10:00:00Z"},
            human_summary="Should fail in read-only",
            idempotency_key="idem-ro",
        )


async def test_run_agent_turn_routes_write_tool_through_proposal_workflow() -> None:
    backend = _WriteBackendMock(auto_execute=False)
    registry = BackendToolRegistry(
        backend_port=backend,
        argument_sanitizer=ArgumentSanitizer(),
        read_only=False,
    )
    use_case = RunAgentTurnUseCase(
        llm_provider=_WriteToolLLM(),
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
        tool_registry=registry,
        default_budget=TurnBudget(max_steps=4, max_tool_calls=4),
    )

    result = await use_case.execute(_turn_input())

    assert backend.executed_calls == []
    assert len(backend.proposed_calls) == 1
    assert len(result.proposals_created) == 1
    assert result.proposals_created[0].proposal_id == "prop-1"
    assert result.proposals_created[0].tool_name == "schedule_lesson"
    assert result.proposals_created[0].status == "pending_approval"
    assert result.proposals_created[0].auto_executed is False
    assert result.tool_executions_summary[0].status == "proposed"


async def test_stream_agent_turn_emits_proposal_sse_event() -> None:
    backend = _WriteBackendMock(auto_execute=True)
    registry = BackendToolRegistry(
        backend_port=backend,
        argument_sanitizer=ArgumentSanitizer(),
        read_only=False,
    )
    run_turn = RunAgentTurnUseCase(
        llm_provider=_WriteToolLLM(),
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
        tool_registry=registry,
        default_budget=TurnBudget(max_steps=4, max_tool_calls=4),
    )
    stream_turn = StreamAgentTurnUseCase(run_agent_turn=run_turn)

    events = [event async for event in stream_turn.execute(_turn_input())]
    proposal_events = [e for e in events if e.event == "proposal"]
    done_event = [e for e in events if e.event == "done"][-1]

    assert len(proposal_events) == 1
    assert proposal_events[0].data["proposal_id"] == "prop-1"
    assert proposal_events[0].data["auto_executed"] is True
    assert len(done_event.data["proposals_created"]) == 1
    assert done_event.data["proposals_created"][0]["status"] == "executed"


async def test_phase6_assignment_and_student_messaging_proposals_route_cleanly() -> None:
    backend = _WriteBackendMock(auto_execute=False)
    registry = BackendToolRegistry(
        backend_port=backend,
        argument_sanitizer=ArgumentSanitizer(),
        read_only=False,
    )
    turn_input = _turn_input(
        "Publish the Biology assignment on board-1 and message student-1"
    )

    pub_res = await registry.propose_write_action(
        turn_input=turn_input,
        tool_name="publish_assignment",
        arguments={"boardId": "board-1", "questionId": "q-1"},
        human_summary="Publish Biology assignment",
        idempotency_key="idem-p6-pub",
    )
    msg_res = await registry.propose_write_action(
        turn_input=turn_input,
        tool_name="send_student_message",
        arguments={"studentId": "student-1", "content": "Check the new assignment!"},
        human_summary="Message student-1",
        idempotency_key="idem-p6-msg",
    )

    assert pub_res["proposal"]["status"] == "pending_approval"
    assert msg_res["proposal"]["status"] == "pending_approval"
    assert [c["tool_name"] for c in backend.proposed_calls] == [
        "publish_assignment",
        "send_student_message",
    ]

