import time
from collections.abc import AsyncIterator
from typing import Any

import pytest

from eduvia_ai.modules.agent.application.use_cases import RunAgentTurnUseCase
from eduvia_ai.modules.agent.domain.models import AgentTurnInput, ToolSpec, TurnBudget
from eduvia_ai.modules.agent.domain.policies import ArgumentSanitizer, ScopePolicy
from eduvia_ai.modules.agent.domain.ports import ToolRegistryPort
from eduvia_ai.modules.agent.infrastructure.memory import RollingConversationSummarizer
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


class _ScriptedLLM(LLMProviderPort):
    name = "scripted"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return self._responses.pop(0)

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        resp = await self.generate(request)
        yield StreamChunk(delta_text=resp.content, is_final=False)
        yield StreamChunk(delta_text="", usage=resp.usage, is_final=True)

    async def health_check(self) -> bool:
        return True


class _FakeBackendPort(EduviaBackendPort):
    def __init__(self) -> None:
        self.executed: list[tuple[str, dict[str, Any]]] = []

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
            "tools": [
                {
                    "name": "list_classrooms",
                    "description": "List classrooms owned by teacher",
                    "mode": "read",
                    "parametersSchema": {"type": "object"},
                },
                {
                    "name": "delete_classroom",
                    "description": "Delete classroom",
                    "mode": "write",
                    "parametersSchema": {"type": "object"},
                },
            ]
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
        self.executed.append((tool_name, arguments))
        return {"executionId": "exec-1", "classrooms": [{"id": "cls-1", "name": "Algebra I"}]}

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
        return {}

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


def _make_turn_input(message: str = "List my classrooms") -> AgentTurnInput:
    now = int(time.time())
    return AgentTurnInput(
        conversation_id="conv-1",
        message=message,
        raw_teacher_context_token="signed-token",
        teacher_context=TeacherContextClaims(
            teacher_id="teacher-1",
            org_id="org-1",
            conversation_id="conv-1",
            correlation_id="corr-1",
            permissions_snapshot=["ai:assistant:use"],
            billing_tier="pro",
            iat=now,
            exp=now + 120,
        ),
    )


async def test_backend_tool_registry_enforces_read_only_and_sanitizes_args() -> None:
    backend = _FakeBackendPort()
    registry = BackendToolRegistry(
        backend_port=backend,
        argument_sanitizer=ArgumentSanitizer(),
        read_only=True,
    )
    turn_input = _make_turn_input()

    specs = await registry.list_read_tools(turn_input)
    assert [s.name for s in specs] == ["list_classrooms"]

    result = await registry.execute_read_tool(
        turn_input=turn_input,
        tool_name="list_classrooms",
        arguments={"orgId": "spoofed-org", "teacher_id": "spoofed-teacher", "status": "active"},
        idempotency_key="idem-1",
    )
    assert result["classrooms"][0]["name"] == "Algebra I"
    assert backend.executed == [("list_classrooms", {"status": "active"})]

    with pytest.raises(AuthorizationError):
        await registry.execute_read_tool(
            turn_input=turn_input,
            tool_name="delete_classroom",
            arguments={"classroomId": "cls-1"},
            idempotency_key="idem-2",
        )


async def test_run_agent_turn_executes_bounded_read_tool_loop_and_enforces_budget() -> None:
    backend = _FakeBackendPort()
    registry = BackendToolRegistry(backend_port=backend, read_only=True)
    llm = _ScriptedLLM(
        responses=[
            LLMResponse(
                provider="mock",
                model="gpt-test",
                content="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="list_classrooms",
                        arguments={"orgId": "spoof", "limit": 5},
                    )
                ],
                usage=TokenUsage(input_tokens=20, output_tokens=10, total_tokens=30),
            ),
            LLMResponse(
                provider="mock",
                model="gpt-test",
                content="You currently have 1 active classroom: Algebra I.",
                usage=TokenUsage(input_tokens=40, output_tokens=15, total_tokens=55),
            ),
        ]
    )

    use_case = RunAgentTurnUseCase(
        llm_provider=llm,
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
        tool_registry=registry,
        summarizer=RollingConversationSummarizer(),
        default_budget=TurnBudget(max_steps=4, max_tool_calls=3),
    )

    result = await use_case.execute(_make_turn_input())
    assert result.assistant_message == "You currently have 1 active classroom: Algebra I."
    assert result.usage.total_tokens == 85
    assert len(result.tool_executions_summary) == 1
    assert result.tool_executions_summary[0].tool_name == "list_classrooms"
    assert result.tool_executions_summary[0].status == "succeeded"
    assert len(result.citations) == 1
    assert result.citations[0].document_id == "exec-1"
    assert result.citations[0].title == "tool:list_classrooms"
    assert backend.executed == [("list_classrooms", {"limit": 5})]


async def test_run_agent_turn_executes_tools_concurrently_and_validates_args() -> None:
    import asyncio

    class _ParallelAndValidatedBackend(EduviaBackendPort):
        def __init__(self) -> None:
            self.active = 0
            self.max_concurrent = 0
            self.executed: list[str] = []

        async def ping_health(self) -> bool:
            return True

        async def get_context(self, **kwargs: Any) -> dict[str, Any]:
            return {}

        async def get_tools_catalog(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "tools": [
                    {
                        "name": "tool_a",
                        "description": "Read A",
                        "mode": "read",
                        "parametersSchema": {
                            "type": "object",
                            "properties": {"id": {"type": "string", "minLength": 1}},
                            "required": ["id"],
                            "additionalProperties": False,
                        },
                    },
                    {
                        "name": "tool_b",
                        "description": "Read B",
                        "mode": "read",
                        "parametersSchema": {"type": "object", "properties": {}},
                    },
                ]
            }

        async def execute_tool(self, *, tool_name: str, **kwargs: Any) -> dict[str, Any]:
            self.active += 1
            self.max_concurrent = max(self.max_concurrent, self.active)
            await asyncio.sleep(0.03)
            self.active -= 1
            self.executed.append(tool_name)
            return {"executionId": f"exec-{tool_name}", "ok": True}

        async def propose_action(self, **kwargs: Any) -> dict[str, Any]:
            return {}

        async def append_conversation_message(self, **kwargs: Any) -> dict[str, Any]:
            return {}

    backend = _ParallelAndValidatedBackend()
    registry = BackendToolRegistry(backend_port=backend, read_only=True)
    llm = _ScriptedLLM(
        responses=[
            LLMResponse(
                provider="mock",
                model="gpt-test",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="tool_a", arguments={"id": "cls-1"}),
                    ToolCall(id="c2", name="tool_b", arguments={}),
                    # Missing required 'id' -> blocked client-side before backend HTTP call
                    ToolCall(id="c3", name="tool_a", arguments={}),
                ],
            ),
            LLMResponse(provider="mock", model="gpt-test", content="Done."),
        ]
    )
    use_case = RunAgentTurnUseCase(
        llm_provider=llm,
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
        tool_registry=registry,
    )

    result = await use_case.execute(_make_turn_input("Check classroom data"))
    assert result.assistant_message == "Done."
    assert backend.max_concurrent == 2
    assert set(backend.executed) == {"tool_a", "tool_b"}
    assert [s.status for s in result.tool_executions_summary] == [
        "succeeded",
        "succeeded",
        "invalid_arguments",
    ]


async def test_run_agent_turn_truncates_huge_tool_results_and_handles_tool_errors() -> None:
    from eduvia_ai.shared.domain.errors import ExternalServiceError

    class _LargeAndFailingRegistry(ToolRegistryPort):
        async def list_read_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
            return [
                ToolSpec(name="big_tool", description="Big", mode="read"),
                ToolSpec(name="flaky_tool", description="Flaky", mode="read"),
            ]

        async def execute_read_tool(self, *, turn_input, tool_name, arguments, idempotency_key):
            if tool_name == "flaky_tool":
                raise ExternalServiceError("Backend unavailable", status_code=502, code="DOWN")
            return {"executionId": "exec-big", "blob": "x" * 9000}

    llm = _ScriptedLLM(
        responses=[
            LLMResponse(
                provider="mock",
                model="gpt-test",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="big_tool", arguments={}),
                    ToolCall(id="c2", name="flaky_tool", arguments={}),
                ],
            ),
            LLMResponse(
                provider="mock",
                model="gpt-test",
                content="Handled partial results.",
            ),
        ]
    )
    use_case = RunAgentTurnUseCase(
        llm_provider=llm,
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
        tool_registry=_LargeAndFailingRegistry(),
    )

    result = await use_case.execute(_make_turn_input("Check student submissions"))
    assert result.assistant_message == "Handled partial results."
    assert [s.status for s in result.tool_executions_summary] == ["succeeded", "error"]
    tool_msgs = [m for m in llm.requests[1].messages if m.role == "tool"]
    assert len(tool_msgs[0].content) < 6200
    assert '"truncated": true' in tool_msgs[0].content
    assert '"status": "error"' in tool_msgs[1].content


async def test_preloaded_context_skips_roundtrips_and_greeting_uses_zero_tokens() -> None:
    from eduvia_ai.modules.agent.infrastructure.context import BackendContextBuilder

    class _FailOnRoundTripBackend(_FakeBackendPort):
        async def get_context(self, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("Should not call GET /context when preloaded_context is set.")

        async def get_tools_catalog(self, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("Should not call GET /tools/catalog when permitted_tools is set.")

    backend = _FailOnRoundTripBackend()
    llm = _ScriptedLLM(
        responses=[
            LLMResponse(
                provider="gemini",
                model="gemini-4-hydrogen",
                content="You have 1 classroom.",
            )
        ]
    )
    use_case = RunAgentTurnUseCase(
        llm_provider=llm,
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
        context_builder=BackendContextBuilder(backend_port=backend),
        tool_registry=BackendToolRegistry(backend_port=backend, read_only=True),
    )

    greeting_turn = _make_turn_input("hi")
    greeting_res = await use_case.execute(greeting_turn)
    assert greeting_res.provider == "eduvia-fastpath"
    assert greeting_res.usage.total_tokens == 0
    assert len(llm.requests) == 0

    preloaded_turn = _make_turn_input("List my classrooms").model_copy(
        update={
            "preloaded_context": {
                "teacher": {"firstName": "Ada", "lastName": "Lovelace", "timezone": "UTC"},
                "organization": {"name": "Stem Academy", "country": "NG", "billingTier": "pro"},
                "preferences": {"tone": "concise", "customNotes": None},
                "conversation": {"summary": None},
                "recentMessages": [],
                "workspaceSummary": {"subjects": [{"id": "s1", "name": "Math"}]},
            },
            "permitted_tools": [
                {
                    "name": "get_my_classrooms",
                    "description": "List classrooms",
                    "mode": "read",
                    "parametersSchema": {"type": "object", "properties": {}},
                }
            ],
        }
    )
    ok_res = await use_case.execute(preloaded_turn)
    assert ok_res.assistant_message == "You have 1 classroom."
    assert len(llm.requests) == 1
    assert llm.requests[0].tools[0].name == "get_my_classrooms"


async def test_run_agent_turn_stops_when_tool_call_budget_exceeded() -> None:
    class _LoopingRegistry(ToolRegistryPort):
        async def list_read_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
            return [ToolSpec(name="lookup", description="Read lookup", mode="read")]

        async def execute_read_tool(self, *, turn_input, tool_name, arguments, idempotency_key):
            return {"ok": True}

    llm = _ScriptedLLM(
        responses=[
            LLMResponse(
                provider="mock",
                model="gpt-test",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="lookup", arguments={"page": 1}),
                    ToolCall(id="c2", name="lookup", arguments={"page": 2}),
                ],
            )
        ]
    )
    use_case = RunAgentTurnUseCase(
        llm_provider=llm,
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
        tool_registry=_LoopingRegistry(),
        default_budget=TurnBudget(max_steps=3, max_tool_calls=1),
    )

    result = await use_case.execute(_make_turn_input("Check classroom pages"))
    assert result.finish_reason == "tool_budget_exceeded"
    assert len(result.tool_executions_summary) == 1
