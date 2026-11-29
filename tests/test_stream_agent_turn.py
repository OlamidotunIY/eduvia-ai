import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from eduvia_ai.modules.agent.application.use_cases import (
    RunAgentTurnUseCase,
    StreamAgentTurnUseCase,
)
from eduvia_ai.modules.agent.domain.models import AgentTurnInput, ToolSpec
from eduvia_ai.modules.agent.domain.policies import ScopePolicy
from eduvia_ai.modules.agent.domain.ports import ToolRegistryPort
from eduvia_ai.modules.agent.infrastructure.prompts import EduviaTeacherPromptBuilder
from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TeacherContextClaims,
    TokenUsage,
    ToolCall,
)
from eduvia_ai.shared.domain.ports import LLMProviderPort


class _StreamingStepLLM(LLMProviderPort):
    name = "stream-mock"

    def __init__(self) -> None:
        self.step = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        raise AssertionError("StreamAgentTurnUseCase must use stream(), not generate().")

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        current = self.step
        self.step += 1
        if current == 0:
            yield StreamChunk(
                delta_text="",
                tool_calls=[ToolCall(id="call-1", name="get_my_classrooms", arguments={})],
                provider="stream-mock",
                model="gemini-2.5-flash",
                finish_reason="tool_calls",
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                is_final=True,
            )
            return

        yield StreamChunk(delta_text="Hello ")
        yield StreamChunk(delta_text="Teacher!")
        yield StreamChunk(
            delta_text="",
            provider="stream-mock",
            model="gemini-2.5-flash",
            finish_reason="stop",
            usage=TokenUsage(input_tokens=20, output_tokens=4, total_tokens=24),
            is_final=True,
        )

    async def health_check(self) -> bool:
        return True


class _ConcurrentRegistry(ToolRegistryPort):
    def __init__(self) -> None:
        self.active = 0
        self.max_concurrent = 0

    async def list_read_tools(self, turn_input: AgentTurnInput) -> list[ToolSpec]:
        return [
            ToolSpec(name="get_my_classrooms", description="List", mode="read"),
            ToolSpec(name="get_my_lessons", description="Lessons", mode="read"),
        ]

    async def execute_read_tool(
        self,
        *,
        turn_input: AgentTurnInput,
        tool_name: str,
        arguments: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        self.active += 1
        self.max_concurrent = max(self.max_concurrent, self.active)
        await asyncio.sleep(0.02)
        self.active -= 1
        return {"executionId": f"exec-{tool_name}", "items": []}


async def test_stream_agent_turn_streams_tokens_live_after_tool_calls() -> None:
    now = int(time.time())
    turn_input = AgentTurnInput(
        conversation_id="conv-1",
        message="List my classrooms",
        raw_teacher_context_token="tok",
        teacher_context=TeacherContextClaims(
            teacher_id="teacher-1",
            org_id="org-1",
            conversation_id="conv-1",
            permissions_snapshot=["classrooms:read"],
            billing_tier="pro",
            iat=now,
            exp=now + 120,
        ),
    )

    run_uc = RunAgentTurnUseCase(
        llm_provider=_StreamingStepLLM(),
        prompt_builder=EduviaTeacherPromptBuilder(),
        scope_policy=ScopePolicy(),
        tool_registry=_ConcurrentRegistry(),
    )
    stream_uc = StreamAgentTurnUseCase(run_agent_turn=run_uc)

    events = [evt async for evt in stream_uc.execute(turn_input)]
    assert [e.event for e in events] == [
        "status",
        "status",
        "status",
        "tool",
        "status",
        "delta",
        "delta",
        "done",
    ]
    assert events[1].data["phase"] == "thinking"
    assert events[2].data["phase"] == "tool_running"
    assert events[4].data["phase"] == "synthesizing"
    assert events[5].data["text"] == "Hello "
    assert events[6].data["text"] == "Teacher!"
    done = events[7].data
    assert done["assistant_message"] == "Hello Teacher!"
    assert done["usage"]["total_tokens"] == 39
    assert done["provider"] == "stream-mock"
    assert len(done["citations"]) == 1
