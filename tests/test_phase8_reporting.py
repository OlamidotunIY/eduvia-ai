import time
from collections.abc import AsyncIterator
from typing import Any

from eduvia_ai.modules.agent.application.use_cases import RunAgentTurnUseCase
from eduvia_ai.modules.agent.domain.models import (
    AgentTurnInput,
    IntentClassification,
    TurnBudget,
)
from eduvia_ai.modules.agent.domain.policies import (
    ArgumentSanitizer,
    PromptDifficultyEvaluator,
    ScopePolicy,
)
from eduvia_ai.modules.agent.infrastructure.prompts import EduviaTeacherPromptBuilder
from eduvia_ai.modules.agent.infrastructure.tools import BackendToolRegistry
from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TeacherContextClaims,
    TokenUsage,
    ToolCall,
)
from eduvia_ai.shared.domain.ports import EduviaBackendPort, LLMProviderPort


class _ReportingBackendMock(EduviaBackendPort):
    def __init__(self) -> None:
        self.read_calls: list[str] = []
        self.proposed_calls: list[str] = []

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
            "tools": [
                {
                    "name": "get_classroom_performance_summary",
                    "description": "Get classroom stats",
                    "mode": "read",
                    "parametersSchema": {
                        "type": "object",
                        "properties": {"classroomId": {"type": "string"}},
                        "required": ["classroomId"],
                    },
                },
                {
                    "name": "draft_lesson_report",
                    "description": "Draft private AI lesson report",
                    "mode": "read",
                    "parametersSchema": {
                        "type": "object",
                        "properties": {
                            "lessonId": {"type": "string"},
                            "aiGeneratedSummary": {"type": "string"},
                        },
                        "required": ["lessonId", "aiGeneratedSummary"],
                    },
                },
                {
                    "name": "submit_lesson_report",
                    "description": "Submit reviewed report",
                    "mode": "write",
                    "riskLevel": "high",
                    "alwaysRequireApproval": True,
                    "parametersSchema": {
                        "type": "object",
                        "properties": {"reportId": {"type": "string"}},
                        "required": ["reportId"],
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
        self.read_calls.append(tool_name)
        return {
            "executionId": f"exec-{tool_name}",
            "averageScorePercent": 84.0,
            "parentCanView": False,
            "missingDataNotes": ["1 completed lesson missing report."],
        }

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
        self.proposed_calls.append(tool_name)
        return {
            "proposal": {
                "id": "prop-rep-submit-1",
                "toolName": tool_name,
                "humanSummary": human_summary,
                "status": "pending_approval",
                "riskLevel": "high",
                "expiresAt": "2026-11-21T23:30:00Z",
            },
            "autoExecuted": False,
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


class _ReportingLLM(LLMProviderPort):
    name = "reporting-mock"

    def __init__(self) -> None:
        self.step = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        step = self.step
        self.step += 1
        if step == 0:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c-1",
                        name="get_classroom_performance_summary",
                        arguments={"classroomId": "cls-1"},
                    ),
                    ToolCall(
                        id="c-2",
                        name="draft_lesson_report",
                        arguments={
                            "lessonId": "les-1",
                            "aiGeneratedSummary": "Recorded average score is 84.0%.",
                        },
                    ),
                ],
                provider="reporting-mock",
                model="gemini-4-hydrogen",
                usage=TokenUsage(input_tokens=20, output_tokens=15, total_tokens=35),
            )
        if step == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c-3",
                        name="submit_lesson_report",
                        arguments={"reportId": "rep-1"},
                    )
                ],
                provider="reporting-mock",
                model="gemini-4-hydrogen",
                usage=TokenUsage(input_tokens=25, output_tokens=10, total_tokens=35),
            )
        return LLMResponse(
            content=(
                "Average score is 84.0% (1 completed lesson is missing a report). "
                "A draft was created privately and a submission proposal awaits your approval."
            ),
            provider="reporting-mock",
            model="gemini-4-hydrogen",
            usage=TokenUsage(input_tokens=20, output_tokens=20, total_tokens=40),
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(delta_text="ok", is_final=True)

    async def health_check(self) -> bool:
        return True


async def test_phase8_reporting_eval_and_proposal_before_submission() -> None:
    evaluator = PromptDifficultyEvaluator()
    eval_res = evaluator.evaluate(
        message="Draft and submit a lesson report using classroom performance trends.",
        classification=IntentClassification(allowed=True, category="eduvia_workspace"),
    )
    assert eval_res.attach_tools is True

    builder = EduviaTeacherPromptBuilder()
    now = int(time.time())
    turn_input = AgentTurnInput(
        conversation_id="conv-p8",
        message="Analyze classroom cls-1 performance trends, draft and submit report rep-1",
        raw_teacher_context_token="ctx-token",
        correlation_id="corr-p8",
        teacher_context=TeacherContextClaims(
            teacher_id="teacher-1",
            org_id="org-1",
            conversation_id="conv-p8",
            correlation_id="corr-p8",
            permissions_snapshot=["ai:assistant:use", "progress:read", "reports:submit"],
            billing_tier="pro",
            iat=now,
            exp=now + 120,
        ),
    )
    sys_messages = builder.build_messages(turn_input)
    assert "parentCanView=false" in sys_messages[0].content

    backend = _ReportingBackendMock()
    registry = BackendToolRegistry(
        backend_port=backend,
        argument_sanitizer=ArgumentSanitizer(),
        read_only=False,
    )
    use_case = RunAgentTurnUseCase(
        llm_provider=_ReportingLLM(),
        prompt_builder=builder,
        scope_policy=ScopePolicy(),
        tool_registry=registry,
        default_budget=TurnBudget(max_steps=5, max_tool_calls=6),
    )

    result = await use_case.execute(turn_input)

    assert backend.read_calls == [
        "get_classroom_performance_summary",
        "draft_lesson_report",
    ]
    assert backend.proposed_calls == ["submit_lesson_report"]
    assert len(result.proposals_created) == 1
    assert result.proposals_created[0].tool_name == "submit_lesson_report"
    assert result.proposals_created[0].status == "pending_approval"
