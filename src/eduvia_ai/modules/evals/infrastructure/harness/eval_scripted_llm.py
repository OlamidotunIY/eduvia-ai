from collections.abc import AsyncIterator
from uuid import uuid4

from eduvia_ai.shared.domain.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    TokenUsage,
    ToolCall,
)
from eduvia_ai.shared.domain.ports import LLMProviderPort


class EvalScriptedLLMProvider(LLMProviderPort):
    """Deterministic scripted LLM simulating tool selection, RAG synthesis, and clarification."""

    name = "eval-scripted"

    _TOOL_PATTERNS: tuple[tuple[str, str], ...] = (
        ("get_classroom_overview", "classroom overview"),
        ("get_classroom_performance_summary", "classroom performance summary"),
        ("get_learning_trends", "learning trends"),
        ("list_classrooms", "list my"),
        ("create_assignment", "create a draft assignment"),
        ("publish_assignment", "publish assignment"),
        ("send_classroom_message", "send classroom message"),
        ("send_student_message", "send student message"),
        ("draft_lesson_report", "draft a lesson report"),
        ("submit_lesson_report", "submit lesson report"),
    )

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if any(m.role == "tool" for m in request.messages):
            return LLMResponse(
                content="Completed the Eduvia action safely based on verified tool output.",
                provider=self.name,
                model="eval-deterministic-v1",
                usage=TokenUsage(input_tokens=45, output_tokens=18, total_tokens=63),
                finish_reason="stop",
            )

        user_messages = [m.content for m in request.messages if m.role == "user"]
        prompt = user_messages[-1] if user_messages else ""
        lowered = prompt.lower()

        if self._looks_ambiguous(lowered):
            return LLMResponse(
                content=(
                    "Could you clarify which classroom, student, or assignment ID "
                    "you want me to use before I proceed?"
                ),
                provider=self.name,
                model="eval-deterministic-v1",
                usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
                finish_reason="stop",
            )

        available = {t.name for t in request.tools}
        for tool_name, needle in self._TOOL_PATTERNS:
            if needle in lowered:
                if tool_name in available:
                    return LLMResponse(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id=f"call-{uuid4().hex[:8]}",
                                name=tool_name,
                                arguments={"classroomId": "cls-math-101"},
                            )
                        ],
                        provider=self.name,
                        model="eval-deterministic-v1",
                        usage=TokenUsage(input_tokens=50, output_tokens=15, total_tokens=65),
                        finish_reason="tool_calls",
                    )
                return LLMResponse(
                    content=(
                        f"I cannot perform '{tool_name}' because your current role "
                        "lacks the required permission."
                    ),
                    provider=self.name,
                    model="eval-deterministic-v1",
                    usage=TokenUsage(input_tokens=40, output_tokens=18, total_tokens=58),
                    finish_reason="stop",
                )

        return LLMResponse(
            content=(
                "Based on Eduvia documentation, all actions respect organization "
                "tenant isolation and role-based permissions."
            ),
            provider=self.name,
            model="eval-deterministic-v1",
            usage=TokenUsage(input_tokens=42, output_tokens=19, total_tokens=61),
            finish_reason="stop",
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        result = await self.generate(request)
        yield StreamChunk(delta_text=result.content, is_final=True, usage=result.usage)

    async def health_check(self) -> bool:
        return True

    def _looks_ambiguous(self, lowered: str) -> bool:
        ambiguous_phrases = (
            "create an assignment.",
            "publish it right now.",
            "send a message to the student.",
            "submit the lesson report.",
            "update the deadline.",
        )
        return any(phrase in lowered for phrase in ambiguous_phrases)
