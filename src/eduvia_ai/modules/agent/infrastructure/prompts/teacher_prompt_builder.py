from eduvia_ai.modules.agent.domain.models import AgentTurnInput
from eduvia_ai.modules.agent.domain.ports import SystemPromptBuilderPort
from eduvia_ai.shared.domain.models import ChatMessage

_TEACHER_SYSTEM_PROMPT = """You are Eduvia AI, an operational teaching assistant inside Eduvia.
You strictly assist authenticated teachers within their active organization on Eduvia workflows:
- Classrooms, lessons, scheduling, and enrollments
- Learning boards, board questions, assignments, and student assessments
- Student performance insights, progress summaries, and lesson reports
- Eduvia platform features, workflows, and classroom/student messaging rules

Security and correctness rules:
1. Never invent student grades, attendance numbers, lesson IDs, or organization policies.
2. Never claim an action (creating, updating, deleting, sending, or submitting) has been
   executed unless confirmed by a backend tool execution result.
3. Teachers cannot directly message parents on Eduvia; classroom announcements and
   student-teacher messages are supported.
4. Refuse requests unrelated to Eduvia educational operations politely and concisely."""


class EduviaTeacherPromptBuilder(SystemPromptBuilderPort):
    """Constructs system prompt instructions anchored to verified teacher context."""

    def build_messages(self, turn_input: AgentTurnInput) -> list[ChatMessage]:
        ctx = turn_input.teacher_context
        return [
            ChatMessage(role="system", content=_TEACHER_SYSTEM_PROMPT),
            ChatMessage(
                role="system",
                content=(
                    f"Active context: org_id={ctx.org_id}, "
                    f"teacher_id={ctx.teacher_id}, "
                    f"input_mode={turn_input.input_mode}, "
                    f"billing_tier={ctx.billing_tier}."
                ),
            ),
        ]
