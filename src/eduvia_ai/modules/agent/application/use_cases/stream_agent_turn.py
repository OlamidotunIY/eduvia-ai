import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from eduvia_ai.modules.agent.application.use_cases.run_agent_turn import (
    RunAgentTurnUseCase,
    _accumulate_usage,
)
from eduvia_ai.modules.agent.domain.models import (
    AgentStreamEvent,
    AgentTurnInput,
    Citation,
    ProposalSummary,
    ToolExecutionSummary,
)
from eduvia_ai.shared.domain.models import ChatMessage, ModelTierLevel, TokenUsage, ToolCall


_TOOL_STATUS_LABELS: dict[str, str] = {
    "search_knowledge_base": "Searching Eduvia knowledge base…",
    "get_my_classrooms": "Checking your classrooms…",
    "list_classrooms": "Checking your classrooms…",
    "get_classroom": "Inspecting classroom details…",
    "get_my_lessons": "Checking your lesson schedule…",
    "list_lessons": "Checking lesson schedule…",
    "get_lesson": "Inspecting lesson details…",
    "get_board": "Inspecting the learning board…",
    "solve_board_math": "Solving math on the learning board…",
    "plot_board_graph": "Plotting graph on the learning board…",
    "search_questions": "Searching question bank…",
    "get_student_progress": "Reviewing student progress…",
    "list_lesson_reports": "Reviewing lesson reports…",
}


def _describe_tool_batch(tool_calls: list[ToolCall]) -> str:
    if not tool_calls:
        return "Running workspace tools…"
    first = tool_calls[0].name
    if first in _TOOL_STATUS_LABELS:
        return _TOOL_STATUS_LABELS[first]
    readable = first.replace("_", " ").strip()
    return f"Running {readable}…"


class StreamAgentTurnUseCase:
    """Streams an agent turn token-by-token with concurrent tool-step events."""

    def __init__(self, *, run_agent_turn: RunAgentTurnUseCase) -> None:
        self._agent = run_agent_turn

    async def execute(self, turn_input: AgentTurnInput) -> AsyncIterator[AgentStreamEvent]:
        yield AgentStreamEvent(
            event="status",
            data={
                "phase": "starting",
                "message": "Understanding your request…",
                "conversation_id": turn_input.conversation_id,
            },
        )

        early = self._agent.check_pre_flight(turn_input)
        if early is not None:
            yield AgentStreamEvent(event="delta", data={"text": early.assistant_message})
            yield AgentStreamEvent(
                event="done",
                data={
                    "conversation_id": early.conversation_id,
                    "assistant_message": early.assistant_message,
                    "citations": [],
                    "proposals_created": [],
                    "tool_executions_summary": [],
                    "usage": {**early.usage.model_dump(), "latency_ms": 0},
                    "provider": early.provider,
                    "model": early.model,
                    "finish_reason": early.finish_reason,
                    "out_of_scope": early.out_of_scope,
                    "summary_update": None,
                    "correlation_id": early.correlation_id,
                },
            )
            return

        prepared = await self._agent.prepare_turn(turn_input)
        started_at = time.perf_counter()
        budget = self._agent.budget
        total_usage = TokenUsage()
        total_tool_calls = 0
        seen_signatures: set[str] = set()
        tool_summaries: list[ToolExecutionSummary] = []
        citations: list[Citation] = list(prepared.rag_citations)
        proposals_created: list[ProposalSummary] = []
        active_tier: ModelTierLevel = prepared.evaluation.tier
        last_provider: str | None = None
        last_model: str | None = None
        last_finish_reason = "stop"
        assistant_content = ""

        for step_index in range(budget.max_steps):
            if time.perf_counter() - started_at >= budget.max_duration_seconds:
                last_finish_reason = "budget_timeout"
                break

            yield AgentStreamEvent(
                event="status",
                data={
                    "phase": "thinking" if step_index == 0 else "synthesizing",
                    "message": (
                        "Thinking…" if step_index == 0 else "Synthesizing response…"
                    ),
                },
            )

            step_text_parts: list[str] = []
            step_tool_calls: list[ToolCall] = []

            async for chunk in self._agent.llm_provider.stream(
                self._agent.build_llm_request(
                    prepared=prepared,
                    total_tokens_used=total_usage.total_tokens,
                    tier_override=active_tier,
                )
            ):
                if chunk.delta_text:
                    step_text_parts.append(chunk.delta_text)
                    yield AgentStreamEvent(event="delta", data={"text": chunk.delta_text})
                if chunk.is_final:
                    step_tool_calls = list(chunk.tool_calls)
                    total_usage = _accumulate_usage(total_usage, chunk.usage)
                    if chunk.provider:
                        last_provider = chunk.provider
                    if chunk.model:
                        last_model = chunk.model
                    if chunk.finish_reason:
                        last_finish_reason = chunk.finish_reason

            step_text = "".join(step_text_parts)
            if not step_tool_calls:
                assistant_content = step_text
                break

            yield AgentStreamEvent(
                event="status",
                data={
                    "phase": "tool_running",
                    "message": _describe_tool_batch(step_tool_calls),
                    "tools": [tc.name for tc in step_tool_calls],
                },
            )

            prepared.messages.append(
                ChatMessage(
                    role="assistant",
                    content=step_text,
                    tool_calls=step_tool_calls,
                )
            )
            prev_proposal_count = len(proposals_created)
            tool_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            async def _on_tool_event(evt_payload: dict[str, Any]) -> None:
                await tool_queue.put(evt_payload)

            async def _run_batch() -> tuple[int, bool, list]:
                try:
                    return await self._agent.execute_tool_batch(
                        turn_input=turn_input,
                        tool_calls=step_tool_calls,
                        messages=prepared.messages,
                        seen_signatures=seen_signatures,
                        total_tool_calls=total_tool_calls,
                        tool_summaries=tool_summaries,
                        citations=citations,
                        proposals_created=proposals_created,
                        tool_modes=prepared.tool_modes,
                        on_tool_event=_on_tool_event,
                    )
                finally:
                    await tool_queue.put(None)

            batch_task = asyncio.create_task(_run_batch())
            emitted_live = False
            while True:
                evt_payload = await tool_queue.get()
                if evt_payload is None:
                    break
                emitted_live = True
                yield AgentStreamEvent(event="tool", data=evt_payload)

            total_tool_calls, budget_exhausted, step_summaries = await batch_task
            for summary in step_summaries:
                if not emitted_live:
                    yield AgentStreamEvent(event="tool", data=summary.model_dump())
                ui_action = self._build_ui_action(summary=summary, turn_input=turn_input)
                if ui_action is not None:
                    yield AgentStreamEvent(event="ui_action", data=ui_action)
            for proposal in proposals_created[prev_proposal_count:]:
                yield AgentStreamEvent(event="proposal", data=proposal.model_dump())

            active_tier = self._agent.next_escalated_tier(
                current_tier=active_tier,
                step_summaries=step_summaries,
                max_allowed_tier=prepared.max_allowed_tier,
            )

            if budget_exhausted:
                last_finish_reason = "tool_budget_exceeded"
                assistant_content = (
                    step_text
                    or "I reached the maximum number of workspace lookups allowed for this turn."
                )
                if not step_text:
                    yield AgentStreamEvent(event="delta", data={"text": assistant_content})
                break
        else:
            last_finish_reason = "max_steps_reached"
            if not assistant_content:
                assistant_content = (
                    "I reached the maximum reasoning steps allowed for this request. "
                    "Please narrow down your question and try again."
                )
                yield AgentStreamEvent(event="delta", data={"text": assistant_content})

        latency_ms = int((time.perf_counter() - started_at) * 1000)
        summary_update = self._agent.build_summary_update(
            context=prepared.context,
            latest_user_message=turn_input.message,
            latest_assistant_message=assistant_content,
        )

        yield AgentStreamEvent(
            event="done",
            data={
                "conversation_id": turn_input.conversation_id,
                "assistant_message": assistant_content,
                "citations": [c.model_dump() for c in citations],
                "proposals_created": [p.model_dump() for p in proposals_created],
                "tool_executions_summary": [t.model_dump() for t in tool_summaries],
                "usage": {
                    **total_usage.model_dump(),
                    "latency_ms": latency_ms,
                },
                "provider": last_provider,
                "model": last_model,
                "finish_reason": last_finish_reason,
                "out_of_scope": False,
                "summary_update": summary_update,
                "correlation_id": turn_input.correlation_id
                or turn_input.teacher_context.correlation_id,
            },
        )

    def _build_ui_action(
        self,
        *,
        summary: ToolExecutionSummary,
        turn_input: AgentTurnInput,
    ) -> dict[str, object] | None:
        if summary.status != "completed":
            return None
        ui_context = turn_input.metadata.get("uiContext")
        if not isinstance(ui_context, dict):
            return None
        active = ui_context.get("activeEntityIds") or {}
        if not isinstance(active, dict):
            return None
        board_id = active.get("boardId")
        if summary.tool_name in ("solve_board_math", "plot_board_graph") and board_id:
            return {
                "actionType": "board_object_upsert",
                "boardId": board_id,
                "toolName": summary.tool_name,
            }
        return None
