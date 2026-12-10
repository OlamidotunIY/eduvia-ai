from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from eduvia_ai.agent.middleware.hitl import (
    build_hitl_resume_payload,
    extract_interrupt_summaries,
)
from eduvia_ai.agent.state import (
    AgentResumeInput,
    AgentStreamEvent,
    AgentTurnDependencies,
    AgentTurnInput,
    AgentTurnResult,
)
from eduvia_ai.agent.streaming import build_done_event, stream_graph_events
from eduvia_ai.core.errors import AuthorizationError
from eduvia_ai.core.logging import get_logger
from eduvia_ai.models.pricing import TokenUsage
from eduvia_ai.tools.backend_factory import parse_raw_tool_specs
from eduvia_ai.tools.schemas import Citation, ToolExecutionSummary

logger = get_logger("agent.runner")


def _thread_id(org_id: str, conversation_id: str) -> str:
    return f"{org_id}:{conversation_id}"


def _extract_last_ai_text(messages: list[Any]) -> str:
    """Return the latest non-empty AI text produced in the CURRENT turn only.

    Stops at the most recent HumanMessage so an interrupted or tool-only turn
    never leaks the previous turn's assistant reply.
    """
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, AIMessage):
            content = msg.content
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                parts = [
                    str(block.get("text", ""))
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                joined = "".join(parts).strip()
                if joined:
                    return joined
    return ""


class AgentRunner:
    """Unified entry point executing sync, streaming, and HITL resume turns on the LangGraph."""

    def __init__(self, *, graph: Any) -> None:
        self._graph = graph

    def _build_config(
        self,
        *,
        org_id: str,
        conversation_id: str,
        deps: AgentTurnDependencies,
    ) -> dict[str, Any]:
        return {
            "configurable": {
                "thread_id": _thread_id(org_id, conversation_id),
                "deps": deps,
            }
        }

    def _to_result(
        self,
        *,
        conversation_id: str,
        correlation_id: str | None,
        raw_state: dict[str, Any],
        raw_interrupts: Any = None,
        permitted_tools: list[dict[str, Any]] | None = None,
    ) -> AgentTurnResult:
        specs = {s.name: s for s in parse_raw_tool_specs(permitted_tools or [], include_write=True)}
        interrupts = extract_interrupt_summaries(raw_interrupts, specs_by_name=specs)
        interrupted = bool(interrupts)
        messages = list(raw_state.get("messages") or [])
        tool_summaries = [
            ToolExecutionSummary.model_validate(t)
            for t in (raw_state.get("tool_summaries") or [])
        ]
        assistant_text = _extract_last_ai_text(messages)
        if interrupted and not assistant_text:
            assistant_text = "Approval required before executing the requested Eduvia action."
        elif not interrupted and not assistant_text and tool_summaries:
            lines = [f"- {t.summary}" for t in tool_summaries if t.summary]
            assistant_text = (
                "Completed the requested action:\n" + "\n".join(lines)
                if lines
                else "Completed the requested action."
            )

        in_tokens = int(raw_state.get("input_tokens") or 0)
        out_tokens = int(raw_state.get("output_tokens") or 0)
        reasoning_tokens = int(raw_state.get("reasoning_tokens") or 0)
        context_tokens = int(raw_state.get("context_tokens") or (in_tokens + out_tokens))
        context_limit = int(raw_state.get("context_limit") or 128000)
        return AgentTurnResult(
            conversation_id=conversation_id,
            assistant_message=assistant_text,
            citations=[Citation.model_validate(c) for c in (raw_state.get("citations") or [])],
            tool_executions_summary=tool_summaries,
            interrupts=interrupts,
            interrupted=interrupted,
            usage=TokenUsage(
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                reasoning_tokens=reasoning_tokens,
                total_tokens=in_tokens + out_tokens,
                context_tokens=context_tokens,
                context_limit=context_limit,
                estimated_cost_usd=float(raw_state.get("estimated_cost_usd") or 0.0),
            ),
            provider=raw_state.get("provider"),
            model=raw_state.get("model"),
            finish_reason="interrupted"
            if interrupted
            else str(raw_state.get("finish_reason") or "stop"),
            out_of_scope=bool(raw_state.get("out_of_scope", False)),
            summary_update=raw_state.get("summary_update"),
            latency_ms=int(raw_state.get("latency_ms") or 0),
            correlation_id=correlation_id,
        )

    async def _read_snapshot_result(
        self,
        *,
        config: dict[str, Any],
        conversation_id: str,
        correlation_id: str | None,
        permitted_tools: list[dict[str, Any]] | None = None,
    ) -> AgentTurnResult:
        snapshot = await self._graph.aget_state(config, subgraphs=True)
        values = dict(snapshot.values or {}) if snapshot else {}
        interrupts: list[Any] = []
        if snapshot and snapshot.tasks:
            for task in snapshot.tasks:
                interrupts.extend(getattr(task, "interrupts", None) or [])
        return self._to_result(
            conversation_id=conversation_id,
            correlation_id=correlation_id,
            raw_state=values,
            raw_interrupts=interrupts,
            permitted_tools=permitted_tools,
        )

    async def run_turn(self, turn_input: AgentTurnInput) -> AgentTurnResult:
        deps = AgentTurnDependencies(
            teacher_context=turn_input.teacher_context,
            raw_teacher_context_token=turn_input.raw_teacher_context_token,
            correlation_id=turn_input.correlation_id or turn_input.teacher_context.correlation_id,
            max_allowed_tier=turn_input.max_allowed_tier,
            effort=turn_input.effort,
            preloaded_context=turn_input.preloaded_context,
            permitted_tools=turn_input.permitted_tools,
            contexts=turn_input.contexts,
            attachments=turn_input.attachments,
            metadata=turn_input.metadata,
        )
        config = self._build_config(
            org_id=turn_input.teacher_context.org_id,
            conversation_id=turn_input.conversation_id,
            deps=deps,
        )
        raw = await self._graph.ainvoke(
            {
                "conversation_id": turn_input.conversation_id,
                "user_message": turn_input.message,
                "input_mode": turn_input.input_mode,
            },
            config=config,
        )
        return self._to_result(
            conversation_id=turn_input.conversation_id,
            correlation_id=deps.correlation_id,
            raw_state=raw,
            raw_interrupts=raw.get("__interrupt__"),
            permitted_tools=turn_input.permitted_tools,
        )

    async def stream_turn(self, turn_input: AgentTurnInput) -> AsyncIterator[AgentStreamEvent]:
        deps = AgentTurnDependencies(
            teacher_context=turn_input.teacher_context,
            raw_teacher_context_token=turn_input.raw_teacher_context_token,
            correlation_id=turn_input.correlation_id or turn_input.teacher_context.correlation_id,
            max_allowed_tier=turn_input.max_allowed_tier,
            effort=turn_input.effort,
            preloaded_context=turn_input.preloaded_context,
            permitted_tools=turn_input.permitted_tools,
            contexts=turn_input.contexts,
            attachments=turn_input.attachments,
            metadata=turn_input.metadata,
        )
        config = self._build_config(
            org_id=turn_input.teacher_context.org_id,
            conversation_id=turn_input.conversation_id,
            deps=deps,
        )
        specs = {
            s.name: s
            for s in parse_raw_tool_specs(turn_input.permitted_tools or [], include_write=True)
        }
        async for evt in stream_graph_events(
            graph=self._graph,
            graph_input={
                "conversation_id": turn_input.conversation_id,
                "user_message": turn_input.message,
                "input_mode": turn_input.input_mode,
            },
            config=config,
            conversation_id=turn_input.conversation_id,
            specs_by_name=specs,
        ):
            yield evt

        result = await self._read_snapshot_result(
            config=config,
            conversation_id=turn_input.conversation_id,
            correlation_id=deps.correlation_id,
            permitted_tools=turn_input.permitted_tools,
        )
        yield build_done_event(result)

    async def resume_turn(self, resume_input: AgentResumeInput) -> AgentTurnResult:
        if resume_input.conversation_id != resume_input.teacher_context.conversation_id:
            raise AuthorizationError("Conversation ID does not match delegated teacher context.")

        deps = AgentTurnDependencies(
            teacher_context=resume_input.teacher_context,
            raw_teacher_context_token=resume_input.raw_teacher_context_token,
            correlation_id=resume_input.correlation_id
            or resume_input.teacher_context.correlation_id,
            max_allowed_tier=resume_input.max_allowed_tier,
            permitted_tools=resume_input.permitted_tools,
            metadata=resume_input.metadata,
        )
        config = self._build_config(
            org_id=resume_input.teacher_context.org_id,
            conversation_id=resume_input.conversation_id,
            deps=deps,
        )
        resume_payload = build_hitl_resume_payload(
            decision=resume_input.decision,
            edited_arguments=resume_input.edited_arguments,
            feedback=resume_input.feedback,
        )
        raw = await self._graph.ainvoke(Command(resume=resume_payload), config=config)
        return self._to_result(
            conversation_id=resume_input.conversation_id,
            correlation_id=deps.correlation_id,
            raw_state=raw,
            raw_interrupts=raw.get("__interrupt__"),
            permitted_tools=resume_input.permitted_tools,
        )

    async def stream_resume(
        self, resume_input: AgentResumeInput
    ) -> AsyncIterator[AgentStreamEvent]:
        if resume_input.conversation_id != resume_input.teacher_context.conversation_id:
            raise AuthorizationError("Conversation ID does not match delegated teacher context.")

        deps = AgentTurnDependencies(
            teacher_context=resume_input.teacher_context,
            raw_teacher_context_token=resume_input.raw_teacher_context_token,
            correlation_id=resume_input.correlation_id
            or resume_input.teacher_context.correlation_id,
            max_allowed_tier=resume_input.max_allowed_tier,
            permitted_tools=resume_input.permitted_tools,
            metadata=resume_input.metadata,
        )
        config = self._build_config(
            org_id=resume_input.teacher_context.org_id,
            conversation_id=resume_input.conversation_id,
            deps=deps,
        )
        resume_payload = build_hitl_resume_payload(
            decision=resume_input.decision,
            edited_arguments=resume_input.edited_arguments,
            feedback=resume_input.feedback,
        )
        specs = {
            s.name: s
            for s in parse_raw_tool_specs(resume_input.permitted_tools or [], include_write=True)
        }
        async for evt in stream_graph_events(
            graph=self._graph,
            graph_input=Command(resume=resume_payload),
            config=config,
            conversation_id=resume_input.conversation_id,
            specs_by_name=specs,
        ):
            yield evt

        result = await self._read_snapshot_result(
            config=config,
            conversation_id=resume_input.conversation_id,
            correlation_id=deps.correlation_id,
            permitted_tools=resume_input.permitted_tools,
        )
        yield build_done_event(result)
