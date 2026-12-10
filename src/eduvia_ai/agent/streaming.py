import json
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessageChunk, ToolMessage

from eduvia_ai.agent.middleware.hitl import extract_interrupt_summaries
from eduvia_ai.agent.state import AgentStreamEvent, AgentTurnResult
from eduvia_ai.tools.formatter import describe_tool_batch, summarize_tool_outcome
from eduvia_ai.tools.schemas import ToolSpec


def _extract_chunk_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                val = block.get("text")
                if isinstance(val, str):
                    parts.append(val)
        return "".join(parts)
    return ""


async def stream_graph_events(
    *,
    graph: Any,
    graph_input: Any,
    config: dict[str, Any],
    conversation_id: str,
    specs_by_name: dict[str, ToolSpec] | None = None,
) -> AsyncIterator[AgentStreamEvent]:
    """Stream LangGraph message chunks, tool updates, and HITL interrupts as Eduvia SSE events."""
    yield AgentStreamEvent(
        event="status",
        data={
            "phase": "starting",
            "message": "Understanding your request…",
            "conversation_id": conversation_id,
        },
    )

    async for _namespace, mode, chunk in graph.astream(
        graph_input,
        config=config,
        stream_mode=["messages", "updates"],
        subgraphs=True,
    ):
        if mode == "messages":
            msg_chunk, _meta = chunk
            if isinstance(msg_chunk, AIMessageChunk):
                text = _extract_chunk_text(msg_chunk.content)
                if text:
                    yield AgentStreamEvent(event="delta", data={"text": text})
                if msg_chunk.tool_call_chunks:
                    names = [
                        str(tc.get("name"))
                        for tc in msg_chunk.tool_call_chunks
                        if isinstance(tc, dict) and tc.get("name")
                    ]
                    if names:
                        yield AgentStreamEvent(
                            event="status",
                            data={
                                "phase": "tool_running",
                                "message": describe_tool_batch(names),
                                "tools": names,
                            },
                        )
            elif isinstance(msg_chunk, ToolMessage):
                tool_name = str(msg_chunk.name or "tool")
                raw_content = (
                    msg_chunk.content
                    if isinstance(msg_chunk.content, str)
                    else json.dumps(msg_chunk.content, default=str)
                )
                try:
                    parsed = json.loads(raw_content)
                    payload = parsed if isinstance(parsed, dict) else {"data": parsed}
                except json.JSONDecodeError:
                    payload = {"data": raw_content}
                status = str(
                    payload.get("status")
                    or ("error" if getattr(msg_chunk, "status", None) == "error" else "succeeded")
                )
                exec_id = str(payload.get("executionId") or msg_chunk.tool_call_id or "")
                yield AgentStreamEvent(
                    event="tool",
                    data={
                        "tool_name": tool_name,
                        "status": status,
                        "execution_id": exec_id,
                        "summary": summarize_tool_outcome(tool_name, status, payload),
                    },
                )

        elif mode == "updates" and isinstance(chunk, dict):
            if "__interrupt__" in chunk:
                interrupts = extract_interrupt_summaries(
                    chunk["__interrupt__"],
                    specs_by_name=specs_by_name,
                )
                for item in interrupts:
                    yield AgentStreamEvent(event="interrupt", data=item.model_dump())

            for node_update in chunk.values():
                if not isinstance(node_update, dict):
                    continue
                for summary in node_update.get("tool_summaries") or []:
                    yield AgentStreamEvent(event="tool", data=dict(summary))
                for action in node_update.get("ui_actions") or []:
                    yield AgentStreamEvent(event="ui_action", data=dict(action))


def build_done_event(result: AgentTurnResult) -> AgentStreamEvent:
    return AgentStreamEvent(
        event="done",
        data={
            "conversation_id": result.conversation_id,
            "assistant_message": result.assistant_message,
            "citations": [c.model_dump() for c in result.citations],
            "tool_executions_summary": [t.model_dump() for t in result.tool_executions_summary],
            "interrupts": [i.model_dump() for i in result.interrupts],
            "interrupted": result.interrupted,
            "usage": {
                **result.usage.model_dump(),
                "latency_ms": result.latency_ms,
            },
            "provider": result.provider,
            "model": result.model,
            "finish_reason": result.finish_reason,
            "out_of_scope": result.out_of_scope,
            "summary_update": result.summary_update,
            "correlation_id": result.correlation_id,
        },
    )
