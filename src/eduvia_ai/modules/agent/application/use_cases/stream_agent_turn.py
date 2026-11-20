from collections.abc import AsyncIterator

from eduvia_ai.modules.agent.application.use_cases.run_agent_turn import RunAgentTurnUseCase
from eduvia_ai.modules.agent.domain.models import AgentStreamEvent, AgentTurnInput


class StreamAgentTurnUseCase:
    """Streams an agent turn as Server-Sent Event domain records."""

    def __init__(self, *, run_agent_turn: RunAgentTurnUseCase) -> None:
        self._run_agent_turn = run_agent_turn

    async def execute(self, turn_input: AgentTurnInput) -> AsyncIterator[AgentStreamEvent]:
        yield AgentStreamEvent(
            event="status",
            data={"phase": "starting", "conversation_id": turn_input.conversation_id},
        )

        result = await self._run_agent_turn.execute(turn_input)

        for tool_summary in result.tool_executions_summary:
            yield AgentStreamEvent(
                event="tool",
                data=tool_summary.model_dump(),
            )

        text = result.assistant_message
        chunk_size = 64
        for idx in range(0, len(text), chunk_size):
            yield AgentStreamEvent(
                event="delta",
                data={"text": text[idx : idx + chunk_size]},
            )

        yield AgentStreamEvent(
            event="done",
            data={
                "conversation_id": result.conversation_id,
                "assistant_message": result.assistant_message,
                "citations": [c.model_dump() for c in result.citations],
                "proposals_created": [p.model_dump() for p in result.proposals_created],
                "tool_executions_summary": [
                    t.model_dump() for t in result.tool_executions_summary
                ],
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
