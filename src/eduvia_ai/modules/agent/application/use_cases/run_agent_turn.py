from eduvia_ai.modules.agent.domain.models import (
    AgentTurnInput,
    AgentTurnResult,
    TurnBudget,
)
from eduvia_ai.modules.agent.domain.policies import ScopePolicy
from eduvia_ai.modules.agent.domain.ports import SystemPromptBuilderPort
from eduvia_ai.shared.domain.errors import AuthorizationError
from eduvia_ai.shared.domain.models import ChatMessage, LLMRequest
from eduvia_ai.shared.domain.ports import LLMProviderPort
from eduvia_ai.shared.infrastructure.logging import get_logger

logger = get_logger("agent.run_turn")


class RunAgentTurnUseCase:
    """Application use case executing one bounded Teacher AI Agent turn."""

    def __init__(
        self,
        *,
        llm_provider: LLMProviderPort,
        prompt_builder: SystemPromptBuilderPort,
        scope_policy: ScopePolicy,
        default_budget: TurnBudget | None = None,
    ) -> None:
        self._llm = llm_provider
        self._prompt_builder = prompt_builder
        self._scope_policy = scope_policy
        self._budget = default_budget or TurnBudget()

    async def execute(self, turn_input: AgentTurnInput) -> AgentTurnResult:
        ctx = turn_input.teacher_context
        if turn_input.conversation_id != ctx.conversation_id:
            raise AuthorizationError("Conversation ID does not match delegated teacher context.")

        if not self._scope_policy.is_in_scope(turn_input.message):
            logger.info(
                "agent_turn_scope_declined",
                org_id=ctx.org_id,
                teacher_id=ctx.teacher_id,
                conversation_id=ctx.conversation_id,
            )
            return AgentTurnResult(
                conversation_id=turn_input.conversation_id,
                assistant_message=self._scope_policy.refusal_message,
                out_of_scope=True,
                finish_reason="scope_declined",
                correlation_id=turn_input.correlation_id or ctx.correlation_id,
            )

        messages = [
            *self._prompt_builder.build_messages(turn_input),
            ChatMessage(role="user", content=turn_input.message),
        ]

        llm_request = LLMRequest(
            messages=messages,
            max_output_tokens=min(2048, self._budget.max_tokens_per_turn),
            model=turn_input.model_override,
        )
        llm_response = await self._llm.generate(llm_request)

        logger.info(
            "agent_turn_completed",
            org_id=ctx.org_id,
            teacher_id=ctx.teacher_id,
            conversation_id=ctx.conversation_id,
            provider=llm_response.provider,
            model=llm_response.model,
            total_tokens=llm_response.usage.total_tokens,
            latency_ms=llm_response.latency_ms,
        )

        return AgentTurnResult(
            conversation_id=turn_input.conversation_id,
            assistant_message=llm_response.content,
            provider=llm_response.provider,
            model=llm_response.model,
            finish_reason=llm_response.finish_reason,
            usage=llm_response.usage,
            latency_ms=llm_response.latency_ms,
            correlation_id=turn_input.correlation_id or ctx.correlation_id,
        )
