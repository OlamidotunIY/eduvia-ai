import json
import time
from uuid import uuid4

from eduvia_ai.modules.agent.domain.models import (
    AgentTurnInput,
    AgentTurnResult,
    Citation,
    ToolExecutionSummary,
    ToolSpec,
    TurnBudget,
)
from eduvia_ai.modules.agent.domain.policies import IntentClassifier, ScopePolicy
from eduvia_ai.modules.agent.domain.ports import (
    ContextBuilderPort,
    ConversationSummarizerPort,
    SystemPromptBuilderPort,
    ToolRegistryPort,
)
from eduvia_ai.shared.domain.errors import AuthorizationError, ExternalServiceError
from eduvia_ai.shared.domain.models import ChatMessage, LLMRequest, TokenUsage
from eduvia_ai.shared.domain.ports import LLMProviderPort
from eduvia_ai.shared.infrastructure.logging import get_logger

logger = get_logger("agent.run_turn")


class RunAgentTurnUseCase:
    """Application use case executing a bounded Read-Only Teacher AI Agent turn."""

    def __init__(
        self,
        *,
        llm_provider: LLMProviderPort,
        prompt_builder: SystemPromptBuilderPort,
        scope_policy: ScopePolicy,
        intent_classifier: IntentClassifier | None = None,
        context_builder: ContextBuilderPort | None = None,
        tool_registry: ToolRegistryPort | None = None,
        summarizer: ConversationSummarizerPort | None = None,
        default_budget: TurnBudget | None = None,
    ) -> None:
        self._llm = llm_provider
        self._prompt_builder = prompt_builder
        self._scope_policy = scope_policy
        self._intent_classifier = intent_classifier or IntentClassifier(scope_policy)
        self._context_builder = context_builder
        self._tool_registry = tool_registry
        self._summarizer = summarizer
        self._budget = default_budget or TurnBudget()

    async def execute(self, turn_input: AgentTurnInput) -> AgentTurnResult:
        ctx = turn_input.teacher_context
        if turn_input.conversation_id != ctx.conversation_id:
            raise AuthorizationError("Conversation ID does not match delegated teacher context.")

        classification = self._intent_classifier.classify(turn_input.message)
        if not classification.allowed:
            logger.info(
                "agent_turn_scope_declined",
                category=classification.category,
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

        context = (
            await self._context_builder.build_context(turn_input)
            if self._context_builder is not None
            else None
        )
        tool_specs: list[ToolSpec] = (
            await self._tool_registry.list_read_tools(turn_input)
            if self._tool_registry is not None
            else []
        )
        llm_tools = [spec.to_llm_definition() for spec in tool_specs if spec.mode == "read"]

        messages: list[ChatMessage] = [
            *self._prompt_builder.build_messages(turn_input, context=context),
            ChatMessage(role="user", content=turn_input.message),
        ]

        model_choice = turn_input.model_override or (
            context.preferred_model if context is not None else None
        )

        started_at = time.perf_counter()
        total_usage = TokenUsage()
        total_tool_calls = 0
        seen_signatures: set[str] = set()
        tool_summaries: list[ToolExecutionSummary] = []
        citations: list[Citation] = []
        last_provider: str | None = None
        last_model: str | None = None
        last_finish_reason = "stop"
        assistant_content = ""

        for _step in range(self._budget.max_steps):
            elapsed = time.perf_counter() - started_at
            if elapsed >= self._budget.max_duration_seconds:
                last_finish_reason = "budget_timeout"
                break

            remaining_tokens = max(
                128,
                self._budget.max_tokens_per_turn - total_usage.total_tokens,
            )
            llm_response = await self._llm.generate(
                LLMRequest(
                    messages=messages,
                    tools=llm_tools,
                    max_output_tokens=min(2048, remaining_tokens),
                    model=model_choice,
                )
            )
            last_provider = llm_response.provider
            last_model = llm_response.model
            last_finish_reason = llm_response.finish_reason
            total_usage = TokenUsage(
                input_tokens=total_usage.input_tokens + llm_response.usage.input_tokens,
                output_tokens=total_usage.output_tokens + llm_response.usage.output_tokens,
                total_tokens=total_usage.total_tokens + llm_response.usage.total_tokens,
                estimated_cost_usd=(
                    total_usage.estimated_cost_usd + llm_response.usage.estimated_cost_usd
                ),
            )

            if not llm_response.tool_calls:
                assistant_content = llm_response.content
                break

            if self._tool_registry is None:
                assistant_content = llm_response.content
                break

            messages.append(
                ChatMessage(
                    role="assistant",
                    content=llm_response.content,
                    tool_calls=llm_response.tool_calls,
                )
            )

            budget_exhausted = False
            for call in llm_response.tool_calls:
                if total_tool_calls >= self._budget.max_tool_calls:
                    last_finish_reason = "tool_budget_exceeded"
                    budget_exhausted = True
                    break

                signature = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
                if signature in seen_signatures:
                    tool_result: dict[str, object] = {
                        "status": "skipped",
                        "reason": "Duplicate tool invocation suppressed by loop breaker.",
                    }
                    tool_summaries.append(
                        ToolExecutionSummary(tool_name=call.name, status="duplicate_skipped")
                    )
                else:
                    seen_signatures.add(signature)
                    total_tool_calls += 1
                    try:
                        tool_result = await self._tool_registry.execute_read_tool(
                            turn_input=turn_input,
                            tool_name=call.name,
                            arguments=call.arguments,
                            idempotency_key=f"{turn_input.correlation_id or uuid4()}:{call.id}",
                        )
                        execution_id = str(tool_result.get("executionId") or call.id)
                        tool_summaries.append(
                            ToolExecutionSummary(
                                tool_name=call.name,
                                status="succeeded",
                                execution_id=execution_id,
                            )
                        )
                        snippet = json.dumps(tool_result, default=str)[:240]
                        citations.append(
                            Citation(
                                document_id=execution_id,
                                title=f"tool:{call.name}",
                                source_uri=f"eduvia-tool://{call.name}",
                                excerpt=snippet,
                            )
                        )
                    except AuthorizationError as exc:
                        tool_result = {"status": "denied", "error": str(exc)}
                        tool_summaries.append(
                            ToolExecutionSummary(tool_name=call.name, status="denied")
                        )
                    except ExternalServiceError as exc:
                        tool_result = {
                            "status": "error",
                            "code": exc.code,
                            "error": str(exc),
                        }
                        tool_summaries.append(
                            ToolExecutionSummary(tool_name=call.name, status="error")
                        )

                serialized_payload = json.dumps(tool_result, default=str)
                if len(serialized_payload) > 6000:
                    serialized_payload = json.dumps(
                        {
                            "truncated": True,
                            "preview": serialized_payload[:5800],
                        }
                    )

                messages.append(
                    ChatMessage(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.id,
                        content=serialized_payload,
                    )
                )

            if budget_exhausted:
                assistant_content = (
                    llm_response.content
                    or "I reached the maximum number of workspace lookups allowed for this turn."
                )
                break
        else:
            last_finish_reason = "max_steps_reached"
            if not assistant_content:
                assistant_content = (
                    "I reached the maximum reasoning steps allowed for this request. "
                    "Please narrow down your question and try again."
                )

        latency_ms = int((time.perf_counter() - started_at) * 1000)
        summary_update: str | None = None
        if self._summarizer is not None and context is not None and assistant_content:
            summary_update = self._summarizer.summarize_if_needed(
                existing_summary=context.conversation_summary,
                messages=context.recent_messages,
                latest_user_message=turn_input.message,
                latest_assistant_message=assistant_content,
            )

        logger.info(
            "agent_turn_completed",
            org_id=ctx.org_id,
            teacher_id=ctx.teacher_id,
            conversation_id=ctx.conversation_id,
            provider=last_provider,
            model=last_model,
            total_tokens=total_usage.total_tokens,
            tool_calls=total_tool_calls,
            latency_ms=latency_ms,
        )

        return AgentTurnResult(
            conversation_id=turn_input.conversation_id,
            assistant_message=assistant_content,
            citations=citations,
            tool_executions_summary=tool_summaries,
            provider=last_provider,
            model=last_model,
            finish_reason=last_finish_reason,
            usage=total_usage,
            latency_ms=latency_ms,
            summary_update=summary_update,
            correlation_id=turn_input.correlation_id or ctx.correlation_id,
        )
