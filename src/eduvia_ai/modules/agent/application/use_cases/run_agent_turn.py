import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from eduvia_ai.modules.agent.domain.models import (
    AgentContext,
    AgentTurnInput,
    AgentTurnResult,
    Citation,
    ToolExecutionSummary,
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
from eduvia_ai.shared.domain.models import (
    ChatMessage,
    LLMRequest,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from eduvia_ai.shared.domain.ports import LLMProviderPort
from eduvia_ai.shared.infrastructure.logging import get_logger

logger = get_logger("agent.run_turn")


@dataclass
class PreparedTurnState:
    context: AgentContext | None
    llm_tools: list[ToolDefinition]
    messages: list[ChatMessage]
    model_choice: str | None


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

    @property
    def llm_provider(self) -> LLMProviderPort:
        return self._llm

    @property
    def budget(self) -> TurnBudget:
        return self._budget

    def check_scope_or_refuse(self, turn_input: AgentTurnInput) -> AgentTurnResult | None:
        ctx = turn_input.teacher_context
        if turn_input.conversation_id != ctx.conversation_id:
            raise AuthorizationError("Conversation ID does not match delegated teacher context.")

        classification = self._intent_classifier.classify(turn_input.message)
        if classification.allowed:
            return None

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

    async def prepare_turn(self, turn_input: AgentTurnInput) -> PreparedTurnState:
        context = (
            await self._context_builder.build_context(turn_input)
            if self._context_builder is not None
            else None
        )
        tool_specs = (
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
        return PreparedTurnState(
            context=context,
            llm_tools=llm_tools,
            messages=messages,
            model_choice=model_choice,
        )

    def build_llm_request(
        self,
        *,
        prepared: PreparedTurnState,
        total_tokens_used: int,
    ) -> LLMRequest:
        remaining_tokens = max(
            128,
            self._budget.max_tokens_per_turn - total_tokens_used,
        )
        return LLMRequest(
            messages=prepared.messages,
            tools=prepared.llm_tools,
            max_output_tokens=min(2048, remaining_tokens),
            model=prepared.model_choice,
        )

    async def execute_tool_batch(
        self,
        *,
        turn_input: AgentTurnInput,
        tool_calls: list[ToolCall],
        messages: list[ChatMessage],
        seen_signatures: set[str],
        total_tool_calls: int,
        tool_summaries: list[ToolExecutionSummary],
        citations: list[Citation],
    ) -> tuple[int, bool, list[ToolExecutionSummary]]:
        """Execute a step's tool calls concurrently via asyncio.gather within budget."""
        if self._tool_registry is None:
            return total_tool_calls, False, []

        step_summaries: list[ToolExecutionSummary] = []
        pending_specs: list[tuple[int, ToolCall, str]] = []
        outputs: dict[int, tuple[dict[str, Any], ToolExecutionSummary, Citation | None]] = {}
        budget_exhausted = False

        for idx, call in enumerate(tool_calls):
            if total_tool_calls >= self._budget.max_tool_calls:
                budget_exhausted = True
                break

            signature = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
            if signature in seen_signatures:
                outputs[idx] = (
                    {
                        "status": "skipped",
                        "reason": "Duplicate tool invocation suppressed by loop breaker.",
                    },
                    ToolExecutionSummary(tool_name=call.name, status="duplicate_skipped"),
                    None,
                )
            else:
                seen_signatures.add(signature)
                total_tool_calls += 1
                pending_specs.append((idx, call, signature))

        async def _run_one(
            idx: int, call: ToolCall
        ) -> tuple[int, dict[str, Any], ToolExecutionSummary, Citation | None]:
            assert self._tool_registry is not None
            try:
                tool_result = await self._tool_registry.execute_read_tool(
                    turn_input=turn_input,
                    tool_name=call.name,
                    arguments=call.arguments,
                    idempotency_key=f"{turn_input.correlation_id or uuid4()}:{call.id}",
                )
                result_status = str(tool_result.get("status") or "succeeded")
                if result_status in ("invalid_arguments", "unavailable"):
                    return (
                        idx,
                        tool_result,
                        ToolExecutionSummary(tool_name=call.name, status=result_status),
                        None,
                    )

                execution_id = str(tool_result.get("executionId") or call.id)
                snippet = json.dumps(tool_result, default=str)[:240]
                return (
                    idx,
                    tool_result,
                    ToolExecutionSummary(
                        tool_name=call.name,
                        status="succeeded",
                        execution_id=execution_id,
                    ),
                    Citation(
                        document_id=execution_id,
                        title=f"tool:{call.name}",
                        source_uri=f"eduvia-tool://{call.name}",
                        excerpt=snippet,
                    ),
                )
            except AuthorizationError as exc:
                return (
                    idx,
                    {"status": "denied", "error": str(exc)},
                    ToolExecutionSummary(tool_name=call.name, status="denied"),
                    None,
                )
            except ExternalServiceError as exc:
                return (
                    idx,
                    {"status": "error", "code": exc.code, "error": str(exc)},
                    ToolExecutionSummary(tool_name=call.name, status="error"),
                    None,
                )

        if pending_specs:
            concurrent_results = await asyncio.gather(
                *[_run_one(idx, call) for idx, call, _sig in pending_specs]
            )
            for idx, payload, summary, citation in concurrent_results:
                outputs[idx] = (payload, summary, citation)

        for idx, call in enumerate(tool_calls):
            if idx not in outputs:
                continue
            payload, summary, citation = outputs[idx]
            step_summaries.append(summary)
            tool_summaries.append(summary)
            if citation is not None:
                citations.append(citation)

            serialized_payload = json.dumps(payload, default=str)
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

        return total_tool_calls, budget_exhausted, step_summaries

    def build_summary_update(
        self,
        *,
        context: AgentContext | None,
        latest_user_message: str,
        latest_assistant_message: str,
    ) -> str | None:
        if self._summarizer is None or context is None or not latest_assistant_message:
            return None
        return self._summarizer.summarize_if_needed(
            existing_summary=context.conversation_summary,
            messages=context.recent_messages,
            latest_user_message=latest_user_message,
            latest_assistant_message=latest_assistant_message,
        )

    async def execute(self, turn_input: AgentTurnInput) -> AgentTurnResult:
        refusal = self.check_scope_or_refuse(turn_input)
        if refusal is not None:
            return refusal

        prepared = await self.prepare_turn(turn_input)
        ctx = turn_input.teacher_context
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
            if time.perf_counter() - started_at >= self._budget.max_duration_seconds:
                last_finish_reason = "budget_timeout"
                break

            llm_response = await self._llm.generate(
                self.build_llm_request(
                    prepared=prepared,
                    total_tokens_used=total_usage.total_tokens,
                )
            )
            last_provider = llm_response.provider
            last_model = llm_response.model
            last_finish_reason = llm_response.finish_reason
            total_usage = _accumulate_usage(total_usage, llm_response.usage)

            if not llm_response.tool_calls or self._tool_registry is None:
                assistant_content = llm_response.content
                break

            prepared.messages.append(
                ChatMessage(
                    role="assistant",
                    content=llm_response.content,
                    tool_calls=llm_response.tool_calls,
                )
            )
            total_tool_calls, budget_exhausted, _ = await self.execute_tool_batch(
                turn_input=turn_input,
                tool_calls=llm_response.tool_calls,
                messages=prepared.messages,
                seen_signatures=seen_signatures,
                total_tool_calls=total_tool_calls,
                tool_summaries=tool_summaries,
                citations=citations,
            )
            if budget_exhausted:
                last_finish_reason = "tool_budget_exceeded"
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
        summary_update = self.build_summary_update(
            context=prepared.context,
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


def _accumulate_usage(current: TokenUsage, delta: TokenUsage | None) -> TokenUsage:
    if delta is None:
        return current
    return TokenUsage(
        input_tokens=current.input_tokens + delta.input_tokens,
        output_tokens=current.output_tokens + delta.output_tokens,
        total_tokens=current.total_tokens + delta.total_tokens,
        estimated_cost_usd=current.estimated_cost_usd + delta.estimated_cost_usd,
    )
