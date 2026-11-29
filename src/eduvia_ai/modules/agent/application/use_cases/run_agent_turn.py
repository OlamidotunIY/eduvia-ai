import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from eduvia_ai.modules.agent.domain.models import (
    AgentContext,
    AgentTurnInput,
    AgentTurnResult,
    Citation,
    PromptEvaluation,
    ProposalSummary,
    ToolExecutionSummary,
    TurnBudget,
)
from eduvia_ai.modules.agent.domain.policies import (
    IntentClassifier,
    PromptDifficultyEvaluator,
    ScopePolicy,
)
from eduvia_ai.modules.agent.domain.ports import (
    ContextBuilderPort,
    ConversationSummarizerPort,
    SystemPromptBuilderPort,
    ToolRegistryPort,
)
from eduvia_ai.modules.knowledge.application.use_cases import (
    KnowledgeRetrievalOutput,
    RetrieveKnowledgeContextUseCase,
)
from eduvia_ai.shared.domain.errors import AuthorizationError, ExternalServiceError
from eduvia_ai.shared.domain.models import (
    ChatMessage,
    LLMRequest,
    ModelTierLevel,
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
    evaluation: PromptEvaluation
    max_allowed_tier: ModelTierLevel
    tool_modes: dict[str, str] = field(default_factory=dict)
    rag_citations: list[Citation] = field(default_factory=list)


class RunAgentTurnUseCase:
    """Application use case executing a bounded, tier-routed Teacher AI Agent turn."""

    def __init__(
        self,
        *,
        llm_provider: LLMProviderPort,
        prompt_builder: SystemPromptBuilderPort,
        scope_policy: ScopePolicy,
        intent_classifier: IntentClassifier | None = None,
        difficulty_evaluator: PromptDifficultyEvaluator | None = None,
        context_builder: ContextBuilderPort | None = None,
        tool_registry: ToolRegistryPort | None = None,
        summarizer: ConversationSummarizerPort | None = None,
        knowledge_retriever: RetrieveKnowledgeContextUseCase | None = None,
        default_budget: TurnBudget | None = None,
    ) -> None:
        self._llm = llm_provider
        self._prompt_builder = prompt_builder
        self._scope_policy = scope_policy
        self._intent_classifier = intent_classifier or IntentClassifier(scope_policy)
        self._difficulty_evaluator = difficulty_evaluator or PromptDifficultyEvaluator()
        self._context_builder = context_builder
        self._tool_registry = tool_registry
        self._summarizer = summarizer
        self._knowledge_retriever = knowledge_retriever
        self._budget = default_budget or TurnBudget()

    def set_knowledge_retriever(
        self,
        retriever: RetrieveKnowledgeContextUseCase | None,
    ) -> None:
        self._knowledge_retriever = retriever

    @property
    def llm_provider(self) -> LLMProviderPort:
        return self._llm

    @property
    def budget(self) -> TurnBudget:
        return self._budget

    def check_pre_flight(self, turn_input: AgentTurnInput) -> AgentTurnResult | None:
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

        early_eval = self._difficulty_evaluator.evaluate(
            message=turn_input.message,
            classification=classification,
            max_allowed_tier=turn_input.max_allowed_tier,
        )
        if early_eval.trivial_greeting:
            return AgentTurnResult(
                conversation_id=turn_input.conversation_id,
                assistant_message=self._difficulty_evaluator.trivial_greeting_reply,
                provider="eduvia-fastpath",
                model="heuristic-v1",
                finish_reason="trivial_fast_path",
                usage=TokenUsage(),
                correlation_id=turn_input.correlation_id or ctx.correlation_id,
            )

        return None

    async def prepare_turn(self, turn_input: AgentTurnInput) -> PreparedTurnState:
        async def _build_ctx() -> AgentContext | None:
            if self._context_builder is None:
                return None
            return await self._context_builder.build_context(turn_input)

        async def _list_tools() -> tuple[list[ToolDefinition], dict[str, str]]:
            if self._tool_registry is None:
                return [], {}
            specs = await self._tool_registry.list_permitted_tools(turn_input)
            return (
                [spec.to_llm_definition() for spec in specs],
                {spec.name: spec.mode for spec in specs},
            )

        async def _retrieve_rag() -> KnowledgeRetrievalOutput | None:
            if self._knowledge_retriever is None:
                return None
            try:
                return await self._knowledge_retriever.execute(
                    query=turn_input.message,
                    org_id=turn_input.teacher_context.org_id,
                    top_k=4,
                )
            except Exception as exc:
                logger.warning(
                    "knowledge_retrieval_failed",
                    org_id=turn_input.teacher_context.org_id,
                    error=str(exc),
                )
                return None

        context, (llm_tools, tool_modes), rag_output = await asyncio.gather(
            _build_ctx(),
            _list_tools(),
            _retrieve_rag(),
        )
        classification = self._intent_classifier.classify(turn_input.message)
        evaluation = self._difficulty_evaluator.evaluate(
            message=turn_input.message,
            classification=classification,
            history_count=len(context.recent_messages) if context is not None else 0,
            has_summary=bool(context and context.conversation_summary),
            max_allowed_tier=turn_input.max_allowed_tier,
        )

        messages: list[ChatMessage] = list(
            self._prompt_builder.build_messages(turn_input, context=context)
        )
        rag_citations: list[Citation] = []
        if rag_output is not None and rag_output.passages:
            messages.append(
                ChatMessage(
                    role="system",
                    content=rag_output.formatted_context,
                )
            )
            rag_citations = [
                Citation(
                    document_id=passage.document_id,
                    title=passage.title,
                    source_uri=passage.source_uri,
                    excerpt=passage.content[:240],
                )
                for passage in rag_output.passages
            ]

        last_recent = messages[-1] if messages else None
        if (
            last_recent is None
            or last_recent.role != "user"
            or last_recent.content.strip() != turn_input.message.strip()
        ):
            messages.append(ChatMessage(role="user", content=turn_input.message))
        return PreparedTurnState(
            context=context,
            llm_tools=llm_tools,
            messages=messages,
            evaluation=evaluation,
            max_allowed_tier=turn_input.max_allowed_tier,
            tool_modes=tool_modes,
            rag_citations=rag_citations,
        )

    def build_llm_request(
        self,
        *,
        prepared: PreparedTurnState,
        total_tokens_used: int,
        tier_override: ModelTierLevel | None = None,
    ) -> LLMRequest:
        remaining_tokens = max(
            128,
            self._budget.max_tokens_per_turn - total_tokens_used,
        )
        active_tier = tier_override or prepared.evaluation.tier
        tools = prepared.llm_tools if prepared.evaluation.attach_tools else []
        max_out = min(
            prepared.evaluation.max_output_tokens,
            remaining_tokens,
        )
        return LLMRequest(
            messages=prepared.messages,
            tools=tools,
            max_output_tokens=max_out,
            tier=active_tier,
            max_allowed_tier=prepared.max_allowed_tier,
            require_tools=bool(tools),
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
        proposals_created: list[ProposalSummary] | None = None,
        tool_modes: dict[str, str] | None = None,
        on_tool_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> tuple[int, bool, list[ToolExecutionSummary]]:
        """Execute read calls or propose write actions concurrently within turn budget."""
        if self._tool_registry is None:
            return total_tool_calls, False, []

        step_summaries: list[ToolExecutionSummary] = []
        pending_specs: list[tuple[int, ToolCall, str]] = []
        outputs: dict[
            int,
            tuple[
                dict[str, Any],
                ToolExecutionSummary,
                Citation | None,
                ProposalSummary | None,
            ],
        ] = {}
        budget_exhausted = False

        for idx, call in enumerate(tool_calls):
            if total_tool_calls >= self._budget.max_tool_calls:
                budget_exhausted = True
                break

            signature = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
            if signature in seen_signatures:
                dup_summary = ToolExecutionSummary(
                    tool_name=call.name,
                    status="duplicate_skipped",
                    execution_id=call.id,
                    summary=_summarize_tool_outcome(
                        call.name,
                        "duplicate_skipped",
                        {"reason": "Duplicate lookup suppressed by loop breaker."},
                    ),
                )
                outputs[idx] = (
                    {
                        "status": "skipped",
                        "reason": "Duplicate tool invocation suppressed by loop breaker.",
                    },
                    dup_summary,
                    None,
                    None,
                )
                if on_tool_event is not None:
                    await on_tool_event(dup_summary.model_dump())
            else:
                seen_signatures.add(signature)
                total_tool_calls += 1
                pending_specs.append((idx, call, signature))

        async def _emit_summary(item: ToolExecutionSummary) -> None:
            if on_tool_event is not None:
                await on_tool_event(item.model_dump())

        async def _run_one(
            idx: int, call: ToolCall
        ) -> tuple[
            int,
            dict[str, Any],
            ToolExecutionSummary,
            Citation | None,
            ProposalSummary | None,
        ]:
            assert self._tool_registry is not None
            mode = (tool_modes or {}).get(call.name, "read")
            idem_key = f"{turn_input.correlation_id or uuid4()}:{call.id}"
            try:
                if mode == "write":
                    human_summary = _build_proposal_human_summary(call.name, call.arguments)
                    proposal_result = await self._tool_registry.propose_write_action(
                        turn_input=turn_input,
                        tool_name=call.name,
                        arguments=call.arguments,
                        human_summary=human_summary,
                        idempotency_key=idem_key,
                    )
                    result_status = str(proposal_result.get("status") or "")
                    if result_status in ("invalid_arguments", "unavailable"):
                        summary_obj = ToolExecutionSummary(
                            tool_name=call.name,
                            status=result_status,
                            execution_id=call.id,
                            summary=_summarize_tool_outcome(
                                call.name,
                                result_status,
                                proposal_result,
                                human_summary,
                            ),
                        )
                        await _emit_summary(summary_obj)
                        return (idx, proposal_result, summary_obj, None, None)

                    proposal_data = proposal_result.get("proposal") or {}
                    proposal_id = str(
                        proposal_data.get("id") or proposal_result.get("proposalId") or ""
                    )
                    proposal_status = str(proposal_data.get("status") or "pending_approval")
                    auto_executed = bool(proposal_result.get("autoExecuted", False))
                    summary_model = ProposalSummary(
                        proposal_id=proposal_id,
                        tool_name=str(proposal_data.get("toolName") or call.name),
                        human_summary=str(
                            proposal_data.get("humanSummary") or human_summary
                        ),
                        status=proposal_status,
                        risk_level=(
                            str(proposal_data.get("riskLevel"))
                            if proposal_data.get("riskLevel") is not None
                            else None
                        ),
                        auto_executed=auto_executed,
                        expires_at=(
                            str(proposal_data.get("expiresAt"))
                            if proposal_data.get("expiresAt") is not None
                            else None
                        ),
                    )
                    outcome_status = "auto_executed" if auto_executed else "proposed"
                    summary_obj = ToolExecutionSummary(
                        tool_name=call.name,
                        status=outcome_status,
                        execution_id=proposal_id or call.id,
                        summary=_summarize_tool_outcome(
                            call.name,
                            outcome_status,
                            proposal_result,
                            summary_model.human_summary,
                        ),
                    )
                    await _emit_summary(summary_obj)
                    return (
                        idx,
                        proposal_result,
                        summary_obj,
                        None,
                        summary_model,
                    )

                tool_result = await self._tool_registry.execute_read_tool(
                    turn_input=turn_input,
                    tool_name=call.name,
                    arguments=call.arguments,
                    idempotency_key=idem_key,
                )
                result_status = str(tool_result.get("status") or "succeeded")
                if result_status in ("invalid_arguments", "unavailable"):
                    summary_obj = ToolExecutionSummary(
                        tool_name=call.name,
                        status=result_status,
                        execution_id=call.id,
                        summary=_summarize_tool_outcome(
                            call.name, result_status, tool_result
                        ),
                    )
                    await _emit_summary(summary_obj)
                    return (idx, tool_result, summary_obj, None, None)

                execution_id = str(tool_result.get("executionId") or call.id)
                snippet = json.dumps(tool_result, default=str)[:240]
                summary_obj = ToolExecutionSummary(
                    tool_name=call.name,
                    status="succeeded",
                    execution_id=execution_id,
                    summary=_summarize_tool_outcome(
                        call.name, "succeeded", tool_result
                    ),
                )
                await _emit_summary(summary_obj)
                return (
                    idx,
                    tool_result,
                    summary_obj,
                    Citation(
                        document_id=execution_id,
                        title=f"tool:{call.name}",
                        source_uri=f"eduvia-tool://{call.name}",
                        excerpt=snippet,
                    ),
                    None,
                )
            except AuthorizationError as exc:
                err_payload = {"status": "denied", "error": str(exc)}
                summary_obj = ToolExecutionSummary(
                    tool_name=call.name,
                    status="denied",
                    execution_id=call.id,
                    summary=_summarize_tool_outcome(call.name, "denied", err_payload),
                )
                await _emit_summary(summary_obj)
                return (idx, err_payload, summary_obj, None, None)
            except ExternalServiceError as exc:
                err_payload = {"status": "error", "code": exc.code, "error": str(exc)}
                summary_obj = ToolExecutionSummary(
                    tool_name=call.name,
                    status="error",
                    execution_id=call.id,
                    summary=_summarize_tool_outcome(call.name, "error", err_payload),
                )
                await _emit_summary(summary_obj)
                return (idx, err_payload, summary_obj, None, None)

        if pending_specs:
            concurrent_results = await asyncio.gather(
                *[_run_one(idx, call) for idx, call, _sig in pending_specs]
            )
            for idx, payload, summary, citation, proposal_item in concurrent_results:
                outputs[idx] = (payload, summary, citation, proposal_item)

        for idx, call in enumerate(tool_calls):
            if idx not in outputs:
                continue
            payload, summary, citation, proposal_item = outputs[idx]
            step_summaries.append(summary)
            tool_summaries.append(summary)
            if citation is not None:
                citations.append(citation)
            if proposal_item is not None and proposals_created is not None:
                proposals_created.append(proposal_item)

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

    def next_escalated_tier(
        self,
        *,
        current_tier: ModelTierLevel,
        step_summaries: list[ToolExecutionSummary],
        max_allowed_tier: ModelTierLevel,
    ) -> ModelTierLevel:
        if not step_summaries:
            return current_tier
        all_invalid = all(s.status == "invalid_arguments" for s in step_summaries)
        if not all_invalid:
            return current_tier
        if current_tier == "low" and max_allowed_tier in ("medium", "high"):
            return "medium"
        if current_tier == "medium" and max_allowed_tier == "high":
            return "high"
        return current_tier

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
        early = self.check_pre_flight(turn_input)
        if early is not None:
            return early

        prepared = await self.prepare_turn(turn_input)
        ctx = turn_input.teacher_context
        started_at = time.perf_counter()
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

        for _step in range(self._budget.max_steps):
            if time.perf_counter() - started_at >= self._budget.max_duration_seconds:
                last_finish_reason = "budget_timeout"
                break

            llm_response = await self._llm.generate(
                self.build_llm_request(
                    prepared=prepared,
                    total_tokens_used=total_usage.total_tokens,
                    tier_override=active_tier,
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
            total_tool_calls, budget_exhausted, step_summaries = await self.execute_tool_batch(
                turn_input=turn_input,
                tool_calls=llm_response.tool_calls,
                messages=prepared.messages,
                seen_signatures=seen_signatures,
                total_tool_calls=total_tool_calls,
                tool_summaries=tool_summaries,
                citations=citations,
                proposals_created=proposals_created,
                tool_modes=prepared.tool_modes,
            )
            active_tier = self.next_escalated_tier(
                current_tier=active_tier,
                step_summaries=step_summaries,
                max_allowed_tier=prepared.max_allowed_tier,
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
            routed_tier=active_tier,
            difficulty_score=prepared.evaluation.score,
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
            proposals_created=proposals_created,
            tool_executions_summary=tool_summaries,
            provider=last_provider,
            model=last_model,
            finish_reason=last_finish_reason,
            usage=total_usage,
            latency_ms=latency_ms,
            summary_update=summary_update,
            correlation_id=turn_input.correlation_id or ctx.correlation_id,
        )


def _build_proposal_human_summary(tool_name: str, arguments: dict[str, Any]) -> str:
    label = tool_name.replace("_", " ").capitalize()
    preview_parts = [
        f"{key}={value}"
        for key, value in arguments.items()
        if value is not None and len(str(value)) <= 80
    ][:4]
    if preview_parts:
        return f"{label} ({', '.join(preview_parts)})"
    return label


def _summarize_tool_outcome(
    tool_name: str,
    status: str,
    payload: dict[str, Any],
    human_summary: str | None = None,
) -> str:
    readable = tool_name.replace("_", " ").strip()
    if status == "auto_executed":
        base = human_summary or readable.capitalize()
        return f"Executed: {base}"[:180]
    if status == "proposed":
        base = human_summary or readable.capitalize()
        return f"Prepared proposal (awaiting approval): {base}"[:180]
    if status == "duplicate_skipped":
        return f"Skipped duplicate {readable} call (already retrieved)."[:180]
    if status in ("denied", "error", "invalid_arguments", "unavailable"):
        detail = str(
            payload.get("error")
            or payload.get("message")
            or payload.get("reason")
            or status.replace("_", " ")
        ).strip()
        return f"Failed ({readable}): {detail}"[:180]

    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    if isinstance(data, dict):
        if isinstance(data.get("summary"), str) and data["summary"].strip():
            return data["summary"].strip()[:180]
        for list_key in (
            "items",
            "classrooms",
            "lessons",
            "boards",
            "students",
            "questions",
            "sections",
            "reports",
            "assignments",
            "submissions",
            "messages",
            "results",
        ):
            val = data.get(list_key)
            if isinstance(val, list):
                count = len(val)
                noun = list_key[:-1] if count == 1 and list_key.endswith("s") else list_key
                return f"Retrieved {count} {noun} from {readable}."[:180]
        for label_key in ("title", "name", "classroomName", "subject"):
            val = data.get(label_key)
            if isinstance(val, str) and val.strip():
                return f"Loaded {readable} for \"{val.strip()}\"."[:180]
        if isinstance(data.get("total"), (int, float)):
            return f"Retrieved {int(data['total'])} matching records from {readable}."[:180]
    return f"Completed {readable} successfully."[:180]


def _accumulate_usage(current: TokenUsage, delta: TokenUsage | None) -> TokenUsage:
    if delta is None:
        return current
    return TokenUsage(
        input_tokens=current.input_tokens + delta.input_tokens,
        output_tokens=current.output_tokens + delta.output_tokens,
        total_tokens=current.total_tokens + delta.total_tokens,
        estimated_cost_usd=current.estimated_cost_usd + delta.estimated_cost_usd,
    )
