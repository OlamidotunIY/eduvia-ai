import json
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from eduvia_ai.agent.middleware.stack import build_agent_middleware_stack
from eduvia_ai.agent.state import AgentTurnDependencies, EduviaAgentState
from eduvia_ai.core.config import Settings
from eduvia_ai.core.errors import ExternalServiceError
from eduvia_ai.core.logging import get_logger
from eduvia_ai.integrations.nestjs_client import NestJsInternalClient
from eduvia_ai.models.catalog import EffortSelection, ModelCatalog, ModelTier
from eduvia_ai.models.choices import build_fallback_models
from eduvia_ai.models.factory import ModelFactory
from eduvia_ai.models.pricing import TokenUsage, accumulate_usage, extract_message_usage
from eduvia_ai.tools.backend_factory import build_backend_tools, parse_raw_tool_specs
from eduvia_ai.tools.formatter import build_ui_action, summarize_tool_outcome
from eduvia_ai.tools.schemas import Citation, ToolExecutionSummary, ToolSpec

logger = get_logger("agent.llm_node")


def _resolve_effort_tier(effort: EffortSelection, user_message: str) -> ModelTier:
    """Resolve user-selected effort into a concrete model tier.

    - 'low' -> all free models only
    - 'medium' -> mid-tier models
    - 'high' -> flagship high-tier models
    - 'auto' -> classify task difficulty heuristically
    """
    if effort in ("low", "medium", "high"):
        return effort
    text = (user_message or "").lower()
    word_count = len(text.split())
    high_markers = (
        "diagnostic",
        "root cause",
        "remediation",
        "curriculum",
        "multi-week",
        "compare across",
        "analyze all",
        "full lesson plan",
    )
    if word_count >= 60 or any(m in text for m in high_markers):
        return "high"
    medium_markers = (
        "update",
        "create",
        "schedule",
        "reschedule",
        "draft",
        "report",
        "assignment",
        "summarize",
        "bulk",
    )
    if word_count >= 20 or any(m in text for m in medium_markers):
        return "medium"
    return "low"


def _has_visible_ai_content(msg: AIMessage) -> bool:
    if getattr(msg, "tool_calls", None):
        return True
    content = msg.content
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            (isinstance(b, str) and bool(b.strip()))
            or (isinstance(b, dict) and b.get("type") == "text" and bool(str(b.get("text", "")).strip()))
            for b in content
        )
    return False


def _compact_prior_turn_messages(messages: list[Any], *, max_old_tool_chars: int = 600) -> list[Any]:
    """Strip empty prior AIMessages and shrink bulky ToolMessages from earlier turns."""
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    compacted: list[Any] = []
    for idx, msg in enumerate(messages):
        is_prior_turn = last_human_idx > 0 and idx < last_human_idx
        if is_prior_turn and isinstance(msg, AIMessage) and not _has_visible_ai_content(msg):
            continue
        if is_prior_turn and isinstance(msg, ToolMessage):
            raw = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
            if len(raw) > max_old_tool_chars:
                compacted.append(
                    ToolMessage(
                        content=f"{raw[:max_old_tool_chars]}... [compacted prior tool output; {len(raw)} chars total]",
                        tool_call_id=msg.tool_call_id,
                        name=msg.name,
                        status=getattr(msg, "status", "success"),
                    )
                )
                continue
        compacted.append(msg)
    return compacted


def _extract_turn_telemetry(
    *,
    new_messages: list[Any],
    catalog: ModelCatalog | None,
    metadata: dict[str, Any],
) -> tuple[
    TokenUsage,
    str | None,
    str | None,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    usage = TokenUsage()
    last_provider: str | None = None
    last_model: str | None = None
    tool_summaries: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    ui_actions: list[dict[str, Any]] = []

    for msg in new_messages:
        if isinstance(msg, AIMessage):
            delta, provider, model = extract_message_usage(msg, catalog=catalog)
            usage = accumulate_usage(usage, delta)
            if provider:
                last_provider = provider
            if model:
                last_model = model
        elif isinstance(msg, ToolMessage):
            tool_name = str(msg.name or "tool")
            raw_content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
            try:
                parsed = json.loads(raw_content)
                payload = parsed if isinstance(parsed, dict) else {"data": parsed}
            except json.JSONDecodeError:
                payload = {"data": raw_content}

            status = str(
                payload.get("status")
                or ("error" if getattr(msg, "status", None) == "error" else "succeeded")
            )
            exec_id = str(payload.get("executionId") or msg.tool_call_id or "")
            summary_obj = ToolExecutionSummary(
                tool_name=tool_name,
                status=status,
                execution_id=exec_id,
                summary=summarize_tool_outcome(tool_name, status, payload),
            )
            tool_summaries.append(summary_obj.model_dump())

            if status in ("succeeded", "completed"):
                citations.append(
                    Citation(
                        document_id=exec_id or tool_name,
                        title=f"tool:{tool_name}",
                        source_uri=f"eduvia-tool://{tool_name}",
                        excerpt=raw_content[:240],
                    ).model_dump()
                )
            ui_action = build_ui_action(summary=summary_obj, metadata=metadata)
            if ui_action is not None:
                ui_actions.append(ui_action)

    return usage, last_provider, last_model, tool_summaries, citations, ui_actions


def make_agent_loop_node(
    *,
    settings: Settings,
    model_catalog: ModelCatalog,
    model_factory: ModelFactory,
    nestjs_client: NestJsInternalClient | None,
    local_tools_factory: Callable[[str], list[BaseTool]] | None = None,
    override_model: BaseChatModel | None = None,
) -> Callable[[EduviaAgentState, RunnableConfig], Awaitable[dict[str, Any]]]:
    """Build the core LangChain/LangGraph agent loop node with full built-in middleware."""

    async def _fetch_tool_specs(deps: AgentTurnDependencies) -> list[ToolSpec]:
        if deps.permitted_tools is not None:
            return parse_raw_tool_specs(deps.permitted_tools, include_write=True)
        if nestjs_client is None or not deps.raw_teacher_context_token:
            return []
        try:
            catalog = await nestjs_client.get_tools_catalog(
                teacher_context_token=deps.raw_teacher_context_token,
                correlation_id=deps.correlation_id or deps.teacher_context.correlation_id or "",
            )
            return parse_raw_tool_specs(list(catalog.get("tools") or []), include_write=True)
        except ExternalServiceError as exc:
            logger.warning("tool_catalog_unavailable", error=exc.message)
            return []

    async def agent_loop_node(
        state: EduviaAgentState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        deps: AgentTurnDependencies = config["configurable"]["deps"]
        specs = await _fetch_tool_specs(deps)

        all_tools: list[BaseTool] = []
        if nestjs_client is not None and deps.raw_teacher_context_token and specs:
            all_tools.extend(
                build_backend_tools(
                    specs=specs,
                    nestjs_client=nestjs_client,
                    teacher_context_token=deps.raw_teacher_context_token,
                    correlation_id=deps.correlation_id or deps.teacher_context.correlation_id or "",
                )
            )
        if local_tools_factory is not None:
            existing_names = {t.name for t in all_tools}
            for tool in local_tools_factory(deps.teacher_context.org_id):
                if tool.name not in existing_names:
                    all_tools.append(tool)

        if override_model is not None:
            primary_model = override_model
            fallback_models: list[BaseChatModel] = []
            summary_model = override_model
        else:
            resolved_tier = _resolve_effort_tier(
                deps.effort,
                str(state.get("user_message") or ""),
            )
            primary_model, fallback_models = build_fallback_models(
                catalog=model_catalog,
                factory=model_factory,
                requested_tier=resolved_tier,
                max_allowed_tier=deps.max_allowed_tier,
                preferred_provider=settings.default_llm_provider,
                require_tools=bool(all_tools),
            )
            summary_preferred = (
                "gemini"
                if "gemini" in model_factory.configured_providers()
                else settings.default_llm_provider
            )
            summary_primary, summary_fallbacks = build_fallback_models(
                catalog=model_catalog,
                factory=model_factory,
                requested_tier="low",
                max_allowed_tier=deps.max_allowed_tier,
                preferred_provider=summary_preferred,
                require_tools=False,
            )
            summary_model = (
                summary_primary.with_fallbacks(summary_fallbacks)
                if summary_fallbacks
                else summary_primary
            )

        middleware_stack = build_agent_middleware_stack(
            settings=settings,
            summary_model=summary_model,
            fallback_models=fallback_models,
            tool_specs=specs,
        )

        # LangChain 1.5 create_agent compiles a LangGraph StateGraph (model <-> tools)
        # with all built-in middleware (Summarization, Fallback, Retry, Limits, HITL, ToolError).
        compiled_agent: Any = create_agent(
            model=primary_model,
            tools=all_tools,
            middleware=middleware_stack,
        )

        prepared_messages = _compact_prior_turn_messages(list(state.get("messages") or []))
        prior_count = len(prepared_messages)
        result = await compiled_agent.ainvoke(
            {"messages": prepared_messages},
            config=config,
        )
        result_messages = list(result.get("messages") or [])
        new_messages = result_messages[prior_count:]

        # Guard against Gemini thinking models occasionally returning an empty final AIMessage
        # immediately after a read ToolMessage without executing the requested follow-up write tool.
        if (
            len(new_messages) >= 2
            and isinstance(new_messages[-1], AIMessage)
            and not _has_visible_ai_content(new_messages[-1])
            and isinstance(new_messages[-2], ToolMessage)
        ):
            continuation = await compiled_agent.ainvoke(
                {
                    "messages": [
                        *result_messages[:-1],
                        HumanMessage(
                            content=(
                                "You just received the tool result above. Do not stop here — "
                                "complete the teacher's request now by calling the appropriate "
                                "write tool (e.g. update_classroom) or giving a complete final answer."
                            )
                        ),
                    ]
                },
                config=config,
            )
            result_messages = list(continuation.get("messages") or [])
            new_messages = result_messages[prior_count:]

        usage, provider, model, tool_summaries, tool_citations, ui_actions = (
            _extract_turn_telemetry(
                new_messages=new_messages,
                catalog=model_catalog,
                metadata=deps.metadata,
            )
        )

        combined_citations = [*list(state.get("citations") or []), *tool_citations]
        return {
            "messages": new_messages,
            "citations": combined_citations,
            "tool_summaries": tool_summaries,
            "ui_actions": ui_actions,
            "provider": provider,
            "model": model,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "reasoning_tokens": usage.reasoning_tokens,
            "context_tokens": usage.context_tokens,
            "context_limit": usage.context_limit,
            "estimated_cost_usd": usage.estimated_cost_usd,
            "finish_reason": "stop",
        }

    return agent_loop_node
