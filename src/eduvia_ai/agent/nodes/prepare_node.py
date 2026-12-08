import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from eduvia_ai.agent.policies.intent_router import IntentRouter
from eduvia_ai.agent.prompts.context_messages import (
    build_context_messages,
    build_turn_attachment_messages,
)
from eduvia_ai.agent.state import AgentTurnDependencies, EduviaAgentState
from eduvia_ai.core.errors import AuthorizationError, ExternalServiceError
from eduvia_ai.core.logging import get_logger
from eduvia_ai.integrations.nestjs_client import NestJsInternalClient
from eduvia_ai.tools.schemas import Citation

logger = get_logger("agent.prepare_node")


def make_prepare_node(
    *,
    nestjs_client: NestJsInternalClient | None,
    intent_router: IntentRouter,
    retrieve_knowledge_fn: Callable[..., Awaitable[Any]] | None = None,
) -> Callable[[EduviaAgentState, RunnableConfig], Awaitable[dict[str, Any]]]:
    """Build the prepare node: scope check, greeting fast-path, and parallel context/RAG load."""

    async def prepare_node(
        state: EduviaAgentState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        deps: AgentTurnDependencies = config["configurable"]["deps"]
        ctx = deps.teacher_context
        conversation_id = state["conversation_id"]
        user_message = state["user_message"]
        started_at = time.perf_counter()

        if conversation_id != ctx.conversation_id:
            raise AuthorizationError("Conversation ID does not match delegated teacher context.")

        classification = intent_router.classify(user_message)
        if not classification.allowed:
            logger.info(
                "agent_turn_scope_declined",
                category=classification.category,
                org_id=ctx.org_id,
                teacher_id=ctx.teacher_id,
                conversation_id=conversation_id,
            )
            return {
                "messages": [AIMessage(content=intent_router.refusal_message)],
                "out_of_scope": True,
                "finish_reason": "scope_declined",
                "started_at": started_at,
                "latency_ms": 0,
            }

        if classification.trivial_greeting:
            return {
                "messages": [AIMessage(content=intent_router.greeting_reply)],
                "out_of_scope": False,
                "provider": "eduvia-fastpath",
                "model": "heuristic-v1",
                "finish_reason": "trivial_fast_path",
                "started_at": started_at,
                "latency_ms": 0,
            }

        existing_messages = list(state.get("messages") or [])
        is_first_turn = len(existing_messages) == 0

        async def _load_workspace_context() -> dict[str, Any] | None:
            if not is_first_turn:
                return None
            if deps.preloaded_context is not None:
                return deps.preloaded_context
            if nestjs_client is None or not deps.raw_teacher_context_token:
                return None
            try:
                return await nestjs_client.get_context(
                    teacher_context_token=deps.raw_teacher_context_token,
                    conversation_id=conversation_id,
                    correlation_id=deps.correlation_id or ctx.correlation_id or "",
                )
            except ExternalServiceError as exc:
                logger.warning("workspace_context_unavailable", error=exc.message)
                return None

        async def _load_rag() -> Any | None:
            if not is_first_turn or retrieve_knowledge_fn is None:
                return None
            try:
                return await retrieve_knowledge_fn(
                    query=user_message,
                    org_id=ctx.org_id,
                    top_k=4,
                )
            except Exception as exc:
                logger.warning("rag_retrieval_failed", org_id=ctx.org_id, error=str(exc))
                return None

        workspace_context, rag_output = await asyncio.gather(
            _load_workspace_context(),
            _load_rag(),
        )

        rag_citations: list[dict[str, Any]] = []
        rag_text: str | None = None
        if rag_output is not None and getattr(rag_output, "passages", None):
            rag_text = str(getattr(rag_output, "formatted_context", "") or "")
            rag_citations = [
                Citation(
                    document_id=p.document_id,
                    title=p.title,
                    source_uri=p.source_uri,
                    excerpt=p.content[:240],
                ).model_dump()
                for p in rag_output.passages
            ]

        turn_messages: list[Any]
        if is_first_turn:
            sys_messages = build_context_messages(
                teacher_context=ctx,
                input_mode=state.get("input_mode", "text"),
                workspace_context=workspace_context,
                metadata=deps.metadata,
                contexts=deps.contexts,
                attachments=deps.attachments,
                rag_context_text=rag_text,
            )
            turn_messages = [*sys_messages, HumanMessage(content=user_message)]
        else:
            turn_attachment_msgs = build_turn_attachment_messages(
                metadata=deps.metadata,
                contexts=deps.contexts,
                attachments=deps.attachments,
            )
            turn_messages = [*turn_attachment_msgs, HumanMessage(content=user_message)]

        return {
            "messages": turn_messages,
            "citations": rag_citations,
            "tool_summaries": [],
            "ui_actions": [],
            "out_of_scope": False,
            "finish_reason": "in_progress",
            "started_at": started_at,
        }

    return prepare_node
