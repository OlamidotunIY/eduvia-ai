from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from eduvia_ai.agent.nodes import make_agent_loop_node, make_finalize_node, make_prepare_node
from eduvia_ai.agent.policies import IntentRouter, ScopeGuard
from eduvia_ai.agent.state import EduviaAgentState
from eduvia_ai.core.config import Settings
from eduvia_ai.integrations.nestjs_client import NestJsInternalClient
from eduvia_ai.models.catalog import ModelCatalog
from eduvia_ai.models.factory import ModelFactory


def _route_after_prepare(state: EduviaAgentState) -> str:
    if state.get("out_of_scope") or state.get("finish_reason") == "trivial_fast_path":
        return END
    return "agent"


def build_eduvia_agent_graph(
    *,
    settings: Settings,
    model_catalog: ModelCatalog,
    model_factory: ModelFactory,
    checkpointer: BaseCheckpointSaver[Any],
    nestjs_client: NestJsInternalClient | None = None,
    retrieve_knowledge_fn: Callable[..., Awaitable[Any]] | None = None,
    local_tools_factory: Callable[[str], list[BaseTool]] | None = None,
    override_model: BaseChatModel | None = None,
) -> Any:
    """Compile the Eduvia Teacher AI LangGraph StateGraph with Redis checkpointing."""
    intent_router = IntentRouter(ScopeGuard())
    builder: Any = StateGraph(EduviaAgentState)

    builder.add_node(
        "prepare",
        make_prepare_node(
            nestjs_client=nestjs_client,
            intent_router=intent_router,
            retrieve_knowledge_fn=retrieve_knowledge_fn,
        ),
    )
    builder.add_node(
        "agent",
        make_agent_loop_node(
            settings=settings,
            model_catalog=model_catalog,
            model_factory=model_factory,
            nestjs_client=nestjs_client,
            local_tools_factory=local_tools_factory,
            override_model=override_model,
        ),
    )
    builder.add_node("finalize", make_finalize_node())

    builder.add_edge(START, "prepare")
    builder.add_conditional_edges(
        "prepare",
        _route_after_prepare,
        {"agent": "agent", END: END},
    )
    builder.add_edge("agent", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)
