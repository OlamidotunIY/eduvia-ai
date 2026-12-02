from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.chat_models import BaseChatModel

from eduvia_ai.agent.middleware.hitl import build_hitl_middleware
from eduvia_ai.agent.middleware.limits import build_limit_middleware
from eduvia_ai.agent.middleware.model_routing import build_model_resilience_middleware
from eduvia_ai.agent.middleware.summarization import build_summarization_middleware
from eduvia_ai.agent.middleware.tool_guard import build_tool_guard_middleware
from eduvia_ai.core.config import Settings
from eduvia_ai.tools.schemas import ToolSpec


def build_agent_middleware_stack(
    *,
    settings: Settings,
    summary_model: BaseChatModel,
    fallback_models: list[BaseChatModel],
    tool_specs: list[ToolSpec],
) -> list[AgentMiddleware[Any, Any]]:
    """Assemble the complete ordered LangChain 1.5 middleware stack for a teacher turn."""
    specs_by_name = {spec.name: spec for spec in tool_specs}
    write_specs = [spec for spec in tool_specs if spec.mode == "write"]

    stack: list[AgentMiddleware[Any, Any]] = [
        build_summarization_middleware(summary_model=summary_model, settings=settings),
        *build_model_resilience_middleware(fallback_models=fallback_models, settings=settings),
        *build_limit_middleware(settings),
    ]

    hitl = build_hitl_middleware(write_specs)
    if hitl is not None:
        stack.append(hitl)

    stack.extend(build_tool_guard_middleware(specs_by_name=specs_by_name))
    return stack
