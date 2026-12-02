from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)

from eduvia_ai.core.config import Settings


def build_limit_middleware(settings: Settings) -> list[AgentMiddleware[Any, Any]]:
    """Build LangChain model-call and tool-call limit middleware from Settings."""
    return [
        ModelCallLimitMiddleware(
            run_limit=settings.agent_max_steps,
            exit_behavior="end",
        ),
        ToolCallLimitMiddleware(
            run_limit=settings.agent_max_tool_calls,
            exit_behavior="continue",
        ),
    ]
