from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain_core.language_models.chat_models import BaseChatModel

from eduvia_ai.core.config import Settings


def build_summarization_middleware(
    *,
    summary_model: BaseChatModel,
    settings: Settings,
) -> AgentMiddleware:
    """Configure LangChain's built-in SummarizationMiddleware for Eduvia conversations."""
    return SummarizationMiddleware(
        model=summary_model,
        trigger=("tokens", settings.agent_summary_trigger_tokens),
        keep=("messages", settings.agent_summary_keep_messages),
    )
