import logging
from typing import Any

from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain_core.language_models.chat_models import BaseChatModel

from eduvia_ai.core.config import Settings

logger = logging.getLogger(__name__)


class ResilientSummarizationMiddleware(SummarizationMiddleware):
    """Fail-safe SummarizationMiddleware: never crashes a teacher turn if the summary model times out."""

    async def abefore_model(self, state: Any, runtime: Any) -> Any:  # type: ignore[override]
        try:
            return await super().abefore_model(state, runtime)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "SummarizationMiddleware skipped due to model error (%s): %s",
                type(exc).__name__,
                exc,
            )
            return None

    def before_model(self, state: Any, runtime: Any) -> Any:  # type: ignore[override]
        try:
            return super().before_model(state, runtime)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "SummarizationMiddleware skipped due to model error (%s): %s",
                type(exc).__name__,
                exc,
            )
            return None


def build_summarization_middleware(
    *,
    summary_model: BaseChatModel,
    settings: Settings,
) -> AgentMiddleware:
    """Configure resilient SummarizationMiddleware for Eduvia conversations."""
    return ResilientSummarizationMiddleware(
        model=summary_model,
        trigger=("tokens", settings.agent_summary_trigger_tokens),
        keep=("messages", settings.agent_summary_keep_messages),
    )
