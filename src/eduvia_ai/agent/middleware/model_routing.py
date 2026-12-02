from langchain.agents.middleware import (
    AgentMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
)
from langchain_core.language_models.chat_models import BaseChatModel

from eduvia_ai.core.config import Settings


def build_model_resilience_middleware(
    *,
    fallback_models: list[BaseChatModel],
    settings: Settings,
) -> list[AgentMiddleware]:
    """Configure LangChain ModelRetryMiddleware and ModelFallbackMiddleware."""
    middlewares: list[AgentMiddleware] = [
        ModelRetryMiddleware(
            max_retries=settings.gemini_max_retries,
            backoff_factor=2.0,
            initial_delay=0.5,
            max_delay=15.0,
            jitter=True,
        )
    ]
    if fallback_models:
        middlewares.append(ModelFallbackMiddleware(fallback_models[0], *fallback_models[1:]))
    return middlewares
