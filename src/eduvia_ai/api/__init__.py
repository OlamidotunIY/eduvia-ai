from eduvia_ai.api.middleware import (
    register_correlation_middleware,
    register_exception_handlers,
)
from eduvia_ai.api.routes import (
    agent_router,
    health_router,
    knowledge_router,
    math_router,
    metrics_router,
    voice_router,
)

__all__ = [
    "agent_router",
    "health_router",
    "knowledge_router",
    "math_router",
    "metrics_router",
    "register_correlation_middleware",
    "register_exception_handlers",
    "voice_router",
]
