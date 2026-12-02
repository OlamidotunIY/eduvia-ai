from eduvia_ai.api.routes.agent import router as agent_router
from eduvia_ai.api.routes.health import health_router, metrics_router
from eduvia_ai.api.routes.knowledge import router as knowledge_router
from eduvia_ai.api.routes.math import router as math_router
from eduvia_ai.api.routes.voice import router as voice_router

__all__ = [
    "agent_router",
    "health_router",
    "knowledge_router",
    "math_router",
    "metrics_router",
    "voice_router",
]
