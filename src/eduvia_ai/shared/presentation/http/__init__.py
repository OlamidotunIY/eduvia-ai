from eduvia_ai.shared.presentation.http.dependencies import (
    require_teacher_context,
    verify_service_auth,
)
from eduvia_ai.shared.presentation.http.health_router import router as health_router
from eduvia_ai.shared.presentation.http.metrics_router import router as metrics_router
from eduvia_ai.shared.presentation.http.middleware import (
    register_correlation_middleware,
    register_exception_handlers,
)
from eduvia_ai.shared.presentation.http.schemas import DependencyHealth, HealthResponse

__all__ = [
    "DependencyHealth",
    "HealthResponse",
    "health_router",
    "metrics_router",
    "register_correlation_middleware",
    "register_exception_handlers",
    "require_teacher_context",
    "verify_service_auth",
]
