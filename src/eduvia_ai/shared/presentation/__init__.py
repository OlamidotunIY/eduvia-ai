from eduvia_ai.shared.presentation.http import (
    DependencyHealth,
    HealthResponse,
    health_router,
    register_correlation_middleware,
    register_exception_handlers,
    require_teacher_context,
    verify_service_auth,
)

__all__ = [
    "DependencyHealth",
    "HealthResponse",
    "health_router",
    "register_correlation_middleware",
    "register_exception_handlers",
    "require_teacher_context",
    "verify_service_auth",
]
