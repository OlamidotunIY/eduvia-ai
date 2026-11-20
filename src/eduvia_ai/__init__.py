import uvicorn

from eduvia_ai.shared.infrastructure.config import get_settings

__all__ = ["main"]


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "eduvia_ai.main:app",
        host="0.0.0.0",
        port=settings.app_port,
        reload=settings.app_env == "development",
    )
