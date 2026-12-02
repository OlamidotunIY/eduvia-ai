import uvicorn

from eduvia_ai.core.config import get_settings


def main() -> None:
    """Run the Eduvia AI FastAPI service via Uvicorn."""
    settings = get_settings()
    uvicorn.run(
        "eduvia_ai.main:app",
        host="0.0.0.0",
        port=settings.app_port,
        reload=settings.app_env == "development",
    )


__all__ = ["main"]
