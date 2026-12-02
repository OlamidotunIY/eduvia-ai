from collections.abc import Awaitable, Callable
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from eduvia_ai.core.errors import EduviaAiError
from eduvia_ai.core.logging import get_correlation_id, set_correlation_id


def register_correlation_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def correlation_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        cid = request.headers.get("X-Correlation-Id") or str(uuid4())
        set_correlation_id(cid)
        try:
            response = await call_next(request)
            response.headers["X-Correlation-Id"] = cid
            return response
        finally:
            set_correlation_id(None)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(EduviaAiError)
    async def handle_eduvia_error(request: Request, exc: EduviaAiError) -> JSONResponse:
        runtime = getattr(request.app.state, "runtime", None)
        if runtime is not None:
            runtime.metrics.record_error()
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                    "correlation_id": get_correlation_id(),
                }
            },
        )
