import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response

from eduvia_ai.shared.infrastructure.logging import set_correlation_id


def register_correlation_middleware(application: FastAPI) -> None:
    @application.middleware("http")
    async def correlation_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        cid = request.headers.get("x-correlation-id") or str(uuid.uuid4())
        set_correlation_id(cid)
        try:
            response = await call_next(request)
            response.headers["X-Correlation-Id"] = cid
            return response
        finally:
            set_correlation_id(None)
