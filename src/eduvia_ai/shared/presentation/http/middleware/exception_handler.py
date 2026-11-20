from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from eduvia_ai.shared.domain.errors import EduviaAiError
from eduvia_ai.shared.infrastructure.logging import get_correlation_id


def register_exception_handlers(application: FastAPI) -> None:
    @application.exception_handler(EduviaAiError)
    async def handle_eduvia_ai_error(_request: Request, exc: EduviaAiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "correlationId": get_correlation_id(),
                    "details": exc.details,
                }
            },
        )
