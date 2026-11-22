from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, Request

from eduvia_ai.modules.mathematics.domain.models import (
    GraphAnalysisRequest,
    GraphAnalysisResult,
    HmerRecognitionResult,
    MathSolveRequest,
    MathSolveResult,
)
from eduvia_ai.modules.mathematics.presentation.schemas.recognize_math_request import (
    RecognizeMathRequest,
)
from eduvia_ai.shared.presentation.http.dependencies import verify_service_auth

if TYPE_CHECKING:
    from eduvia_ai.container import AppContainer

math_router = APIRouter(prefix="/math", tags=["mathematics"])


@math_router.post("/recognize", response_model=HmerRecognitionResult)
async def recognize_math(
    request: Request,
    payload: RecognizeMathRequest,
    _: dict[str, Any] = Depends(verify_service_auth),
) -> HmerRecognitionResult:
    container: AppContainer = request.app.state.container
    return container.recognize_math_strokes.execute(
        strokes=payload.strokes,
        hint_text=payload.hint_text,
    )


@math_router.post("/solve", response_model=MathSolveResult)
async def solve_math(
    request: Request,
    payload: MathSolveRequest,
    _: dict[str, Any] = Depends(verify_service_auth),
) -> MathSolveResult:
    container: AppContainer = request.app.state.container
    return container.solve_math_expression.execute(payload)


@math_router.post("/analyze-graph", response_model=GraphAnalysisResult)
async def analyze_graph(
    request: Request,
    payload: GraphAnalysisRequest,
    _: dict[str, Any] = Depends(verify_service_auth),
) -> GraphAnalysisResult:
    container: AppContainer = request.app.state.container
    return container.analyze_graph_expression.execute(payload)
