from typing import Any

from fastapi import APIRouter, Depends, Request

from eduvia_ai.api.deps import verify_service_auth
from eduvia_ai.api.schemas.math import RecognizeMathRequest
from eduvia_ai.core.runtime import AppRuntime
from eduvia_ai.math.schemas import (
    GraphAnalysisRequest,
    GraphAnalysisResult,
    HmerRecognitionResult,
    MathSolveRequest,
    MathSolveResult,
)

router = APIRouter(prefix="/math", tags=["mathematics"])


@router.post("/recognize", response_model=HmerRecognitionResult)
async def recognize_math(
    request: Request,
    payload: RecognizeMathRequest,
    _: Any = Depends(verify_service_auth),
) -> HmerRecognitionResult:
    runtime: AppRuntime = request.app.state.runtime
    return await runtime.stroke_recognizer.recognize_async(
        strokes=payload.strokes,
        image_base64=payload.image_base64,
        hint_text=payload.hint_text,
    )


@router.post("/solve", response_model=MathSolveResult)
async def solve_math(
    request: Request,
    payload: MathSolveRequest,
    _: Any = Depends(verify_service_auth),
) -> MathSolveResult:
    runtime: AppRuntime = request.app.state.runtime
    return runtime.math_solver.solve(payload)


@router.post("/analyze-graph", response_model=GraphAnalysisResult)
async def analyze_graph(
    request: Request,
    payload: GraphAnalysisRequest,
    _: Any = Depends(verify_service_auth),
) -> GraphAnalysisResult:
    runtime: AppRuntime = request.app.state.runtime
    return runtime.graph_analyzer.analyze(payload)
