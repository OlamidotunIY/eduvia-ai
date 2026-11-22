from eduvia_ai.modules.mathematics.domain.models import (
    GraphAnalysisRequest,
    GraphAnalysisResult,
)
from eduvia_ai.modules.mathematics.infrastructure.engines.sympy_math_engine import (
    SymPyMathEngine,
)


class AnalyzeGraphExpressionUseCase:
    """Application use case computing deterministic curve properties for JSXGraph."""

    def __init__(self, engine: SymPyMathEngine | None = None) -> None:
        self._engine = engine or SymPyMathEngine()

    def execute(self, request: GraphAnalysisRequest) -> GraphAnalysisResult:
        return self._engine.analyze_graph(request)
