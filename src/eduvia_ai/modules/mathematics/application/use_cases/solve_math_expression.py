from eduvia_ai.modules.mathematics.domain.models import (
    MathSolveRequest,
    MathSolveResult,
)
from eduvia_ai.modules.mathematics.infrastructure.engines.sympy_math_engine import (
    SymPyMathEngine,
)


class SolveMathExpressionUseCase:
    """Application use case delegating symbolic math solving to SymPyMathEngine."""

    def __init__(self, engine: SymPyMathEngine | None = None) -> None:
        self._engine = engine or SymPyMathEngine()

    def execute(self, request: MathSolveRequest) -> MathSolveResult:
        return self._engine.solve(request)
