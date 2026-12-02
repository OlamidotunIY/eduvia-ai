import json
from collections.abc import Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field


class _SolveMathArgs(BaseModel):
    expression: str = Field(
        min_length=1, description="Mathematical expression or equation to solve."
    )
    variable: str = Field(default="x", description="Target variable to solve for.")


class _AnalyzeGraphArgs(BaseModel):
    expression: str = Field(min_length=1, description="Function expression in x to plot/analyze.")
    x_min: float = Field(default=-10.0, description="Minimum x value for analysis range.")
    x_max: float = Field(default=10.0, description="Maximum x value for analysis range.")


def build_math_tools(
    *,
    solve_fn: Callable[[str, str], Any],
    analyze_graph_fn: Callable[[str, float, float], Any],
) -> list[BaseTool]:
    """Build native LangChain tools for symbolic math solving and graph analysis."""

    def _solve(expression: str, variable: str = "x") -> str:
        res = solve_fn(expression, variable)
        payload = res.model_dump() if hasattr(res, "model_dump") else res
        return json.dumps(payload, default=str)

    def _analyze_graph(expression: str, x_min: float = -10.0, x_max: float = 10.0) -> str:
        res = analyze_graph_fn(expression, x_min, x_max)
        payload = res.model_dump() if hasattr(res, "model_dump") else res
        return json.dumps(payload, default=str)

    return [
        StructuredTool.from_function(
            func=_solve,
            name="solve_board_math",
            description="Solve an algebraic equation or simplify a math expression step by step.",
            args_schema=_SolveMathArgs,
            metadata={"mode": "read", "category": "mathematics"},
        ),
        StructuredTool.from_function(
            func=_analyze_graph,
            name="plot_board_graph",
            description="Analyze a function expression for intercepts, extrema, and plot points.",
            args_schema=_AnalyzeGraphArgs,
            metadata={"mode": "read", "category": "mathematics"},
        ),
    ]
