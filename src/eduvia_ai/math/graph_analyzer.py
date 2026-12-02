import re

import sympy as sp  # type: ignore[import-untyped]

from eduvia_ai.math.schemas import GraphAnalysisRequest, GraphAnalysisResult, GraphPoint
from eduvia_ai.math.sympy_engine import parse_math_expression, validate_math_syntax


class GraphAnalyzer:
    """Computes intercepts, vertices, derivatives, and tangent lines for mathematical plots."""

    def analyze(self, request: GraphAnalysisRequest) -> GraphAnalysisResult:
        raw = request.expression.strip()
        cleaned = re.sub(r"^(?:y|f\s*\(\s*x\s*\))\s*=\s*", "", raw, flags=re.IGNORECASE)
        validate_math_syntax(cleaned)
        var = sp.Symbol(request.variable, real=True)
        expr = parse_math_expression(cleaned, var)

        x_intercepts = [
            GraphPoint(x=round(float(sol.evalf()), 4), y=0.0)
            for sol in sp.solve(expr, var)
            if sol.is_real
        ]

        y_intercept: GraphPoint | None = None
        y_val = expr.subs(var, 0)
        if y_val.is_real:
            y_intercept = GraphPoint(x=0.0, y=round(float(y_val.evalf()), 4))

        deriv = sp.diff(expr, var)
        vertices: list[GraphPoint] = []
        for crit in sp.solve(deriv, var):
            if crit.is_real:
                cy = expr.subs(var, crit)
                if cy.is_real:
                    vertices.append(
                        GraphPoint(
                            x=round(float(crit.evalf()), 4),
                            y=round(float(cy.evalf()), 4),
                        )
                    )

        axis_of_symmetry: str | None = None
        poly = sp.Poly(expr, var) if expr.is_polynomial(var) else None
        if poly is not None and poly.degree() == 2 and vertices:
            axis_of_symmetry = f"{request.variable} = {vertices[0].x}"

        tangent_eq: str | None = None
        if request.tangent_at_x is not None:
            y0 = float(expr.subs(var, request.tangent_at_x).evalf())
            slope = float(deriv.subs(var, request.tangent_at_x).evalf())
            intercept = round(y0 - slope * request.tangent_at_x, 4)
            tangent_eq = f"y = {round(slope, 4)}*x + {intercept}"

        return GraphAnalysisResult(
            equation_latex=f"y = {sp.latex(expr)}",
            normalized_expression=str(expr),
            x_intercepts=x_intercepts,
            y_intercept=y_intercept,
            vertices=vertices,
            axis_of_symmetry=axis_of_symmetry,
            derivative_latex=sp.latex(deriv),
            tangent_equation=tangent_eq,
            viewport={
                "xMin": request.x_min,
                "xMax": request.x_max,
                "yMin": request.y_min,
                "yMax": request.y_max,
            },
        )
