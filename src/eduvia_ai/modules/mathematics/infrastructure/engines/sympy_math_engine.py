import re
from statistics import mean, median, pstdev, pvariance
from typing import Any

import sympy as sp  # type: ignore[import-untyped]
from sympy.parsing.sympy_parser import (  # type: ignore[import-untyped]
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from eduvia_ai.modules.mathematics.domain.models import (
    GraphAnalysisRequest,
    GraphAnalysisResult,
    GraphPoint,
    MathSolveRequest,
    MathSolveResult,
    MathStep,
)
from eduvia_ai.shared.domain.errors import EduviaAiError

_TRANSFORMATIONS = (
    *standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)


class SymPyMathEngine:
    """Deterministic symbolic mathematics and graph analysis engine backed by SymPy."""

    _SAFE_EXPR_PATTERN = re.compile(r"^[0-9a-zA-Z_+\-*/^=(). ,]+$")

    def solve(self, request: MathSolveRequest) -> MathSolveResult:
        raw = request.expression.strip()
        if request.operation == "stats":
            return self._compute_stats(raw)

        self._validate_syntax(raw)
        var = sp.Symbol(request.variable, real=True)

        if "=" in raw and request.operation == "solve":
            return self._solve_equation(raw, var, request.display_mode)

        expr = self._parse(raw, var)
        original_latex = sp.latex(expr)
        steps: list[MathStep] = []

        if request.operation == "simplify":
            simplified = sp.simplify(expr)
            steps.append(
                MathStep(
                    step_number=1,
                    expression_latex=sp.latex(simplified),
                    rule_applied="algebraic_simplification",
                )
            )
            final_latex = sp.latex(simplified)
        elif request.operation == "factor":
            factored = sp.factor(expr)
            steps.append(
                MathStep(
                    step_number=1,
                    expression_latex=sp.latex(factored),
                    rule_applied="factorization",
                )
            )
            final_latex = sp.latex(factored)
        elif request.operation == "expand":
            expanded = sp.expand(expr)
            steps.append(
                MathStep(
                    step_number=1,
                    expression_latex=sp.latex(expanded),
                    rule_applied="expansion",
                )
            )
            final_latex = sp.latex(expanded)
        elif request.operation == "differentiate":
            deriv = sp.diff(expr, var)
            steps.append(
                MathStep(
                    step_number=1,
                    expression_latex=f"\\frac{{d}}{{d{request.variable}}}({original_latex})",
                    rule_applied="differentiation",
                )
            )
            steps.append(
                MathStep(
                    step_number=2,
                    expression_latex=sp.latex(deriv),
                    rule_applied="derivative_result",
                )
            )
            final_latex = sp.latex(deriv)
        elif request.operation == "integrate":
            integral = sp.integrate(expr, var)
            steps.append(
                MathStep(
                    step_number=1,
                    expression_latex=f"\\int ({original_latex})\\,d{request.variable}",
                    rule_applied="integration",
                )
            )
            steps.append(
                MathStep(
                    step_number=2,
                    expression_latex=f"{sp.latex(integral)} + C",
                    rule_applied="antiderivative",
                )
            )
            final_latex = f"{sp.latex(integral)} + C"
        else:
            solutions = sp.solve(expr, var)
            final_latex = self._format_solutions(request.variable, solutions)
            steps.append(
                MathStep(
                    step_number=1,
                    expression_latex=final_latex,
                    rule_applied="solve_for_variable",
                )
            )

        if request.display_mode == "answer_only":
            steps = []

        return MathSolveResult(
            original_latex=original_latex,
            final_answer_latex=final_latex,
            steps=steps,
            operation=request.operation,
        )

    def analyze_graph(self, request: GraphAnalysisRequest) -> GraphAnalysisResult:
        raw = request.expression.strip()
        cleaned = re.sub(r"^(?:y|f\s*\(\s*x\s*\))\s*=\s*", "", raw, flags=re.IGNORECASE)
        self._validate_syntax(cleaned)
        var = sp.Symbol(request.variable, real=True)
        expr = self._parse(cleaned, var)

        x_intercepts: list[GraphPoint] = []
        for sol in sp.solve(expr, var):
            if sol.is_real:
                x_intercepts.append(GraphPoint(x=round(float(sol.evalf()), 4), y=0.0))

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

    def _solve_equation(
        self,
        raw: str,
        var: Any,
        display_mode: str,
    ) -> MathSolveResult:
        parts = raw.split("=")
        if len(parts) != 2:
            raise EduviaAiError(
                "Equation must contain exactly one '=' sign.",
                code="INVALID_MATH_EXPRESSION",
                status_code=400,
            )
        lhs = self._parse(parts[0], var)
        rhs = self._parse(parts[1], var)
        eq = sp.Eq(lhs, rhs)
        original_latex = f"{sp.latex(lhs)} = {sp.latex(rhs)}"

        rearranged = sp.simplify(lhs - rhs)
        solutions = sp.solve(eq, var)
        final_latex = self._format_solutions(str(var), solutions)

        steps: list[MathStep] = []
        if display_mode != "answer_only":
            steps.append(
                MathStep(
                    step_number=1,
                    expression_latex=f"{sp.latex(rearranged)} = 0",
                    rule_applied="collect_terms_to_left",
                )
            )
            factored = sp.factor(rearranged)
            if factored != rearranged:
                steps.append(
                    MathStep(
                        step_number=2,
                        expression_latex=f"{sp.latex(factored)} = 0",
                        rule_applied="factor_expression",
                    )
                )
            steps.append(
                MathStep(
                    step_number=len(steps) + 1,
                    expression_latex=final_latex,
                    rule_applied="solve_roots",
                )
            )

        return MathSolveResult(
            original_latex=original_latex,
            final_answer_latex=final_latex,
            steps=steps,
            operation="solve",
        )

    def _compute_stats(self, raw: str) -> MathSolveResult:
        tokens = [t.strip() for t in re.split(r"[,\s]+", raw) if t.strip()]
        try:
            values = [float(t) for t in tokens]
        except ValueError as exc:
            raise EduviaAiError(
                "Statistics input must be a list of numbers.",
                code="INVALID_STATS_INPUT",
                status_code=400,
            ) from exc
        if not values:
            raise EduviaAiError(
                "At least one number is required for statistics.",
                code="INVALID_STATS_INPUT",
                status_code=400,
            )
        m = round(mean(values), 4)
        med = round(median(values), 4)
        var_val = round(pvariance(values), 4)
        sd = round(pstdev(values), 4)
        summary = f"\\mu={m},\\; \\text{{median}}={med},\\; \\sigma^2={var_val},\\; \\sigma={sd}"
        return MathSolveResult(
            original_latex=", ".join(tokens),
            final_answer_latex=summary,
            steps=[
                MathStep(
                    step_number=1,
                    expression_latex=f"n = {len(values)}",
                    rule_applied="count",
                ),
                MathStep(
                    step_number=2,
                    expression_latex=summary,
                    rule_applied="descriptive_stats",
                ),
            ],
            operation="stats",
        )

    def _validate_syntax(self, text: str) -> None:
        if not text or not self._SAFE_EXPR_PATTERN.match(text):
            raise EduviaAiError(
                "Unsupported characters in mathematical expression.",
                code="INVALID_MATH_EXPRESSION",
                status_code=400,
            )

    def _parse(self, text: str, var: Any) -> Any:
        try:
            local_dict: dict[str, Any] = {
                str(var): var,
                "a": sp.Symbol("a", real=True),
                "b": sp.Symbol("b", real=True),
                "c": sp.Symbol("c", real=True),
                "sin": sp.sin,
                "cos": sp.cos,
                "tan": sp.tan,
                "sqrt": sp.sqrt,
                "log": sp.log,
                "exp": sp.exp,
                "pi": sp.pi,
            }
            return parse_expr(
                text.strip(),
                local_dict=local_dict,
                transformations=_TRANSFORMATIONS,
            )
        except Exception as exc:
            raise EduviaAiError(
                f"Could not parse mathematical expression: {exc}",
                code="INVALID_MATH_EXPRESSION",
                status_code=400,
            ) from exc

    def _format_solutions(self, var_name: str, solutions: list[Any]) -> str:
        if not solutions:
            return "\\text{No solution}"
        if len(solutions) == 1:
            return f"{var_name} = {sp.latex(solutions[0])}"
        formatted = ", ".join(sp.latex(s) for s in solutions)
        return f"{var_name} \\in \\{{{formatted}\\}}"
