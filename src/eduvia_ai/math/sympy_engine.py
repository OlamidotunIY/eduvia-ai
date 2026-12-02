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

from eduvia_ai.core.errors import EduviaAiError
from eduvia_ai.math.schemas import MathSolveRequest, MathSolveResult, MathStep

_SAFE_EXPR_PATTERN = re.compile(r"^[0-9a-zA-Z_+\-*/^=(). ,]+$")
_TRANSFORMATIONS = (
    *standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)


def validate_math_syntax(text: str) -> None:
    if not text or not _SAFE_EXPR_PATTERN.match(text):
        raise EduviaAiError(
            "Unsupported characters in mathematical expression.",
            code="INVALID_MATH_EXPRESSION",
            status_code=400,
        )


def parse_math_expression(text: str, var: Any) -> Any:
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


class SymPySolver:
    """Deterministic symbolic mathematics solver backed by SymPy."""

    def solve(self, request: MathSolveRequest) -> MathSolveResult:
        raw = request.expression.strip()
        if request.operation == "stats":
            return self._compute_stats(raw)

        validate_math_syntax(raw)
        var = sp.Symbol(request.variable, real=True)

        if "=" in raw and request.operation == "solve":
            return self._solve_equation(raw, var, request.display_mode)

        expr = parse_math_expression(raw, var)
        original_latex = sp.latex(expr)
        steps, final_latex = self._apply_operation(
            expr, var, request.variable, request.operation, original_latex
        )

        if request.display_mode == "answer_only":
            steps = []

        return MathSolveResult(
            original_latex=original_latex,
            final_answer_latex=final_latex,
            steps=steps,
            operation=request.operation,
        )

    def _apply_operation(
        self, expr: Any, var: Any, var_name: str, operation: str, original_latex: str
    ) -> tuple[list[MathStep], str]:
        if operation == "simplify":
            res = sp.simplify(expr)
            return [
                MathStep(
                    step_number=1,
                    expression_latex=sp.latex(res),
                    rule_applied="algebraic_simplification",
                )
            ], sp.latex(res)
        if operation == "factor":
            res = sp.factor(expr)
            return [
                MathStep(
                    step_number=1, expression_latex=sp.latex(res), rule_applied="factorization"
                )
            ], sp.latex(res)
        if operation == "expand":
            res = sp.expand(expr)
            return [
                MathStep(step_number=1, expression_latex=sp.latex(res), rule_applied="expansion")
            ], sp.latex(res)
        if operation == "differentiate":
            deriv = sp.diff(expr, var)
            return [
                MathStep(
                    step_number=1,
                    expression_latex=f"\\frac{{d}}{{d{var_name}}}({original_latex})",
                    rule_applied="differentiation",
                ),
                MathStep(
                    step_number=2,
                    expression_latex=sp.latex(deriv),
                    rule_applied="derivative_result",
                ),
            ], sp.latex(deriv)
        if operation == "integrate":
            integral = sp.integrate(expr, var)
            final = f"{sp.latex(integral)} + C"
            return [
                MathStep(
                    step_number=1,
                    expression_latex=f"\\int ({original_latex})\\,d{var_name}",
                    rule_applied="integration",
                ),
                MathStep(step_number=2, expression_latex=final, rule_applied="antiderivative"),
            ], final

        solutions = sp.solve(expr, var)
        final = self._format_solutions(var_name, solutions)
        return [
            MathStep(step_number=1, expression_latex=final, rule_applied="solve_for_variable")
        ], final

    def _solve_equation(self, raw: str, var: Any, display_mode: str) -> MathSolveResult:
        parts = raw.split("=")
        if len(parts) != 2:
            raise EduviaAiError(
                "Equation must contain exactly one '=' sign.",
                code="INVALID_MATH_EXPRESSION",
                status_code=400,
            )
        lhs = parse_math_expression(parts[0], var)
        rhs = parse_math_expression(parts[1], var)
        rearranged = sp.simplify(lhs - rhs)
        final_latex = self._format_solutions(str(var), sp.solve(sp.Eq(lhs, rhs), var))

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
            original_latex=f"{sp.latex(lhs)} = {sp.latex(rhs)}",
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
        summary = (
            f"\\mu={round(mean(values), 4)},\\; \\text{{median}}={round(median(values), 4)},\\; "
            f"\\sigma^2={round(pvariance(values), 4)},\\; \\sigma={round(pstdev(values), 4)}"
        )
        return MathSolveResult(
            original_latex=", ".join(tokens),
            final_answer_latex=summary,
            steps=[
                MathStep(
                    step_number=1, expression_latex=f"n = {len(values)}", rule_applied="count"
                ),
                MathStep(step_number=2, expression_latex=summary, rule_applied="descriptive_stats"),
            ],
            operation="stats",
        )

    @staticmethod
    def _format_solutions(var_name: str, solutions: list[Any]) -> str:
        if not solutions:
            return "\\text{No solution}"
        if len(solutions) == 1:
            return f"{var_name} = {sp.latex(solutions[0])}"
        formatted = ", ".join(sp.latex(s) for s in solutions)
        return f"{var_name} \\in \\{{{formatted}\\}}"
