from typing import Any

from fastapi.testclient import TestClient

from eduvia_ai.main import create_app
from eduvia_ai.modules.mathematics.application.use_cases import (
    AnalyzeGraphExpressionUseCase,
    SolveMathExpressionUseCase,
)
from eduvia_ai.modules.mathematics.domain.models import (
    GraphAnalysisRequest,
    MathSolveRequest,
)
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.security import canonical_json


def test_sympy_solves_equations_calculus_and_stats_deterministically() -> None:
    solver = SolveMathExpressionUseCase()

    linear = solver.execute(MathSolveRequest(expression="2x + 5 = 15", operation="solve"))
    assert linear.final_answer_latex == "x = 5"
    assert len(linear.steps) >= 2

    quadratic = solver.execute(
        MathSolveRequest(expression="x^2 - 4x + 3 = 0", operation="solve")
    )
    assert "1" in quadratic.final_answer_latex
    assert "3" in quadratic.final_answer_latex

    deriv = solver.execute(
        MathSolveRequest(expression="x^3 + 2x", operation="differentiate")
    )
    assert "3 x^{2} + 2" in deriv.final_answer_latex

    stats_res = solver.execute(
        MathSolveRequest(expression="10, 20, 30, 40", operation="stats")
    )
    assert "\\mu=25.0" in stats_res.final_answer_latex


def test_sympy_analyzes_quadratic_graph_for_jsxgraph() -> None:
    analyzer = AnalyzeGraphExpressionUseCase()
    res = analyzer.execute(
        GraphAnalysisRequest(
            expression="y = x^2 - 4x + 3",
            tangent_at_x=2.0,
        )
    )
    assert [(p.x, p.y) for p in res.x_intercepts] == [(1.0, 0.0), (3.0, 0.0)]
    assert res.y_intercept is not None
    assert (res.y_intercept.x, res.y_intercept.y) == (0.0, 3.0)
    assert [(p.x, p.y) for p in res.vertices] == [(2.0, -1.0)]
    assert res.axis_of_symmetry == "x = 2.0"
    assert res.tangent_equation is not None


def test_math_http_endpoints_require_service_auth(
    test_settings: Settings,
    peer_header_factory: Any,
) -> None:
    app = create_app(test_settings, connect_infra=False)
    payload = {"expression": "2x + 5 = 15", "operation": "solve"}
    body = canonical_json(payload).encode("utf-8")
    headers = peer_header_factory(
        method="POST",
        path="/v1/math/solve",
        body=body,
        jti="jti-math-1",
    )
    with TestClient(app) as client:
        unauth = client.post("/v1/math/solve", content=body)
        assert unauth.status_code == 401

        resp = client.post("/v1/math/solve", content=body, headers=headers)
        assert resp.status_code == 200
        assert resp.json()["final_answer_latex"] == "x = 5"
