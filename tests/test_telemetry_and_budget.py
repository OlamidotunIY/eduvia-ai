from typing import Any

from fastapi.testclient import TestClient

from eduvia_ai.main import create_app
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.observability import MetricsCollector


def test_metrics_collector_tracks_latency_tokens_and_budget_warnings() -> None:
    collector = MetricsCollector(
        latency_warn_ms=1000.0,
        cost_warn_usd=0.02,
        token_warn_threshold=5000,
    )
    collector.record_turn(
        latency_ms=120.0,
        total_tokens=200,
        estimated_cost_usd=0.001,
        out_of_scope=False,
        org_id="org-1",
    )
    collector.record_turn(
        latency_ms=1500.0,
        total_tokens=6000,
        estimated_cost_usd=0.03,
        out_of_scope=True,
        org_id="org-1",
        correlation_id="corr-warn",
    )
    collector.record_error()

    snap = collector.snapshot()
    assert snap["total_turns"] == 2
    assert snap["out_of_scope_turns"] == 1
    assert snap["error_turns"] == 1
    assert snap["total_tokens"] == 6200
    assert snap["budget_warnings_emitted"] == 1
    assert snap["p95_latency_ms"] >= 1500.0


def test_metrics_endpoint_requires_service_auth_and_returns_snapshot(
    test_settings: Settings,
    peer_header_factory: Any,
) -> None:
    app = create_app(test_settings, connect_infra=False)
    headers = peer_header_factory(
        method="GET",
        path="/v1/metrics",
        body=b"",
        jti="jti-metrics-1",
    )
    with TestClient(app) as client:
        app.state.container.metrics.record_turn(
            latency_ms=42.5,
            total_tokens=150,
            estimated_cost_usd=0.0005,
            out_of_scope=False,
            org_id="org-1",
        )
        unauth_resp = client.get("/v1/metrics")
        assert unauth_resp.status_code == 401

        resp = client.get("/v1/metrics", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_turns"] == 1
        assert body["total_tokens"] == 150
