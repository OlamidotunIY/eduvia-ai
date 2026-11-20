from fastapi.testclient import TestClient

from eduvia_ai.main import create_app
from eduvia_ai.shared.infrastructure.security import canonical_json


def test_health_endpoint_reports_ok_in_test_mode(test_settings) -> None:
    app = create_app(test_settings, connect_infra=False)
    with TestClient(app) as client:
        response = client.get("/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "eduvia-ai"
    assert body["configured_llm_providers"] == ["mock"]
    assert body["dependencies"]["llm"]["status"] == "ok"


def test_agent_turn_rejects_unauthenticated_request(test_settings) -> None:
    app = create_app(test_settings, connect_infra=False)
    with TestClient(app) as client:
        response = client.post(
            "/v1/agent/turn",
            json={"conversation_id": "conv-1", "message": "Summarize my classes"},
        )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_agent_turn_rejects_conversation_mismatch_and_replay(
    test_settings, peer_header_factory
) -> None:
    app = create_app(test_settings, connect_infra=False)
    payload = {"conversation_id": "conv-other", "message": "List my classrooms"}
    raw_body = canonical_json(payload).encode("utf-8")
    headers = peer_header_factory(
        method="POST",
        path="/v1/agent/turn",
        body=raw_body,
        conversation_id="conv-1",
        jti="jti-mismatch",
    )

    with TestClient(app) as client:
        mismatch = client.post("/v1/agent/turn", content=raw_body, headers=headers)
        assert mismatch.status_code == 403

        replayed = client.post("/v1/agent/turn", content=raw_body, headers=headers)
        assert replayed.status_code == 401
        assert replayed.json()["error"]["code"] == "REPLAY_DETECTED"


def test_agent_turn_declines_out_of_scope_and_answers_valid_eduvia_prompt(
    test_settings, peer_header_factory
) -> None:
    app = create_app(test_settings, connect_infra=False)

    oos_body = canonical_json(
        {"conversation_id": "conv-1", "message": "Give me a bitcoin trading strategy"}
    ).encode("utf-8")
    oos_headers = peer_header_factory(
        method="POST",
        path="/v1/agent/turn",
        body=oos_body,
        conversation_id="conv-1",
        correlation_id="corr-oos",
    )

    valid_body = canonical_json(
        {"conversation_id": "conv-1", "message": "Help me outline today's Algebra lesson plan"}
    ).encode("utf-8")
    valid_headers = peer_header_factory(
        method="POST",
        path="/v1/agent/turn",
        body=valid_body,
        conversation_id="conv-1",
        correlation_id="corr-valid",
    )

    with TestClient(app) as client:
        oos_resp = client.post("/v1/agent/turn", content=oos_body, headers=oos_headers)
        assert oos_resp.status_code == 200
        assert oos_resp.json()["out_of_scope"] is True
        assert oos_resp.headers["X-Correlation-Id"] == "corr-oos"

        ok_resp = client.post("/v1/agent/turn", content=valid_body, headers=valid_headers)
        assert ok_resp.status_code == 200
        ok_json = ok_resp.json()
        assert ok_json["out_of_scope"] is False
        assert ok_json["provider"] == "mock"
        assert ok_json["usage"]["total_tokens"] == 20
        assert ok_resp.headers["X-Correlation-Id"] == "corr-valid"


def test_agent_turn_stream_emits_sse_status_delta_and_done(
    test_settings, peer_header_factory
) -> None:
    app = create_app(test_settings, connect_infra=False)
    body = canonical_json(
        {"conversation_id": "conv-1", "message": "Help me review Geometry board progress"}
    ).encode("utf-8")
    headers = peer_header_factory(
        method="POST",
        path="/v1/agent/turn/stream",
        body=body,
        conversation_id="conv-1",
        correlation_id="corr-stream",
    )

    with TestClient(app) as client:
        resp = client.post("/v1/agent/turn/stream", content=body, headers=headers)

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert "event: status" in resp.text
    assert "event: delta" in resp.text
    assert "event: done" in resp.text

