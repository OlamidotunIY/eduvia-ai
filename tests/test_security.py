import time

import pytest

from eduvia_ai.shared.domain.errors import (
    AuthenticationError,
    AuthorizationError,
    ReplayDetectedError,
)
from eduvia_ai.shared.infrastructure.security import (
    InMemoryReplayStore,
    ServiceAuthManager,
    TeacherContextVerifier,
    canonical_json,
)


def test_canonical_json_is_key_order_independent() -> None:
    a = canonical_json({"b": 2, "a": {"y": True, "x": [1, 2]}})
    b = canonical_json({"a": {"x": [1, 2], "y": True}, "b": 2})
    assert a == b == '{"a":{"x":[1,2],"y":true},"b":2}'


async def test_verify_inbound_request_accepts_valid_and_blocks_replay(
    test_settings, peer_header_factory
) -> None:
    manager = ServiceAuthManager(test_settings, replay_store=InMemoryReplayStore())
    body = b'{"conversation_id":"conv-1","message":"List my classrooms"}'
    headers = peer_header_factory(
        method="POST",
        path="/v1/agent/turn",
        body=body,
        jti="jti-unique-1",
    )

    claims = await manager.verify_inbound_request(
        headers=headers,
        method="POST",
        path="/v1/agent/turn",
        body=body,
    )
    assert claims.jti == "jti-unique-1"
    assert claims.iss == "eduvia-backend"

    with pytest.raises(ReplayDetectedError):
        await manager.verify_inbound_request(
            headers=headers,
            method="POST",
            path="/v1/agent/turn",
            body=body,
        )


async def test_verify_inbound_request_rejects_tampered_body(
    test_settings, peer_header_factory
) -> None:
    manager = ServiceAuthManager(test_settings, replay_store=InMemoryReplayStore())
    original_body = b'{"message":"Original"}'
    headers = peer_header_factory(method="POST", path="/v1/agent/turn", body=original_body)

    with pytest.raises(AuthenticationError, match="HMAC signature mismatch"):
        await manager.verify_inbound_request(
            headers=headers,
            method="POST",
            path="/v1/agent/turn",
            body=b'{"message":"Tampered"}',
        )


async def test_verify_inbound_request_rejects_stale_timestamp(
    test_settings, peer_header_factory
) -> None:
    manager = ServiceAuthManager(test_settings, replay_store=InMemoryReplayStore())
    stale_ts = int(time.time()) - 120
    headers = peer_header_factory(method="GET", path="/v1/health", body=b"", timestamp=stale_ts)

    with pytest.raises(AuthenticationError, match="replay window"):
        await manager.verify_inbound_request(
            headers=headers,
            method="GET",
            path="/v1/health",
            body=b"",
        )


def test_teacher_context_verifier(test_settings) -> None:
    verifier = TeacherContextVerifier(test_settings)
    token = verifier.mint(
        teacher_id="t-1",
        org_id="org-9",
        conversation_id="conv-7",
        permissions_snapshot=["classrooms:read"],
    )
    claims = verifier.verify(token)
    assert claims.teacher_id == "t-1"
    assert claims.org_id == "org-9"
    assert claims.conversation_id == "conv-7"

    with pytest.raises(AuthorizationError):
        verifier.verify("not-a-valid-jwt")
