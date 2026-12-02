import pytest
from pydantic import ValidationError

from eduvia_ai.core.config import Settings
from eduvia_ai.core.errors import AuthenticationError, AuthorizationError, ReplayDetectedError
from eduvia_ai.integrations.service_auth import ServiceAuthManager, canonical_json
from eduvia_ai.integrations.teacher_context import TeacherContextVerifier


def test_production_rejects_default_secrets() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env="production")


def test_production_accepts_strong_secrets_and_real_key() -> None:
    cfg = Settings(
        app_env="production",
        ai_service_auth_secret="a" * 40,
        ai_service_hmac_secret="b" * 40,
        ai_teacher_context_secret="c" * 40,
        gemini_api_key="real-gemini-key",
    )
    assert cfg.is_production_like is True


@pytest.mark.asyncio
async def test_service_auth_sign_verify_and_redis_replay(
    test_settings: Settings,
    service_auth: ServiceAuthManager,
) -> None:
    backend_signer = ServiceAuthManager(
        test_settings.model_copy(
            update={
                "ai_service_issuer": test_settings.ai_expected_peer_issuer,
                "ai_backend_audience": test_settings.ai_service_audience,
            }
        )
    )
    body = canonical_json({"hello": "eduvia"}).encode("utf-8")
    headers = backend_signer.sign_outbound_headers(
        method="POST",
        path="/v1/agent/turn",
        body=body,
    )

    claims = await service_auth.verify_inbound_request(
        headers=headers,
        method="POST",
        path="/v1/agent/turn",
        body=body,
    )
    assert claims.iss == "eduvia-backend"

    with pytest.raises(ReplayDetectedError):
        await service_auth.verify_inbound_request(
            headers=headers,
            method="POST",
            path="/v1/agent/turn",
            body=body,
        )

    with pytest.raises(AuthenticationError):
        await service_auth.verify_inbound_request(
            headers=headers,
            method="POST",
            path="/v1/agent/turn",
            body=b"tampered",
        )


def test_teacher_context_mint_and_verify(teacher_verifier: TeacherContextVerifier) -> None:
    token = teacher_verifier.mint(
        teacher_id="teacher-1",
        org_id="org-1",
        conversation_id="conv-1",
        permissions_snapshot=["ai:assistant:use"],
    )
    claims = teacher_verifier.verify(token)
    assert claims.teacher_id == "teacher-1"
    assert claims.org_id == "org-1"

    with pytest.raises(AuthorizationError):
        teacher_verifier.verify("invalid.jwt.token")
