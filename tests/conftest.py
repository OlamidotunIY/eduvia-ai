import time
import uuid
from collections.abc import Callable

import jwt
import pytest
from pydantic import SecretStr

from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.security import (
    TeacherContextVerifier,
    compute_hmac_signature,
)


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        eduvia_backend_internal_url="http://backend.test:3000",
        eduvia_backend_http2=False,
        ai_service_auth_secret=SecretStr("test-service-auth-secret-32-chars!!"),
        ai_service_hmac_secret=SecretStr("test-service-hmac-secret-32-chars!!"),
        ai_teacher_context_secret=SecretStr("test-teacher-ctx-secret-32-chars!!"),
        allow_mock_llm=True,
    )


@pytest.fixture
def peer_header_factory(
    test_settings: Settings,
) -> Callable[..., dict[str, str]]:
    """Create signed inbound headers simulating NestJS (eduvia-backend) calling eduvia-ai."""
    ctx_verifier = TeacherContextVerifier(test_settings)

    def _build(
        *,
        method: str = "POST",
        path: str = "/v1/agent/turn",
        body: bytes = b"",
        teacher_id: str = "teacher-1",
        org_id: str = "org-1",
        conversation_id: str = "conv-1",
        correlation_id: str = "corr-123",
        jti: str | None = None,
        timestamp: int | None = None,
        include_teacher_context: bool = True,
    ) -> dict[str, str]:
        ts = timestamp if timestamp is not None else int(time.time())
        token = jwt.encode(
            {
                "iss": test_settings.ai_expected_peer_issuer,
                "aud": test_settings.ai_service_audience,
                "jti": jti or str(uuid.uuid4()),
                "iat": ts,
                "exp": ts + 60,
            },
            test_settings.ai_service_auth_secret.get_secret_value(),
            algorithm="HS256",
        )
        sig = compute_hmac_signature(
            test_settings.ai_service_hmac_secret.get_secret_value(),
            timestamp=ts,
            method=method,
            path=path,
            body=body,
        )
        headers = {
            "Content-Type": "application/json",
            "X-Eduvia-Service-Auth": token,
            "X-Eduvia-Timestamp": str(ts),
            "X-Eduvia-Signature": sig,
            "X-Correlation-Id": correlation_id,
        }
        if include_teacher_context:
            headers["X-Eduvia-Teacher-Context"] = ctx_verifier.mint(
                teacher_id=teacher_id,
                org_id=org_id,
                conversation_id=conversation_id,
                correlation_id=correlation_id,
                permissions_snapshot=["classrooms:read", "ai:assistant:use"],
            )
        return headers

    return _build
