import httpx
import pytest
import respx

from eduvia_ai.shared.domain.errors import ExternalServiceError
from eduvia_ai.shared.infrastructure.clients import NestJsInternalClient
from eduvia_ai.shared.infrastructure.security import (
    ServiceAuthManager,
    verify_hmac_signature,
)


@respx.mock
async def test_nestjs_client_signs_and_forwards_headers(test_settings) -> None:
    auth_manager = ServiceAuthManager(test_settings)
    client = NestJsInternalClient(settings=test_settings, auth_manager=auth_manager)

    route = respx.post("http://backend.test:3000/internal/ai/tools/execute").mock(
        return_value=httpx.Response(
            200,
            json={"status": "completed", "executionId": "exec-1", "data": {"classrooms": []}},
        )
    )

    result = await client.execute_tool(
        teacher_context_token="teacher.jwt.token",
        tool_name="get_my_classrooms",
        arguments={"limit": 10},
        idempotency_key="idem-123",
        correlation_id="corr-xyz",
    )
    await client.aclose()

    assert result["executionId"] == "exec-1"
    assert route.called
    sent_request = route.calls[0].request
    assert sent_request.headers["X-Eduvia-Teacher-Context"] == "teacher.jwt.token"
    assert sent_request.headers["Idempotency-Key"] == "idem-123"
    assert sent_request.headers["X-Correlation-Id"] == "corr-xyz"
    assert verify_hmac_signature(
        test_settings.ai_service_hmac_secret.get_secret_value(),
        signature=sent_request.headers["X-Eduvia-Signature"],
        timestamp=int(sent_request.headers["X-Eduvia-Timestamp"]),
        method="POST",
        path="/internal/ai/tools/execute",
        body=sent_request.content,
    )


@respx.mock
async def test_nestjs_client_maps_http_and_timeout_errors(test_settings) -> None:
    auth_manager = ServiceAuthManager(test_settings)
    client = NestJsInternalClient(settings=test_settings, auth_manager=auth_manager)

    respx.get("http://backend.test:3000/internal/ai/tools/catalog").mock(
        return_value=httpx.Response(403, json={"message": "Forbidden"})
    )

    with pytest.raises(ExternalServiceError) as exc_info:
        await client.get_tools_catalog(
            teacher_context_token="ctx",
            correlation_id="corr-1",
        )
    assert exc_info.value.status_code == 403

    respx.get("http://backend.test:3000/internal/ai/tools/catalog").mock(
        side_effect=httpx.ReadTimeout("timed out")
    )
    with pytest.raises(ExternalServiceError) as timeout_info:
        await client.get_tools_catalog(
            teacher_context_token="ctx",
            correlation_id="corr-2",
        )
    assert timeout_info.value.status_code == 504
    await client.aclose()
