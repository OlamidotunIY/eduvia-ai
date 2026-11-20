from typing import Any
from urllib.parse import urlencode

import httpx

from eduvia_ai.shared.domain.errors import ExternalServiceError
from eduvia_ai.shared.domain.ports import EduviaBackendPort
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.security import ServiceAuthManager, canonical_json


class NestJsInternalClient(EduviaBackendPort):
    """Pooled HTTP/2 adapter implementing EduviaBackendPort against NestJS `/internal/ai/*`."""

    def __init__(
        self,
        *,
        settings: Settings,
        auth_manager: ServiceAuthManager,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._auth = auth_manager
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=settings.eduvia_backend_internal_url.rstrip("/"),
            http2=settings.eduvia_backend_http2,
            timeout=httpx.Timeout(settings.eduvia_backend_timeout_seconds),
            limits=httpx.Limits(
                max_connections=100,
                max_keepalive_connections=20,
                keepalive_expiry=30.0,
            ),
            headers={"Accept": "application/json"},
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def ping_health(self) -> bool:
        try:
            response = await self._client.get("/health", timeout=3.0)
            return response.status_code < 400
        except httpx.HTTPError:
            return False

    async def get_context(
        self,
        *,
        teacher_context_token: str,
        conversation_id: str,
        correlation_id: str,
        include_workspace_summary: bool = True,
    ) -> dict[str, Any]:
        return await self._request(
            method="GET",
            path="/internal/ai/context",
            query={
                "conversationId": conversation_id,
                "includeWorkspaceSummary": str(include_workspace_summary).lower(),
            },
            teacher_context_token=teacher_context_token,
            correlation_id=correlation_id,
        )

    async def get_tools_catalog(
        self,
        *,
        teacher_context_token: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        return await self._request(
            method="GET",
            path="/internal/ai/tools/catalog",
            teacher_context_token=teacher_context_token,
            correlation_id=correlation_id,
        )

    async def execute_tool(
        self,
        *,
        teacher_context_token: str,
        tool_name: str,
        arguments: dict[str, Any],
        idempotency_key: str,
        correlation_id: str,
        proposal_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "toolName": tool_name,
            "arguments": arguments,
            "idempotencyKey": idempotency_key,
        }
        if proposal_id is not None:
            payload["proposalId"] = proposal_id

        return await self._request(
            method="POST",
            path="/internal/ai/tools/execute",
            json_body=payload,
            teacher_context_token=teacher_context_token,
            correlation_id=correlation_id,
            idempotency_key=idempotency_key,
        )

    async def propose_action(
        self,
        *,
        teacher_context_token: str,
        tool_name: str,
        arguments: dict[str, Any],
        human_summary: str,
        idempotency_key: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        return await self._request(
            method="POST",
            path="/internal/ai/actions/propose",
            json_body={
                "toolName": tool_name,
                "arguments": arguments,
                "humanSummary": human_summary,
                "idempotencyKey": idempotency_key,
            },
            teacher_context_token=teacher_context_token,
            correlation_id=correlation_id,
            idempotency_key=idempotency_key,
        )

    async def append_conversation_message(
        self,
        *,
        teacher_context_token: str,
        conversation_id: str,
        role: str,
        content: str,
        input_mode: str,
        metadata: dict[str, Any] | None = None,
        summary_update: str | None = None,
        idempotency_key: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "role": role,
            "content": content,
            "inputMode": input_mode,
            "metadata": metadata or {},
        }
        if summary_update is not None:
            body["summaryUpdate"] = summary_update

        return await self._request(
            method="POST",
            path=f"/internal/ai/conversations/{conversation_id}/messages",
            json_body=body,
            teacher_context_token=teacher_context_token,
            correlation_id=correlation_id,
            idempotency_key=idempotency_key,
        )

    async def _request(
        self,
        *,
        method: str,
        path: str,
        query: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        teacher_context_token: str | None = None,
        correlation_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        signed_path = f"{path}?{urlencode(query)}" if query else path
        body_bytes = canonical_json(json_body).encode("utf-8") if json_body is not None else b""

        headers = self._auth.sign_outbound_headers(
            method=method,
            path=signed_path,
            body=body_bytes,
            correlation_id=correlation_id,
            teacher_context_token=teacher_context_token,
            idempotency_key=idempotency_key,
        )
        if json_body is not None:
            headers["Content-Type"] = "application/json"

        try:
            response = await self._client.request(
                method=method,
                url=signed_path,
                content=body_bytes if json_body is not None else None,
                headers=headers,
            )
        except httpx.TimeoutException as exc:
            raise ExternalServiceError(
                f"Timed out calling eduvia-backend {method} {path}.",
                status_code=504,
                code="BACKEND_TIMEOUT",
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(
                f"Transport error calling eduvia-backend {method} {path}: {exc}",
                status_code=502,
                code="BACKEND_UNREACHABLE",
            ) from exc

        if response.status_code >= 400:
            raise ExternalServiceError(
                f"eduvia-backend returned HTTP {response.status_code} for {method} {path}.",
                status_code=response.status_code if response.status_code < 500 else 502,
                code="BACKEND_HTTP_ERROR",
                details={"status": response.status_code, "body": response.text[:500]},
            )

        if not response.content:
            return {}
        parsed = response.json()
        return parsed if isinstance(parsed, dict) else {"data": parsed}
