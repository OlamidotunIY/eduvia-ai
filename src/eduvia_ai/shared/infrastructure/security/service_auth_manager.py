import time
import uuid
from collections.abc import Mapping

import jwt

from eduvia_ai.shared.domain.errors import AuthenticationError, ReplayDetectedError
from eduvia_ai.shared.domain.models import ServiceTokenClaims
from eduvia_ai.shared.domain.ports import ReplayStore
from eduvia_ai.shared.infrastructure.config import Settings
from eduvia_ai.shared.infrastructure.security.canonical_hashing import (
    compute_hmac_signature,
    verify_hmac_signature,
)
from eduvia_ai.shared.infrastructure.security.in_memory_replay_store import InMemoryReplayStore


class ServiceAuthManager:
    """Handles NestJS <-> Python mutual service JWT + HMAC signing and replay checks."""

    def __init__(self, settings: Settings, replay_store: ReplayStore | None = None) -> None:
        self._settings = settings
        self._replay_store: ReplayStore = replay_store or InMemoryReplayStore()

    def set_replay_store(self, replay_store: ReplayStore) -> None:
        self._replay_store = replay_store

    def mint_outbound_service_jwt(self, audience: str | None = None) -> str:
        now = int(time.time())
        payload = {
            "iss": self._settings.ai_service_issuer,
            "aud": audience or self._settings.ai_backend_audience,
            "jti": str(uuid.uuid4()),
            "iat": now,
            "exp": now + self._settings.ai_service_jwt_ttl_seconds,
        }
        return jwt.encode(
            payload,
            self._settings.ai_service_auth_secret.get_secret_value(),
            algorithm="HS256",
        )

    def sign_outbound_headers(
        self,
        *,
        method: str,
        path: str,
        body: bytes = b"",
        correlation_id: str | None = None,
        teacher_context_token: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, str]:
        timestamp = int(time.time())
        service_jwt = self.mint_outbound_service_jwt()
        signature = compute_hmac_signature(
            self._settings.ai_service_hmac_secret.get_secret_value(),
            timestamp=timestamp,
            method=method,
            path=path,
            body=body,
        )
        headers: dict[str, str] = {
            "X-Eduvia-Service-Auth": service_jwt,
            "X-Eduvia-Timestamp": str(timestamp),
            "X-Eduvia-Signature": signature,
        }
        if correlation_id:
            headers["X-Correlation-Id"] = correlation_id
        if teacher_context_token:
            headers["X-Eduvia-Teacher-Context"] = teacher_context_token
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    async def verify_inbound_request(
        self,
        *,
        headers: Mapping[str, str],
        method: str,
        path: str,
        body: bytes,
    ) -> ServiceTokenClaims:
        normalized = {k.lower(): v for k, v in headers.items()}
        raw_jwt = normalized.get("x-eduvia-service-auth")
        raw_ts = normalized.get("x-eduvia-timestamp")
        raw_sig = normalized.get("x-eduvia-signature")

        if not raw_jwt or not raw_ts or not raw_sig:
            raise AuthenticationError("Missing required service authentication headers.")

        try:
            timestamp = int(raw_ts)
        except ValueError as exc:
            raise AuthenticationError("Invalid X-Eduvia-Timestamp header.") from exc

        skew = abs(int(time.time()) - timestamp)
        if skew > self._settings.ai_signature_max_skew_seconds:
            raise AuthenticationError("Service request timestamp outside allowed replay window.")

        try:
            decoded = jwt.decode(
                raw_jwt,
                self._settings.ai_service_auth_secret.get_secret_value(),
                algorithms=["HS256"],
                audience=self._settings.ai_service_audience,
                issuer=self._settings.ai_expected_peer_issuer,
                options={"require": ["iss", "aud", "jti", "iat", "exp"]},
            )
        except jwt.PyJWTError as exc:
            raise AuthenticationError(f"Invalid service JWT: {exc}") from exc

        claims = ServiceTokenClaims.model_validate(decoded)

        if not verify_hmac_signature(
            self._settings.ai_service_hmac_secret.get_secret_value(),
            signature=raw_sig,
            timestamp=timestamp,
            method=method,
            path=path,
            body=body,
        ):
            raise AuthenticationError("Service request HMAC signature mismatch.")

        is_fresh = await self._replay_store.mark_used_if_fresh(
            claims.jti,
            ttl_seconds=self._settings.ai_replay_ttl_seconds,
        )
        if not is_fresh:
            raise ReplayDetectedError()

        return claims
