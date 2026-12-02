import hashlib
import hmac
import json
import time
import uuid
from collections.abc import Mapping
from typing import Any

import jwt
from pydantic import BaseModel

from eduvia_ai.core.config import Settings
from eduvia_ai.core.errors import AuthenticationError, ReplayDetectedError
from eduvia_ai.integrations.replay_store import ReplayStoreProtocol


class ServiceTokenClaims(BaseModel):
    iss: str
    aud: str
    jti: str
    iat: int
    exp: int


def canonical_json(data: Any) -> str:
    """Deterministic JSON serialization matching canonical SHA-256 hashing across services."""
    return json.dumps(data, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def sha256_hex(payload: str | bytes) -> str:
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    return hashlib.sha256(raw).hexdigest()


def compute_hmac_signature(
    secret: str,
    timestamp: int,
    method: str,
    path: str,
    body: bytes,
) -> str:
    body_hash = sha256_hex(body)
    canonical_payload = f"{timestamp}.{method.upper()}.{path}.{body_hash}"
    return hmac.new(
        secret.encode("utf-8"),
        canonical_payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_hmac_signature(
    secret: str,
    signature: str,
    timestamp: int,
    method: str,
    path: str,
    body: bytes,
) -> bool:
    expected = compute_hmac_signature(secret, timestamp, method, path, body)
    return hmac.compare_digest(expected, signature)


class ServiceAuthManager:
    """Handles NestJS <-> Python mutual service JWT + HMAC signing and replay checks."""

    def __init__(
        self,
        settings: Settings,
        replay_store: ReplayStoreProtocol | None = None,
    ) -> None:
        self._settings = settings
        self._replay_store = replay_store

    def set_replay_store(self, replay_store: ReplayStoreProtocol) -> None:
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

        if self._replay_store is None:
            raise AuthenticationError("Redis replay store is not initialized.")

        is_fresh = await self._replay_store.mark_used_if_fresh(
            claims.jti,
            ttl_seconds=self._settings.ai_replay_ttl_seconds,
        )
        if not is_fresh:
            raise ReplayDetectedError()

        return claims
