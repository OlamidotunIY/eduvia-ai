import time

import jwt
from pydantic import BaseModel, Field

from eduvia_ai.core.config import Settings
from eduvia_ai.core.errors import AuthorizationError


class TeacherContextClaims(BaseModel):
    """Authoritative teacher identity and org context minted exclusively by NestJS."""

    teacher_id: str = Field(min_length=1)
    org_id: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    session_id: str | None = None
    correlation_id: str | None = None
    permissions_snapshot: list[str] = Field(default_factory=list)
    billing_tier: str = "unknown"
    iat: int
    exp: int


class TeacherContextVerifier:
    """Verifies short-lived signed delegated teacher context tokens minted by NestJS."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def verify(self, token: str) -> TeacherContextClaims:
        if not token or not token.strip():
            raise AuthorizationError("Missing X-Eduvia-Teacher-Context header.")

        try:
            decoded = jwt.decode(
                token,
                self._settings.ai_teacher_context_secret.get_secret_value(),
                algorithms=["HS256"],
                audience=self._settings.ai_service_audience,
                issuer=self._settings.ai_expected_peer_issuer,
                options={"require": ["teacher_id", "org_id", "conversation_id", "iat", "exp"]},
            )
        except jwt.PyJWTError as exc:
            raise AuthorizationError(f"Invalid delegated teacher context token: {exc}") from exc

        return TeacherContextClaims.model_validate(decoded)

    def mint(
        self,
        *,
        teacher_id: str,
        org_id: str,
        conversation_id: str,
        session_id: str | None = None,
        correlation_id: str | None = None,
        permissions_snapshot: list[str] | None = None,
        billing_tier: str = "standard",
        ttl_seconds: int = 120,
        issuer: str | None = None,
    ) -> str:
        """Helper for tests and local harnesses mimicking NestJS context token minting."""
        now = int(time.time())
        payload = {
            "iss": issuer or self._settings.ai_expected_peer_issuer,
            "aud": self._settings.ai_service_audience,
            "teacher_id": teacher_id,
            "org_id": org_id,
            "conversation_id": conversation_id,
            "session_id": session_id,
            "correlation_id": correlation_id,
            "permissions_snapshot": permissions_snapshot or [],
            "billing_tier": billing_tier,
            "iat": now,
            "exp": now + ttl_seconds,
        }
        return jwt.encode(
            payload,
            self._settings.ai_teacher_context_secret.get_secret_value(),
            algorithm="HS256",
        )
