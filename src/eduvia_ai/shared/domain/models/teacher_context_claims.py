from pydantic import BaseModel, Field


class TeacherContextClaims(BaseModel):
    """Authoritative teacher identity & org context minted exclusively by NestJS."""

    teacher_id: str = Field(min_length=1)
    org_id: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    session_id: str | None = None
    correlation_id: str | None = None
    permissions_snapshot: list[str] = Field(default_factory=list)
    billing_tier: str = "unknown"
    iat: int
    exp: int
