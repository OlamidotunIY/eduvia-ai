from fastapi import Request

from eduvia_ai.shared.domain.models import TeacherContextClaims
from eduvia_ai.shared.infrastructure.security import TeacherContextVerifier


async def require_teacher_context(request: Request) -> TeacherContextClaims:
    """Validate and extract the NestJS-signed delegated teacher context token."""
    verifier: TeacherContextVerifier = request.app.state.container.teacher_context_verifier
    raw_token = request.headers.get("x-eduvia-teacher-context", "")
    return verifier.verify(raw_token)
