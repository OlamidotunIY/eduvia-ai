from fastapi import Request

from eduvia_ai.core.runtime import AppRuntime
from eduvia_ai.integrations.service_auth import ServiceTokenClaims
from eduvia_ai.integrations.teacher_context import TeacherContextClaims


async def verify_service_auth(request: Request) -> ServiceTokenClaims:
    runtime: AppRuntime = request.app.state.runtime
    body = await request.body()
    path = request.url.path
    if request.url.query:
        path = f"{path}?{request.url.query}"
    return await runtime.service_auth.verify_inbound_request(
        headers=request.headers,
        method=request.method,
        path=path,
        body=body,
    )


def require_teacher_context(request: Request) -> TeacherContextClaims:
    runtime: AppRuntime = request.app.state.runtime
    raw = request.headers.get("X-Eduvia-Teacher-Context", "")
    return runtime.teacher_context_verifier.verify(raw)
