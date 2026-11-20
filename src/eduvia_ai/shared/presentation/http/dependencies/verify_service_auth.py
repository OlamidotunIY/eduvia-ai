from fastapi import Request

from eduvia_ai.shared.domain.models import ServiceTokenClaims
from eduvia_ai.shared.infrastructure.security import ServiceAuthManager


async def verify_service_auth(request: Request) -> ServiceTokenClaims:
    """Authenticate internal peer using service JWT, timestamp, HMAC, and JTI replay store."""
    auth_manager: ServiceAuthManager = request.app.state.container.service_auth
    body = await request.body()
    path = request.url.path
    if request.url.query:
        path = f"{path}?{request.url.query}"

    return await auth_manager.verify_inbound_request(
        headers=request.headers,
        method=request.method,
        path=path,
        body=body,
    )
