from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, Request

from eduvia_ai.shared.presentation.http.dependencies import verify_service_auth

if TYPE_CHECKING:
    from eduvia_ai.container import AppContainer

router = APIRouter(tags=["observability"])


@router.get("/metrics")
async def get_metrics(
    request: Request,
    _: dict[str, Any] = Depends(verify_service_auth),
) -> dict[str, Any]:
    """Return internal service telemetry and budget-alarm counters."""
    container: AppContainer = request.app.state.container
    return container.metrics.snapshot()
