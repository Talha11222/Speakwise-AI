from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.conversation import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Returns basic operational status without exposing internal configuration or secrets."""
    return HealthResponse(
        status="ok",
        service=settings.service_name,
        version=settings.app_version,
    )
