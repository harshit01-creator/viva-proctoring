"""Router status API endpoint exposing live metrics and recent routing decisions."""

from fastapi import APIRouter, Depends

from app.auth import require_instructor
from app.router import default_router
from app.schemas import RouterStatusResponse

router = APIRouter(prefix="/router", tags=["router"])


@router.get("/status", response_model=RouterStatusResponse, dependencies=[Depends(require_instructor)])
def get_router_status() -> RouterStatusResponse:
    """Return current resource metrics and the last 20 routing decisions."""
    return RouterStatusResponse.model_validate(default_router.get_status())
