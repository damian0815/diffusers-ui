"""BSF explorer API (diffusers-ui-fmq.5).

Static inspection endpoints over ``settings.bsf_dir`` runs. GPU-heavy calls
delegate to :class:`backend.bsf.service.BSFService`, whose error types map to
HTTP codes here (409 busy guard is the locked epic policy).
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.bsf.errors import (
    BUSY_DETAIL,
    BSFBusyError,
    BSFError,
    BSFInvalidError,
    BSFNotFoundError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/bsf", tags=["bsf"])


class InspectRequest(BaseModel):
    run_id: str
    model_key: str
    source: str = Field(default="gallery_image", pattern="^(gallery_image|uploaded_image|generate)$")
    image_name: str | None = None       # gallery_image
    image_b64: str | None = None        # uploaded_image
    prompt: str = ""
    negative_prompt: str = ""           # generate only
    seed: int = 42
    t: float = Field(default=0.5, ge=0.05, le=0.95)
    top_n_blocks: int = Field(default=64, ge=1, le=256)
    max_side: int = Field(default=1024, ge=256, le=2048)   # image sources
    width: int = 1024                   # generate
    height: int = 1024                  # generate
    steps: int = Field(default=24, ge=2, le=100)       # generate
    guidance_scale: float = 4.5         # generate


def _service(request: Request):
    service = getattr(request.app.state, "bsf_service", None)
    if service is None:
        raise HTTPException(
            status_code=501,
            detail="BSF explorer is disabled in thin-client mode",
        )
    return service


def _raise_http(exc: BSFError):
    if isinstance(exc, BSFBusyError):
        raise HTTPException(status_code=409, detail=BUSY_DETAIL) from exc
    if isinstance(exc, BSFNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, BSFInvalidError):
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/runs")
async def list_runs(request: Request):
    """Trained BSF runs with checkpoint stats."""
    return {"runs": _service(request).list_runs()}


@router.get("/runs/{run_id}/blocks/{block_id}/patches")
async def block_patches(request: Request, run_id: str, block_id: int):
    """Pre-indexed top-activating dataset patches for one block."""
    try:
        return _service(request).get_block_patches(run_id, block_id)
    except BSFError as exc:
        _raise_http(exc)


@router.get("/runs/{run_id}/thumbs/{filename}")
async def block_thumb(request: Request, run_id: str, filename: str):
    """Serve one indexed thumbnail (path-traversal-safe, jpg only)."""
    try:
        path = _service(request).resolve_thumb_path(run_id, filename)
        return FileResponse(str(path), media_type="image/jpeg")
    except BSFError as exc:
        _raise_http(exc)


@router.post("/inspect")
async def inspect(request: Request, body: InspectRequest):
    """Single-step activation inspection over a gallery/uploaded/generated image."""
    try:
        return await _service(request).inspect(body.model_dump())
    except BSFError as exc:
        _raise_http(exc)
    except Exception as exc:  # noqa: BLE001 — keep GPU-side surprises out of 500 tracebacks
        logger.exception("BSF inspect failed")
        raise HTTPException(status_code=500, detail=f"BSF inspection failed: {exc}") from exc
