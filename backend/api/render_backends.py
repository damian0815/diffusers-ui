"""REST API for managing the remote GPU render backend pool (/api/v1/render-backends)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.render_backend.protocol import LifecycleConfig

router = APIRouter(prefix="/api/v1/render-backends", tags=["render-backends"])


class LifecycleBody(BaseModel):
    provider: str = "manual"
    start_cmd: str | None = None
    stop_cmd: str | None = None
    idle_timeout_s: int | None = None


class CreateBackendBody(BaseModel):
    name: str = Field(min_length=1)
    url: str = Field(min_length=1)
    token: str = ""
    enabled: bool = True
    lifecycle: LifecycleBody = Field(default_factory=LifecycleBody)


class UpdateBackendBody(BaseModel):
    name: str | None = None
    url: str | None = None
    token: str | None = None
    enabled: bool | None = None
    lifecycle: LifecycleBody | None = None


def _get_pool(request: Request):
    pool = getattr(request.app.state, "remote_pool", None)
    if pool is None:
        raise HTTPException(
            status_code=503, detail="Remote backend pool is not initialized"
        )
    return pool


@router.get("/")
async def list_render_backends(request: Request) -> dict[str, Any]:
    """List all registered remote render backends with live runtime status."""
    pool = _get_pool(request)
    return pool.pool_status_snapshot()


@router.post("/", status_code=201)
async def add_render_backend(request: Request, body: CreateBackendBody) -> dict[str, Any]:
    """Register a new remote render backend."""
    pool = _get_pool(request)
    url = body.url.strip().rstrip("/")
    if not (url.startswith("http://") or url.startswith("https://")):
        raise HTTPException(
            status_code=422, detail="Backend URL must start with http:// or https://"
        )
    cfg = pool.registry.add(
        name=body.name,
        url=url,
        token=body.token,
        enabled=body.enabled,
        lifecycle=LifecycleConfig(**body.lifecycle.model_dump()),
    )
    await pool._broadcast_pool_status()
    return cfg.to_dict(include_token=False)


@router.patch("/{backend_id}")
async def update_render_backend(
    backend_id: str, request: Request, body: UpdateBackendBody
) -> dict[str, Any]:
    """Update a registered remote render backend (enable/disable, rename, URL, token)."""
    pool = _get_pool(request)
    updates = body.model_dump(exclude_unset=True)
    if "url" in updates and updates["url"] is not None:
        url = str(updates["url"]).strip().rstrip("/")
        if not (url.startswith("http://") or url.startswith("https://")):
            raise HTTPException(
                status_code=422, detail="Backend URL must start with http:// or https://"
            )
        updates["url"] = url
    if "lifecycle" in updates and updates["lifecycle"] is not None:
        updates["lifecycle"] = LifecycleConfig(**updates["lifecycle"])
    try:
        cfg = pool.registry.update(backend_id, **updates)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Backend {backend_id!r} not found")
    await pool._broadcast_pool_status()
    return cfg.to_dict(include_token=False)


@router.delete("/{backend_id}")
async def delete_render_backend(backend_id: str, request: Request) -> dict[str, Any]:
    """Remove a registered remote render backend."""
    pool = _get_pool(request)
    removed = pool.registry.remove(backend_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Backend {backend_id!r} not found")
    await pool._broadcast_pool_status()
    return {"deleted": True, "id": backend_id}


@router.post("/{backend_id}/probe")
async def probe_render_backend(backend_id: str, request: Request) -> dict[str, Any]:
    """Run a live GET /status probe against a registered remote render backend."""
    pool = _get_pool(request)
    try:
        result = await pool.probe_backend_by_id(backend_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Backend {backend_id!r} not found")
    snapshot = pool.pool_status_snapshot()
    backend_row = next(
        (b for b in snapshot["backends"] if b["id"] == backend_id), None
    )
    return {"probe": result, "backend": backend_row}


@router.post("/retry_now")
async def retry_render_backends_now(request: Request) -> dict[str, Any]:
    """Clear all cooldowns and immediately wake the pool's retry backoff loop."""
    pool = _get_pool(request)
    pool.retry_now()
    return pool.pool_status_snapshot()


@router.post("/{backend_id}/unload")
async def unload_render_backend_model(
    backend_id: str, request: Request
) -> dict[str, Any]:
    """Unload the currently loaded model on a specific remote render backend."""
    pool = _get_pool(request)
    if pool.registry.get(backend_id) is None:
        raise HTTPException(status_code=404, detail=f"Backend {backend_id!r} not found")
    unloaded = await pool.unload_model(backend_id=backend_id)
    return {"unloaded": unloaded, "id": backend_id}
