from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from backend.sync.client import SyncRemoteError
from backend.sync.service import SyncConflictError, SyncService

router = APIRouter(prefix="/api/v1/sync", tags=["sync"])


class SyncMatchFoldersRequest(BaseModel):
    pattern: str


class SyncPreviewRequest(BaseModel):
    source_url: str
    source_type: Literal["url", "folder"] = "url"
    folder_paths: list[str] | None = None


class SyncStartRequest(BaseModel):
    source_url: str
    source_type: Literal["url", "folder"] = "url"
    board_ids: list[str] | None = None
    folder_paths: list[str] | None = None
    sync_starred: bool = True


def _get_service(request: Request) -> SyncService:
    return request.app.state.sync_service


@router.get("/status")
async def get_sync_status(request: Request):
    """Return the current sync job status."""
    return _get_service(request).status().to_dict()


@router.get("/sources")
async def list_sync_sources(request: Request):
    """Return remembered Source B URLs ordered by most recently used."""
    sources = _get_service(request).list_sources()
    return {"sources": [s.to_dict() for s in sources]}


@router.delete("/sources")
async def delete_sync_source(
    request: Request,
    url: str = Query(...),
    source_type: Literal["url", "folder"] | None = Query(default=None),
):
    """Remove a remembered sync source URL or folder path."""
    removed = _get_service(request).remove_source(url, source_type=source_type)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Sync source {url!r} not found.")
    return {"removed": url}


@router.post("/match-folders")
async def match_sync_folders(body: SyncMatchFoldersRequest, request: Request):
    """Resolve a literal folder path or regex pattern to matching directories."""
    service = _get_service(request)
    try:
        result = await service.match_folders(body.pattern)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except SyncRemoteError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return result.to_dict()


@router.post("/preview")
async def preview_sync(body: SyncPreviewRequest, request: Request):
    """Inspect a remote instance or local folder and return an additive sync preview."""
    service = _get_service(request)
    try:
        preview = await service.preview(
            body.source_url,
            source_type=body.source_type,
            folder_paths=body.folder_paths,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except SyncRemoteError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return preview.to_dict()


@router.post("/start", status_code=202)
async def start_sync(body: SyncStartRequest, request: Request):
    """Start an additive sync/import job in the background."""
    service = _get_service(request)
    try:
        status = await service.start(
            body.source_url,
            board_ids=body.board_ids,
            source_type=body.source_type,
            folder_paths=body.folder_paths,
            sync_starred=body.sync_starred,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except SyncConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return status.to_dict()


@router.post("/pause")
async def pause_sync(request: Request):
    """Pause the currently running sync job."""
    service = _get_service(request)
    try:
        status = await service.pause()
    except SyncConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return status.to_dict()


@router.post("/resume")
async def resume_sync(request: Request):
    """Resume a paused sync job."""
    service = _get_service(request)
    try:
        status = await service.resume()
    except SyncConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return status.to_dict()


@router.post("/stop")
async def stop_sync(request: Request):
    """Stop a running or paused sync job cleanly."""
    service = _get_service(request)
    try:
        status = await service.stop()
    except SyncConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return status.to_dict()
