from __future__ import annotations

import logging
import traceback

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.workspaces.manager import (
    WorkspaceBusyError,
    WorkspaceManager,
    WorkspaceNeedsInitError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/workspaces", tags=["workspaces"])


def _internal_error_response(exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error in workspaces API")
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        },
    )


class WorkspaceInspectRequest(BaseModel):
    path: str


class WorkspaceSwitchRequest(BaseModel):
    path: str
    name: str | None = None
    create_if_missing: bool = False


class WorkspaceRenameRequest(BaseModel):
    path: str
    name: str


def _get_manager(request: Request) -> WorkspaceManager:
    return request.app.state.workspace_manager


@router.get("/")
async def list_workspaces(request: Request):
    """Return the active workspace and all remembered workspaces."""
    return await _get_manager(request).list_workspaces()


@router.post("/inspect")
async def inspect_workspace(body: WorkspaceInspectRequest, request: Request):
    """Check whether a folder exists and contains an initialized gallery.db."""
    try:
        return await _get_manager(request).inspect(body.path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/switch")
async def switch_workspace(body: WorkspaceSwitchRequest, request: Request):
    """Hot-swap the active gallery database and images directory to *body.path*."""
    try:
        return await _get_manager(request).switch(
            body.path,
            name=body.name,
            create_if_missing=body.create_if_missing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except WorkspaceNeedsInitError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
                "code": "needs_init",
                "path": exc.path,
            },
        )
    except WorkspaceBusyError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
                "code": "busy",
            },
        )
    except Exception as exc:
        return _internal_error_response(exc)


@router.patch("/")
async def rename_workspace(body: WorkspaceRenameRequest, request: Request):
    """Update the display name of a saved workspace."""
    try:
        entry = _get_manager(request).rename(body.path, body.name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Workspace {body.path!r} not found.")
    return entry.to_dict()


@router.delete("/")
async def remove_workspace(request: Request, path: str = Query(...)):
    """Remove a saved workspace from the remembered list (never deletes files)."""
    try:
        removed = _get_manager(request).remove(path)
    except WorkspaceBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if not removed:
        raise HTTPException(status_code=404, detail=f"Workspace {path!r} not found.")
    return {"removed": path}
