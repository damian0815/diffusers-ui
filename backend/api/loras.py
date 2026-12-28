"""LoRA registry + install/rename/delete endpoints."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.domain import LoRAEntry
from backend.model_registry.lora_registry import LoraNotFoundError

router = APIRouter(prefix="/api/v1/loras", tags=["loras"])

logger = logging.getLogger(__name__)


class InstallLoraBody(BaseModel):
    source: str          # absolute path to a LoRA weight file or its folder
    name: str | None = None
    base: str | None = None


class UpdateLoraBody(BaseModel):
    name: str


def _entry_to_dict(entry: LoRAEntry) -> dict:
    return {
        "key": entry.key,
        "name": entry.name,
        "filename": entry.filename,
        "path": entry.path,
        "base_models": list(entry.base_models),
        "files_missing": not Path(entry.path).is_file(),
    }


@router.get("/")
async def list_loras(request: Request) -> list[dict]:
    """Return all registered LoRAs."""
    registry = request.app.state.lora_registry
    return [_entry_to_dict(e) for e in registry.all()]


@router.post("/install")
async def install_lora(body: InstallLoraBody, request: Request) -> dict:
    """Register a LoRA weight file or folder in-place (without copying).

    Accepts either a weight file or a folder containing
    ``pytorch_lora_weights.safetensors``.
    """
    registry = request.app.state.lora_registry
    try:
        entry = registry.register(body.source, name=body.name, base=body.base)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _entry_to_dict(entry)


@router.patch("/{key}")
async def update_lora(key: str, body: UpdateLoraBody, request: Request) -> dict:
    """Rename a registered LoRA's display name without touching disk files."""
    registry = request.app.state.lora_registry
    try:
        entry = registry.rename(key, body.name)
    except LoraNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _entry_to_dict(entry)


@router.delete("/{key}")
async def delete_lora(key: str, request: Request) -> dict:
    """Deregister a LoRA without deleting files on disk."""
    registry = request.app.state.lora_registry
    try:
        registry.delete(key)
    except LoraNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"deleted": key}
