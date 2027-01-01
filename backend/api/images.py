from __future__ import annotations

import asyncio
import json
from io import BytesIO
from pathlib import Path
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image as PILImage
from pydantic import BaseModel

from backend.config import settings
from backend.gallery.compare import validation_error_fields
from backend.gallery.db import get_session
from backend.gallery.service import GalleryService, GalleryNotFoundError, ImageNotFoundError

router = APIRouter(prefix="/api/v1/images", tags=["images"])


class MoveImagesRequest(BaseModel):
    image_names: list[str]
    source_board_id: str
    target_board_id: str


@router.post("/move")
async def move_images(body: MoveImagesRequest, request: Request, session=Depends(get_session)):
    """Move a set of images to a different gallery."""
    service = GalleryService(session)
    try:
        count = await service.move_images(body.image_names, body.target_board_id)
    except GalleryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    source_latest = await service.get_latest_image_in_gallery(body.source_board_id)
    target_latest = await service.get_latest_image_in_gallery(body.target_board_id)
    await request.app.state.broadcaster.broadcast_event("images_moved", {
        "image_names": body.image_names,
        "source_board_id": body.source_board_id,
        "target_board_id": body.target_board_id,
        "source_latest_image": source_latest,
        "target_latest_image": target_latest,
    })
    return {
        "moved": count,
        "target_board_id": body.target_board_id,
        "source_latest_image": source_latest,
        "target_latest_image": target_latest,
    }


@router.get("/names")
async def list_image_names(board_id: str, session=Depends(get_session)):
    """Return all image names in a gallery."""
    service = GalleryService(session)
    names = await service.list_image_names(board_id)
    return {"image_names": names}


@router.get("/comparison_models")
async def comparison_models(request: Request, session=Depends(get_session)):
    """Candidate model list for the gallery compare-mode "Models" group (§3.2).

    Registered models first (registry iteration order = insertion order in
    models.json = the only "added" signal; ModelEntry has no timestamp), then
    a dimmed tail of model_keys that still have images but were deleted from
    the registry ("removed"), ordered by most recent image.

    Exists beside GET /api/v2/models/ because that route lists the registry
    only — no per-model image counts and no DB orphans.
    """
    service = GalleryService(session)
    stats = await service.model_image_stats()

    registry = request.app.state.registry
    models: list[dict] = []
    by_key: dict[str, dict] = {}
    for entry in registry.all():
        if entry.kind == "lora":
            continue  # LoRAs never render images; merges do, so they stay
        stat = stats.get(entry.key)
        row = {
            "model_key": entry.key,
            "model_name": entry.name,  # registry name is rename-proof
            "registered": True,
            "image_count": stat["image_count"] if stat else 0,
            "last_used": stat["last_used"] if stat else None,
        }
        by_key[entry.key] = row
        models.append(row)

    # Orphan tail: keys with images but absent from the registry, newest first.
    # If an orphan resolves to a registered model via alias/name/HF ID, fold its
    # stats into that registered model row instead of duplicating it.
    orphan_keys = [k for k in stats if k not in by_key]
    orphan_keys.sort(key=lambda k: stats[k]["last_used"] or "", reverse=True)
    resolve_any = getattr(registry, "resolve_any", None)
    for key in orphan_keys:
        stat = stats[key]
        matched = resolve_any(key, stat["model_name"]) if callable(resolve_any) else None
        if matched is not None and matched.key in by_key:
            target = by_key[matched.key]
            target["image_count"] += stat["image_count"]
            if stat["last_used"] and (
                not target["last_used"] or stat["last_used"] > target["last_used"]
            ):
                target["last_used"] = stat["last_used"]
            continue
        models.append({
            "model_key": key,
            "model_name": stat["model_name"],
            "registered": False,
            "image_count": stat["image_count"],
            "last_used": stat["last_used"],
        })

    return {"models": models}


@router.get("/compare")
async def compare_images(
    reference: str,
    fields: list[str] = Query(
        default=["prompt", "negative_prompt", "seed", "width", "height", "cfg"]
    ),
    models: list[str] = Query(default=[]),
    offset: int = 0,
    limit: int = 50,
    session=Depends(get_session),
):
    """All images (any board) whose identity hash equals the reference's (§4.3).

    Identity = SHA-256 of the canonical JSON of the checked `fields` (§3.4),
    restricted to `models` model_keys (empty ⇒ no model restriction). Ordered
    by submission serial desc, paginated — response mirrors GET /api/v1/images/
    so the frontend grid code is shared, plus comparison_hash/fields, and items
    carry board_id/board_name because results span all boards.
    """
    unknown = validation_error_fields(fields)
    if unknown:
        raise HTTPException(
            status_code=400, detail=f"unknown comparison fields: {', '.join(unknown)}"
        )

    service = GalleryService(session)
    record = await service.get_image(reference)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Image {reference!r} not found")

    items, total, ref_hash = await service.list_matching_images(
        reference=record, fields=fields, model_keys=models, offset=offset, limit=limit,
    )
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [_comparison_item_to_dict(r) for r in items],
        "comparison_hash": ref_hash,
        "fields": fields,
    }


@router.get("/search")
async def search_images(
    q: str = "",
    offset: int = 0,
    limit: int = 50,
    sort_by: str = "request_serial_number",
    sort_dir: str = "desc",
    starred_first: bool = False,
    session=Depends(get_session),
):
    """Global prompt search across all boards.

    Response mirrors GET /api/v1/images/compare (paginated items carrying
    board_id and board_name) so the gallery sidebar reuses the same grid.
    """
    service = GalleryService(session)
    items, total = await service.search_images_by_prompt(
        query_text=q,
        offset=offset,
        limit=limit,
        sort_by=sort_by,
        sort_dir=sort_dir,
        starred_first=starred_first,
    )
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [_comparison_item_to_dict(r) for r in items],
    }


def _media_type_for(path: Path) -> str:
    """Map a stored media file's extension to a response MIME type."""
    suffix = path.suffix.lower()
    if suffix == ".mp4":
        return "video/mp4"
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    return "image/png"


@router.get("/i/{image_name}/full")
async def get_image_full(image_name: str):
    """Serve the raw image or video file."""
    path = settings.images_dir / image_name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Image {image_name!r} not found")
    return FileResponse(str(path), media_type=_media_type_for(path))


@router.get("/i/{image_name}/thumbnail")
async def get_thumbnail(image_name: str):
    """Serve the thumbnail image (or middle-frame poster JPEG/PNG for .mp4)."""
    req_path = Path(image_name)
    if req_path.suffix.lower() == ".mp4":
        for ext in (".jpg", ".png"):
            candidate = settings.thumbnails_dir / f"{req_path.stem}{ext}"
            if candidate.exists():
                return FileResponse(str(candidate), media_type=_media_type_for(candidate))
        raise HTTPException(status_code=404, detail=f"Thumbnail for {image_name!r} not found")
    path = settings.thumbnails_dir / image_name
    if not path.exists():
        # Fall back to the full image if thumbnail is missing
        path = settings.images_dir / image_name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Thumbnail for {image_name!r} not found")
    return FileResponse(str(path), media_type=_media_type_for(path))


@router.get("/i/{image_name}/metadata")
async def get_image_metadata(image_name: str, session=Depends(get_session)):
    """Return the stored metadata for an image."""
    service = GalleryService(session)
    record = await service.get_image(image_name)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Image {image_name!r} not found")
    return _image_record_to_dict(record)


@router.get("/i/{image_name}/gallery")
async def get_image_gallery(image_name: str, session=Depends(get_session)):
    """Return the gallery (board) info for an image."""
    service = GalleryService(session)
    record = await service.get_image_with_gallery(image_name)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Image {image_name!r} not found")
    gallery = record.gallery
    return {"board_id": gallery.board_id if gallery else None, "board_name": gallery.name if gallery else None}


@router.delete("/i/{image_name}")
async def delete_image(image_name: str, request: Request, session=Depends(get_session)):
    """Delete an image record and its files from disk."""
    service = GalleryService(session)
    try:
        board_id = await service.delete_image(image_name)
    except ImageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    latest_image = await service.get_latest_image_in_gallery(board_id) if board_id else None
    await request.app.state.broadcaster.broadcast_event(
        "image_deleted",
        {
            "image_name": image_name,
            "board_id": board_id,
            "latest_image": latest_image,
            "latest_image_name": latest_image,
        },
    )
    return {"deleted": image_name, "board_id": board_id, "latest_image": latest_image}


@router.patch("/i/{image_name}/star")
async def set_star(image_name: str, starred: bool, session=Depends(get_session)):
    """Toggle the starred flag on an image."""
    service = GalleryService(session)
    try:
        record = await service.set_starred(image_name, starred)
    except ImageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return _image_record_to_dict(record)


@router.patch("/i/{image_name}/bookmark")
async def set_bookmark(image_name: str, bookmarked: bool, session=Depends(get_session)):
    """Toggle the explicit bookmark flag on an image.

    ``bookmarked`` is independent of ``starred`` (which means "high quality").
    No WebSocket broadcast — same precedent as /star; the local UI updates
    itself and cross-tab staleness is acceptable.
    """
    service = GalleryService(session)
    try:
        record = await service.set_bookmarked(image_name, bookmarked)
    except ImageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return _image_record_to_dict(record)


@router.get("/bookmarks")
async def list_bookmarks(board_id: str, session=Depends(get_session)):
    """Explicit bookmarks of one board plus its implicit last-viewed image.

    Response: ``{"last_viewed": <image dict> | null, "items": [<image dict>, ...]}``
    with items ordered by request serial desc (nulls last), then created desc.

    Contract: ``last_viewed`` may ALSO be explicitly bookmarked — it is then
    returned in both places; the client de-duplicates when building dropdown
    rows. This keeps the two concepts independent.
    """
    service = GalleryService(session)
    try:
        last_viewed = await service.get_last_image(board_id)
        items = await service.list_bookmarked_images(board_id)
    except GalleryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {
        "last_viewed": _image_record_to_dict(last_viewed) if last_viewed else None,
        "items": [_image_record_to_dict(r) for r in items],
    }


@router.put("/i/{image_name}/last-viewed")
async def set_last_viewed(image_name: str, session=Depends(get_session)):
    """Record ``image_name`` as the last-viewed image of the board it lives on.

    The board is derived server-side from the image, so a selection made from
    the queue viewer records against the image's own board. When the image has
    no gallery there is nothing to point at — still 200 with ``board_id: null``.
    The response is the image dict plus ``board_id`` so the frontend can store
    it directly as its last-viewed row. No broadcast: navigation state must
    not yank other tabs around.
    """
    service = GalleryService(session)
    try:
        record = await service.set_last_image(image_name)
    except ImageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if record is None:
        # Image exists but lives on no board — set_last_image returns None.
        record = await service.get_image(image_name)
        payload = _image_record_to_dict(record)
        payload["board_id"] = None
        return payload
    payload = _image_record_to_dict(record)
    payload["board_id"] = record.gallery.board_id
    return payload


@router.post("/i/{image_name}/tags/{tag_name}")
async def add_tag(image_name: str, tag_name: str, session=Depends(get_session)):
    """Add a tag to an image."""
    service = GalleryService(session)
    try:
        record = await service.add_tag(image_name, tag_name)
    except ImageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return _image_record_to_dict(record)


@router.delete("/i/{image_name}/tags/{tag_name}")
async def remove_tag(image_name: str, tag_name: str, session=Depends(get_session)):
    """Remove a tag from an image."""
    service = GalleryService(session)
    try:
        record = await service.remove_tag(image_name, tag_name)
    except ImageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return _image_record_to_dict(record)

@router.get("/")
async def list_images(
    board_id: str,
    search: str | None = None,
    starred_only: bool = False,
    offset: int = 0,
    limit: int = 50,
    sort_by: str = "request_serial_number",
    sort_dir: str = "desc",
    starred_first: bool = False,
    session=Depends(get_session),
):
    """Return a paginated list of image records plus the total matching count."""
    service = GalleryService(session)
    records = await service.list_images(
        board_id=board_id,
        search=search,
        starred_only=starred_only,
        offset=offset,
        limit=limit,
        sort_by=sort_by,
        sort_dir=sort_dir,
        starred_first=starred_first,
    )
    total = await service.count_images(
        board_id=board_id,
        search=search,
        starred_only=starred_only,
    )
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [_image_record_to_dict(r) for r in records],
    }

@router.post("/upload-source")
async def upload_source_image(file: UploadFile = File(...)):
    """Accept an uploaded image for img2img; save and return its metadata."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    image_bytes = await file.read()
    name = f"{uuid.uuid4().hex}.png"
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.images_dir / name
    pil_image = PILImage.open(BytesIO(image_bytes))
    pil_image.save(out_path)
    width, height = pil_image.size
    return {"image_name": name, "width": width, "height": height}


def _image_record_to_dict(record) -> dict:
    return {
        "image_name": record.image_name,
        "prompt": record.prompt,
        "negative_prompt": record.negative_prompt,
        "seed": record.seed,
        "width": record.width,
        "height": record.height,
        "steps": record.steps,
        "cfg": record.cfg,
        "cfg_scale": record.cfg, # duplicate, for annoying client
        "cfg_rescale_multiplier": record.cfg_rescale_multiplier,
        "sampler": record.sampler,
        "scheduler": record.sampler, # duplicate, for annoying client
        "prediction_type": getattr(record, 'prediction_type', 'default') or 'default',
        "null_conditioning": getattr(record, 'null_conditioning', 'trained') or 'trained',
        # NAG (diffusers-ui-cx3): present only when the render used NAG — the
        # frontend shows the NAG row gated on nag_scale, never on capability.
        "nag_scale": getattr(record, 'nag_scale', None),
        "nag_tau": getattr(record, 'nag_tau', None),
        "nag_alpha": getattr(record, 'nag_alpha', None),
        "model_key": record.model_key,
        "model_name": record.model_name,
        "starred": record.starred,
        "bookmarked": bool(record.bookmarked),
        "request_serial_number": record.request_serial_number,
        "gen_seq": record.request_serial_number,  # legacy alias
        "created_at": record.created_at.strftime("%Y-%m-%d %H:%M:%S.%f") if record.created_at else None,
        "tags": [t.name for t in record.tags],
        "source_image": record.source_image,
        "source_width": record.source_width,
        "source_height": record.source_height,
        "strength": record.strength,
        "crop_left": record.crop_left,
        "crop_top": record.crop_top,
        "crop_width": record.crop_width,
        "crop_height": record.crop_height,
        "lora_keys": json.loads(record.lora_keys) if record.lora_keys else [],
        "lora_strengths": json.loads(record.lora_strengths) if record.lora_strengths else [],
        # Extra references (diffusers-ui-2xi.5): copied names, in render order.
        "reference_images": (json.loads(record.reference_images)
                             if getattr(record, 'reference_images', None) else []),
        "media_type": getattr(record, "media_type", None) or "image",
        "num_frames": getattr(record, "num_frames", None),
        "fps": getattr(record, "fps", None),
    }


def _comparison_item_to_dict(record) -> dict:
    """Compare-endpoint item: the common dict plus the board it lives on.

    Results span all boards, so the frontend needs board_id/board_name per
    item. Kept out of ``_image_record_to_dict`` so browse-mode responses
    (which already know their board) don't change shape for existing callers.
    Requires ``record.gallery`` to be eager-loaded (list_matching_images does).
    """
    item = _image_record_to_dict(record)
    gallery = record.gallery
    item["board_id"] = gallery.board_id if gallery else None
    item["board_name"] = gallery.name if gallery else None
    return item

