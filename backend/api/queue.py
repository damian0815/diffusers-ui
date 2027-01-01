from __future__ import annotations

import logging
import random
from typing import Any, Literal

from fastapi import APIRouter, Body, HTTPException, Request
from pydantic import BaseModel, ValidationError

from backend.domain import GenerationParams, ItemStatus, QueueItem
from backend.config import settings
from backend.model_registry.bases import (
    cfg_conflict_error,
    default_sampler_for_base,
    sampler_conflict_error,
    spec_for,
    video_frames_conflict_error,
)
from backend.pipeline.capabilities import img2img_impl_for, unsupported_feature_error
from backend.pipeline.mem_stats import _current_bytes, _total_bytes
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/queue/{queue_id}", tags=["queue"])


class BatchParams(BaseModel):
    """Parameters for a single generation request."""
    prompt: str
    negative_prompt: str = ""
    seed: int = -1
    width: int = 512
    height: int = 512
    steps: int = 20
    cfg: float = 7.5
    cfg_rescale_multiplier: float = 0.0
    sampler: str | None = None  # None = the model base's default sampler (see BASE_SPECS)
    prediction_type: str = "default"  # 'default' = don't override; else e.g. 'epsilon', 'v_prediction', 'flow_prediction'
    model_key: str
    board_id: str | None = None  # target gallery board; None = worker default
    count: int = 1  # number of items to enqueue; seed is auto-incremented for each
    init_image: str | None = None
    # Extra reference images beyond init_image (diffusers-ui-2xi.5). Legal only
    # on bases whose img2img mode is "reference_edit" (FLUX.2 Klein): its
    # __call__ reads image=[…] as multiple references for ONE generation.
    # Requires init_image as the primary reference; anything else is a 422.
    reference_images: list[str] = []
    strength: float = 0.75
    source_width: int | None = None
    source_height: int | None = None
    crop_left: float = 0.0
    crop_top: float = 0.0
    crop_width: float = 0.0
    crop_height: float = 0.0
    lora_keys: list[str] = []
    lora_strengths: list[float] = []
    # Per-generation CFG null for bases that have a trained one (SANA):
    # "trained" (y_embedding) | "empty" (the encoded ""). See domain.NullConditioning.
    null_conditioning: Literal["trained", "empty"] = "trained"
    # Normalized Attention Guidance (diffusers-ui-cx3). The worker only runs NAG
    # on a base with the `nag` capability when cfg<=1.0, the negative is
    # non-blank and nag_scale>1.0 — otherwise these are inert. nag_scale is the
    # user-facing strength knob; nag_tau / nag_alpha are fixed defaults in the
    # basic UI but exposed here for API/advanced callers.
    nag_scale: float = 2.0
    nag_tau: float = 2.5
    nag_alpha: float = 0.25
    # Video generation parameters (diffusers-ui-dok.1); None = base default for video bases.
    num_frames: int | None = None
    fps: int | None = None
    priority: int | None = 1  # queue ordering rank: higher renders/processed earlier; serial breaks ties


class EnqueueRequest(BaseModel):
    batch: BatchParams


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------

def _detect_request_format(body: dict) -> str:
    """Return ``'clean'`` for the native flat format, ``'annoying'`` for the
    legacy InvokeAI graph format.

    The distinguishing feature is whether ``body["batch"]`` contains a
    ``"graph"`` key — the InvokeAI wire format always does.
    """
    batch = body.get("batch", {})
    if isinstance(batch, dict) and "graph" in batch:
        return "annoying"
    return "clean"


# ---------------------------------------------------------------------------
# Parser helpers (shared by _parse_enqueue_request_annoying)
# ---------------------------------------------------------------------------

def _find_node(nodes: dict, *names: str) -> dict | None:
    """Return the first node whose dict-key exactly matches one of *names*,
    or whose key starts with ``'<name>:'`` (SDXL colon-suffixed style).
    Tries names in order; returns ``None`` if nothing matches.
    """
    for name in names:
        if name in nodes:
            return nodes[name]
        for k, v in nodes.items():
            if k.startswith(name + ":"):
                return v
    return None


def _from_data_field(data: list, field_name: str) -> Any:
    """Scan the InvokeAI ``batch.data`` array for the first entry whose
    ``field_name`` matches and return its first item value, or ``None``.
    """
    for group in data:
        for entry in group:
            if entry.get("field_name") == field_name:
                items = entry.get("items", [])
                if items:
                    return items[0]
    return None


def _extract_model_key(model_data: Any) -> str:
    """Extract a plain model-key string from whatever the client put in the
    model-loader node's ``model`` field.

    Handles:
    * a plain string (already the key)
    * a dict — tries ``key``, ``model_key``, ``name`` in that order
    """
    if isinstance(model_data, str):
        return model_data
    if isinstance(model_data, dict):
        for field in ("key", "model_key", "name"):
            if model_data.get(field):
                return str(model_data[field])
    return str(model_data or "")


# ---------------------------------------------------------------------------
# Per-format parsers
# Precondition:  body is a raw dict parsed from the JSON request body.
# Postcondition: returns BatchParams; raises HTTPException on unrecoverable
#                parse errors.
# ---------------------------------------------------------------------------

def _parse_enqueue_request_clean(body: dict) -> BatchParams:
    """Parse the native flat ``{batch: {…}}`` format via Pydantic."""
    try:
        req = EnqueueRequest.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors())
    return req.batch


def _parse_enqueue_request_annoying(body: dict) -> BatchParams:
    """Parse the legacy InvokeAI graph-format request.

    Supports both SD-1/SD-2 (exact node names such as ``sd1_model_loader``,
    ``noise``, ``pos_cond``) and SDXL (colon-suffixed names such as
    ``noise:0``, ``denoise_latents:1``).

    Extraction strategy:
    * Seed and positive prompt are read from ``batch.data`` first because that
      array is always populated and its structure is consistent across both
      model types.
    * All other fields (negative prompt, dimensions, sampler settings,
      model key, board id) are read directly from graph nodes because they
      are never batched and are always present in the node graph.
    """
    batch   = body.get("batch", {})
    nodes: dict = batch.get("graph", {}).get("nodes", {})
    data:  list = batch.get("data", [])

    # Locate nodes — works for both exact and colon-suffixed names
    model_node   = _find_node(nodes, "sdxl_model_loader", "sd1_model_loader")
    noise_node   = _find_node(nodes, "noise")
    denoise_node = _find_node(nodes, "denoise_latents")
    neg_node     = _find_node(nodes, "neg_cond")
    pos_node     = _find_node(nodes, "pos_cond", "positive_prompt")
    canvas_node  = _find_node(nodes, "canvas_output")

    # Seed — data array is authoritative; fall back to the noise node
    raw_seed = _from_data_field(data, "seed")
    seed = (
        int(raw_seed)
        if raw_seed is not None
        else int((noise_node or {}).get("seed", -1))
    )

    # Positive prompt — prefer data (works for both SD1 and SDXL); fall
    # back to the pos_cond / positive_prompt node
    raw_prompt = (
        _from_data_field(data, "positive_prompt")
        or _from_data_field(data, "prompt")
    )
    if raw_prompt is None and pos_node:
        raw_prompt = (
            pos_node.get("prompt")
            or pos_node.get("text")
            or pos_node.get("value")
        )
    prompt = str(raw_prompt or "")

    # Fields only in nodes (never batched)
    negative_prompt       = str((neg_node     or {}).get("prompt", ""))
    width                 = int((noise_node   or {}).get("width",  512))
    height                = int((noise_node   or {}).get("height", 512))
    steps                 = int((denoise_node or {}).get("steps",  20))
    cfg                   = float((denoise_node or {}).get("cfg_scale",             7.5))
    cfg_rescale_multiplier = float((denoise_node or {}).get("cfg_rescale_multiplier", 0.0))
    # An absent scheduler means "use the base's default" (resolved in the route,
    # where the model's base is known) rather than the old hardcoded "euler_a",
    # which is not runnable on a flow-prediction base.
    raw_scheduler         = (denoise_node or {}).get("scheduler")
    sampler               = str(raw_scheduler) if raw_scheduler else None
    # A canvas node without a board means "the worker's default gallery" — do
    # NOT str() a None here: that produces the literal string "None".
    raw_board_id          = ((canvas_node or {}).get("board") or {}).get("board_id")
    board_id              = str(raw_board_id) if raw_board_id else None
    model_key             = _extract_model_key((model_node or {}).get("model"))
    priority              = int(batch.get("priority", 1) or 1)

    try:
        batch_params = BatchParams(
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            cfg_rescale_multiplier=cfg_rescale_multiplier,
            sampler=sampler,
            model_key=model_key,
            board_id=board_id,
            priority=priority,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not parse graph-format request: {exc}",
        )

    return batch_params


# ---------------------------------------------------------------------------
# Route handlers
# ---------------------------------------------------------------------------

# Sampler kept when a request omits one AND the base is not resolvable (an
# unregistered ``model_key``) — the app's historical default. The worker fails
# such an item on the missing model anyway, so the value only has to be valid.
_LEGACY_DEFAULT_SAMPLER = "euler_a"


def _resolve_sampler(requested: str | None, base: str | None) -> str:
    """Turn the request's ``sampler`` into one the model's base can run.

    * ``requested is None`` → the base's default sampler, i.e. the first entry of
      ``samplers_for_base(base)``. This is what makes an omitted ``sampler``
      correct for a flow-prediction base: inheriting the SD-family ``euler_a``
      produced a scheduler that dies mid-denoise (diffusers-ui-43e).
    * an explicit sampler must belong to the base's family — but only for bases
      the worker is allowed to swap the scheduler of (``scheduler_swap``). For
      the others the serialized scheduler is kept and the name is inert, so
      legacy clients may send anything.
    * an unknown base (no model registered under that key) keeps ``euler_a``;
      the worker reports the missing model itself.
    """
    try:
        spec = None if base is None else spec_for(base)
    except KeyError:
        spec = None
    if spec is None:
        return requested or _LEGACY_DEFAULT_SAMPLER
    if requested is None:
        return default_sampler_for_base(spec.id)
    if spec.capabilities.scheduler_swap:
        conflict = sampler_conflict_error(spec.id, requested)
        if conflict is not None:
            raise HTTPException(status_code=422, detail=conflict)
    return requested


def _resolve_video_params(
    requested_frames: int | None,
    requested_fps: int | None,
    base: str | None,
) -> tuple[int | None, int | None]:
    """Validate and default video ``num_frames`` and ``fps`` for *base*.

    For non-video bases (or unregistered models), returns the values unchanged.
    For video bases, fills omitted values from ``BaseCapabilities`` defaults and
    raises HTTP 422 if ``num_frames`` violates ``frame_step * k + frame_offset``
    or if ``fps`` is non-positive.
    """
    try:
        spec = None if base is None else spec_for(base)
    except KeyError:
        spec = None
    if spec is None or spec.capabilities.media_type != "video":
        return requested_frames, requested_fps
    caps = spec.capabilities
    num_frames = requested_frames if requested_frames is not None else caps.default_frames
    fps = requested_fps if requested_fps is not None else caps.default_fps
    if num_frames is not None:
        conflict = video_frames_conflict_error(spec.id, num_frames)
        if conflict is not None:
            raise HTTPException(status_code=422, detail=conflict)
    if fps is not None and fps < 1:
        raise HTTPException(status_code=422, detail="batch.fps must be >= 1")
    return num_frames, fps


@router.post("/enqueue_batch")
async def enqueue_batch(queue_id: str, request: Request, body: dict = Body(...)):
    """
    Enqueue one or more generation jobs.

    Accepts both the native flat format and the legacy InvokeAI graph format
    (auto-detected via the presence of ``batch.graph``).

    When ``batch.count > 1`` the endpoint creates that many items.  If
    ``batch.seed >= 0`` successive items receive seed, seed+1, seed+2, …
    (reproducible multi-sample runs).  If ``batch.seed == -1`` every item
    gets its own independent random seed.

    Ordering is driven solely by ``batch.priority`` (an integer rank, default
    1): higher ranks are processed earlier; ties keep submission order.  A
    rank of 2 or more puts the item ahead of all default-ranked work.

    ``batch.board_id`` and ``batch.sampler`` are both optional.  A missing
    board falls back to the worker's default gallery; a missing sampler uses
    the model base's default (see ``_resolve_sampler``), and a sampler the base
    cannot run is rejected with 422 rather than failing mid-generation.

    Returns {"queue_id": str, "items": [<image-record-dict>, ...]}.
    """
    fmt = _detect_request_format(body)
    if fmt == "annoying":
        batch = _parse_enqueue_request_annoying(body)
    else:
        batch = _parse_enqueue_request_clean(body)

    # NAG hyper-parameter ranges (diffusers-ui-cx3). Kept independent of the
    # capability so a bogus value is always a 422 at submission, never a
    # silent clamp at generation time. scale<1 or alpha outside [0,1] would
    # make the guidance ill-defined (negative blend, unbounded clamp).
    if batch.nag_scale < 1.0:
        raise HTTPException(status_code=422,
                            detail="batch.nag_scale must be >= 1.0 (1.0 = NAG off)")
    if batch.nag_tau <= 0.0:
        raise HTTPException(status_code=422,
                            detail="batch.nag_tau must be > 0.0")
    if not (0.0 <= batch.nag_alpha <= 1.0):
        raise HTTPException(status_code=422,
                            detail="batch.nag_alpha must be within [0.0, 1.0]")

    queue    = request.app.state.queue
    registry = request.app.state.registry
    base_seed = batch.seed if batch.seed >= 0 else None  # None → random per item
    count = max(1, batch.count)

    resolver = getattr(registry, "resolve", None)
    model_entry = resolver(batch.model_key) if callable(resolver) else registry.get(batch.model_key)
    canonical_model_key = model_entry.key if model_entry else batch.model_key
    model_name  = model_entry.name if model_entry else None
    # An omitted board_id is legal: the worker records the image into its default
    # board (the "Default" gallery, wired up in main.py's lifespan). An omitted
    # sampler takes the base's default; a sampler the base cannot run is a 422.
    sampler = _resolve_sampler(batch.sampler, model_entry.base if model_entry else None)
    num_frames, fps = _resolve_video_params(
        batch.num_frames, batch.fps, model_entry.base if model_entry else None
    )

    # CFG lock (diffusers-ui-zqz): a distilled variant declared cfg_locked in its
    # VariantDefault must run at the baked-in guidance value — the pipeline
    # would otherwise accept any CFG and silently spend a second NFE per step
    # on the uncond branch distillation removed. Same pre-VRAM pattern as
    # _resolve_sampler; an unregistered key or unknown base has no policy here
    # (the worker reports the missing model itself).
    if model_entry is not None:
        try:
            cfg_conflict = cfg_conflict_error(
                model_entry.base, model_entry.name, batch.cfg,
                cfg_locked=model_entry.cfg_locked,
            )
        except KeyError:
            cfg_conflict = None
        if cfg_conflict is not None:
            raise HTTPException(status_code=422, detail=cfg_conflict)

    # Multi-reference editing (diffusers-ui-2xi.5). reference_images only means
    # anything to a "reference_edit" base (FLUX.2 Klein), and the primary is
    # always init_image — so an entry with references needs both a resolvable
    # base that supports the mode AND an init_image. An unregistered key defers
    # to the worker (which fails the batch on the missing model).
    if batch.reference_images and model_entry is not None:
        try:
            mode = img2img_impl_for(model_entry.base)
        except KeyError:
            mode = None
        if mode != "reference_edit":
            raise HTTPException(status_code=422, detail=unsupported_feature_error(
                model_entry.base, "multiple reference images"))
        if not batch.init_image:
            raise HTTPException(status_code=422, detail=(
                "batch.reference_images needs batch.init_image as the primary "
                "reference (Klein concatenates them after it)"))

    item_dicts: list[dict] = []
    broadcaster = request.app.state.broadcaster

    for i in range(count):
        seed = (base_seed + i) if base_seed is not None else random.randint(0, 2**32 - 1)
        params = GenerationParams(
            prompt=batch.prompt,
            negative_prompt=batch.negative_prompt,
            seed=seed,
            width=batch.width,
            height=batch.height,
            steps=batch.steps,
            cfg=batch.cfg,
            cfg_rescale_multiplier=batch.cfg_rescale_multiplier,
            sampler=sampler,  # type: ignore[arg-type]
            prediction_type=batch.prediction_type,
            model_key=canonical_model_key,
            board_id=batch.board_id,
            init_image=batch.init_image,
            reference_images=list(batch.reference_images),
            strength=batch.strength,
            source_width=batch.source_width,
            source_height=batch.source_height,
            crop_left=batch.crop_left,
            crop_top=batch.crop_top,
            crop_width=batch.crop_width,
            crop_height=batch.crop_height,
            lora_keys=batch.lora_keys,
            lora_strengths=batch.lora_strengths,
            null_conditioning=batch.null_conditioning,
            nag_scale=batch.nag_scale,
            nag_tau=batch.nag_tau,
            nag_alpha=batch.nag_alpha,
            num_frames=num_frames,
            fps=fps,
        )
        _priority = batch.priority if batch.priority is not None else 1
        item = QueueItem(params=params, priority_value=_priority)
        await queue.enqueue(item)

        item_dict = _queue_item_to_image_dict(item, model_name)
        await broadcaster.broadcast_event("queue_item_enqueued", item_dict)
        item_dicts.append(item_dict)

    return {"queue_id": queue_id, "items": item_dicts}


@router.get("/i/{item_id}")
async def get_queue_item(queue_id: str, item_id: int, request: Request):
    """
    Returns item status and output image name if completed.
    """
    queue = request.app.state.queue
    item = queue.get_item(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Queue item {item_id} not found")
    return {
        "queue_id": queue_id,
        "item_id": item.item_id,
        "status": item.status.value,
        "output_image_name": item.output_image_name,
        "error": item.error,
    }


@router.delete("/i/{item_id}")
async def cancel_item(queue_id: str, item_id: int, request: Request):
    """Cancel a pending queue item."""
    queue = request.app.state.queue
    broadcaster = request.app.state.broadcaster
    item = queue.get_item(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Queue item {item_id} not found")
    cancelled = await queue.cancel_item(item_id)
    if cancelled:
        # Tell every connected client immediately so the UI reflects the
        # cancellation without waiting for the next status poll.
        await broadcaster.broadcast_event(
            "queue_item_cancelled",
            {"item_id": item_id},
        )
    return {"queue_id": queue_id, "item_id": item_id, "cancelled": cancelled}


@router.put("/clear")
async def clear_queue(queue_id: str, request: Request):
    """Cancel all pending items in the queue."""
    queue = request.app.state.queue
    broadcaster = request.app.state.broadcaster
    cancelled = await queue.cancel_all()
    for item in cancelled:
        await broadcaster.broadcast_event(
            "queue_item_cancelled",
            {"item_id": item.item_id},
        )
    return {"queue_id": queue_id, "cancelled_count": len(cancelled)}


@router.put("/cancel_current")
async def cancel_current_generation(queue_id: str, request: Request):
    """Cancel the currently in-flight generation (if any).

    Signals the worker to abort the current batch and marks all PROCESSING
    items as CANCELLED.  Pending (not-yet-started) items are unaffected.
    """
    queue = request.app.state.queue
    worker = request.app.state.worker
    broadcaster = request.app.state.broadcaster

    # 1. Signal the worker thread to abort inference on the next step.
    worker.cancel_generation()

    # 2. Mark any processing items as cancelled (the worker will also do this
    #    when GenerationCancelled is caught, but we do it here too so the
    #    frontend gets the WS event immediately rather than waiting for the
    #    step callback to fire).
    cancelled_ids = await queue.cancel_processing_items()

    # 3. Broadcast cancellation events for each item.
    for item_id in cancelled_ids:
        await broadcaster.broadcast_event(
            "queue_item_cancelled",
            {"item_id": item_id},
        )

    return {"queue_id": queue_id, "cancelled_ids": cancelled_ids}


@router.get("/status")
async def worker_status(queue_id: str, request: Request):
    """Return worker status (paused, max_batch_size, VRAM stats)."""
    worker = request.app.state.worker
    mode = getattr(request.app.state, "mode", "local")
    return {
        "queue_id": queue_id,
        "paused": worker.is_paused,
        "max_batch_size": worker.max_batch_size,
        "probe_batch_size": worker.probe_batch_size,
        "vae_slicing": worker.vae_slicing,
        "vram_used": _current_bytes(settings.device),
        "vram_total": _total_bytes(settings.device),
        "images_per_sec": worker.images_per_sec,
        "mode": mode,
        "thin_client": mode == "remote",
        "render_status": getattr(worker, "current_status", None),
    }


@router.put("/pause")
async def pause_queue(queue_id: str, request: Request):
    """Pause batch processing after the current generation finishes."""
    worker = request.app.state.worker
    broadcaster = request.app.state.broadcaster
    worker.pause()
    await broadcaster.broadcast_event("worker_paused", {})
    return {"queue_id": queue_id, "paused": True}


@router.put("/resume")
async def resume_queue(queue_id: str, request: Request):
    """Resume batch processing."""
    worker = request.app.state.worker
    broadcaster = request.app.state.broadcaster
    worker.resume()
    await broadcaster.broadcast_event("worker_resumed", {})
    return {"queue_id": queue_id, "paused": False}


@router.put("/max_batch_size")
async def set_max_batch_size(queue_id: str, request: Request, body: dict = Body(...)):
    """Set a user cap on batch size (0 = auto)."""
    worker = request.app.state.worker
    n = int(body.get("max_batch_size", 0))
    worker.set_max_batch_size(n)
    return {"queue_id": queue_id, "max_batch_size": n}


@router.put("/vae_slicing")
async def set_vae_slicing(queue_id: str, request: Request, body: dict = Body(...)):
    """Set the queue-level VAE slicing flag (force-enabled on batch OOM)."""
    worker = request.app.state.worker
    enabled = bool(body.get("vae_slicing", False))
    worker.set_vae_slicing(enabled)
    return {"queue_id": queue_id, "vae_slicing": enabled}


@router.put("/prune")
async def prune_queue(queue_id: str, request: Request):
    """Remove completed/failed/cancelled items from tracking."""
    queue = request.app.state.queue
    broadcaster = request.app.state.broadcaster
    count = await queue.prune()
    if count:
        # Pruning deletes rows from the list — clients must reload, so push
        # a structural-change event rather than per-item patches.
        await broadcaster.broadcast_event(
            "queue_updated",
            {"action": "prune", "count": count},
        )
    return {"queue_id": queue_id, "pruned_count": count}


@router.get("/")
async def list_queue(
    queue_id: str,
    request: Request,
    status: str = "",
    model: str = "",
    q: str = "",
    offset: int = 0,
    limit: int = 100,
):
    """List tracked queue items with backend-computed filters and paging.

    Query params (all optional):
    - status: comma-separated ItemStatus values, e.g. "pending,processing".
      Unknown values are ignored (no 422).
    - model: exact model_key match.
    - q: case-insensitive substring on the prompt.
    - offset / limit: paging (limit 0 returns metadata only; capped at 500).

    ``summary`` and ``models`` are unfiltered (whole queue) so header pills
    and the model dropdown stay stable; ``total`` / ``priority_count`` are
    filtered counts.
    """
    from backend.queue.listing import (
        filter_items,
        list_models,
        paginate,
        priority_count,
        sort_queue,
        summarize,
    )

    queue = request.app.state.queue
    registry = request.app.state.registry

    items = queue.all_items()
    summary = summarize(items)
    models = list_models(items, registry)

    valid_statuses = {s.value for s in ItemStatus}
    statuses = {
        s.strip()
        for s in status.split(",")
        if s.strip() and s.strip() in valid_statuses
    } or None
    model_key = model or None
    query = q or None

    filtered = filter_items(items, statuses=statuses, model_key=model_key, q=query)
    total = len(filtered)
    count_priority = priority_count(filtered)
    ordered = sort_queue(filtered)
    limit = min(max(limit, 0), 500)
    page, has_more = paginate(ordered, offset, limit)

    serialized = []
    for item in page:
        entry = registry.get(item.params.model_key)
        serialized.append(_queue_item_to_image_dict(item, entry.name if entry else None))

    return {
        "queue_id": queue_id,
        "items": serialized,
        "offset": offset,
        "limit": limit,
        "total": total,
        "priority_count": count_priority,
        "has_more": has_more,
        "summary": summary,
        "models": models,
    }


@router.post("/i/{item_id}/resubmit")
async def resubmit_item(queue_id: str, item_id: int, request: Request):
    """
    Create a fresh clone of an existing queue item and enqueue it at the
    same priority rank.
    Works on any item, regardless of status (useful for failed/cancelled/completed jobs).
    Returns the new item_id.
    """
    queue = request.app.state.queue
    item = queue.get_item(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Queue item {item_id} not found")
    _priority = item.priority_value if item.priority_value is not None else 1
    new_item = QueueItem(params=item.params, priority_value=_priority)
    await queue.enqueue(new_item)

    registry    = request.app.state.registry
    model_entry = registry.get(new_item.params.model_key)
    model_name  = model_entry.name if model_entry else None
    item_dict   = _queue_item_to_image_dict(new_item, model_name)

    broadcaster = request.app.state.broadcaster
    await broadcaster.broadcast_event("queue_item_enqueued", item_dict)

    return {"queue_id": queue_id, "item_id": new_item.item_id, "resubmitted_from": item_id}


@router.put("/i/{item_id}/move_front")
async def move_item_to_front(queue_id: str, item_id: int, request: Request):
    """Move a pending queue item to the front of the queue by bumping its
    priority rank above every other tracked item (max + 1)."""
    queue = request.app.state.queue
    broadcaster = request.app.state.broadcaster
    moved = await queue.move_to_front(item_id)
    if not moved:
        raise HTTPException(
            status_code=400,
            detail=f"Item {item_id} is not pending or not found in queue"
        )
    # Reordering is a structural change — push it so every client re-reads
    # the list immediately instead of waiting for the next poll.
    await broadcaster.broadcast_event(
        "queue_updated",
        {"action": "move_front", "item_id": item_id},
    )
    return {"queue_id": queue_id, "item_id": item_id, "moved": True}


def _queue_item_to_image_dict(item: QueueItem, model_name: str | None) -> dict:
    """
    Return an image-record-shaped dict for a QueueItem.
    Fields that are only known after generation (image_name,
    request_serial_number, created_at, starred, tags) are returned as None /
    empty defaults.  Extra queue fields (item_id, status) are included for
    caller convenience.
    """
    p = item.params
    return {
        "item_id": item.item_id,
        "status": item.status.value,
        "image_name": item.output_image_name,
        "prompt": p.prompt,
        "negative_prompt": p.negative_prompt,
        "seed": p.seed,
        "width": p.width,
        "height": p.height,
        "steps": p.steps,
        "cfg": p.cfg,
        "cfg_rescale_multiplier": p.cfg_rescale_multiplier,
        "sampler": p.sampler,
        "prediction_type": p.prediction_type,
        "null_conditioning": p.null_conditioning,
        # NAG request params (diffusers-ui-cx3). The QUEUE view shows the
        # request; the completed image's recorded values (which are NULL when
        # NAG did not run) come from the gallery record instead.
        "nag_scale": p.nag_scale,
        "nag_tau": p.nag_tau,
        "nag_alpha": p.nag_alpha,
        "num_frames": p.num_frames,
        "fps": p.fps,
        "model_key": p.model_key,
        "model_name": model_name,
        "board_id": p.board_id,
        "init_image": p.init_image,
        # Extra references (diffusers-ui-2xi.5) — the request view; the gallery
        # record's reference_images are the surviving copied names.
        "reference_images": p.reference_images,
        "strength": p.strength,
        "source_width": p.source_width,
        "source_height": p.source_height,
        "crop_left": p.crop_left,
        "crop_top": p.crop_top,
        "crop_width": p.crop_width,
        "crop_height": p.crop_height,
        "lora_keys": p.lora_keys,
        "lora_strengths": p.lora_strengths,
        "starred": False,
        "request_serial_number": None,
        "gen_seq": None,  # legacy alias
        "created_at": item.created_at.isoformat() if item.created_at else None,
        "priority_value": item.priority_value,
        "tags": [],
    }
