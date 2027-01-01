from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
import asyncio

from backend.domain import ModelEntry
from backend.model_registry import null_embed
from backend.model_registry.bases import (
    all_base_specs,
    cfg_constraint_for,
    spec_to_public_dict,
)
from backend.model_registry.registry import (
    ModelAliasConflictError,
    ModelNotFoundError,
    ModelMergeError,
    QuantizationNotSupportedError,
)
from backend.model_registry.precision import detect_precision
from backend.model_registry.scanner import (
    find_safetensors_files,
    scan_hf_cache,
    scan_local_dir,
)

router = APIRouter(prefix="/api/v2/models", tags=["models"])


class RemoteSourceBody(BaseModel):
    source: str
    source_type: str | None = None


def _coerce_remote_sources(
    raw: dict[str, RemoteSourceBody | str | None] | None,
) -> dict[str, dict | str | None] | None:
    if raw is None:
        return None
    out: dict[str, dict | str | None] = {}
    for bid, val in raw.items():
        if isinstance(val, RemoteSourceBody):
            out[bid] = val.model_dump()
        else:
            out[bid] = val
    return out


class InstallBody(BaseModel):
    name: str
    base: str
    source_type: str = "hf_repo_id"
    hf_api_key: str | None = None
    quantization: str | None = None
    vae_tiling: bool = False
    use_compel: bool = True
    cfg_locked: bool | None = None
    aliases: list[str] | None = None
    hf_id: str | None = None
    remote_sources: dict[str, RemoteSourceBody | str] | None = None


class UpdateBody(BaseModel):
    """Used by PATCH /{key} — all fields optional; only supplied ones are changed."""
    name: str | None = None
    quantization: str | None = None
    vae_tiling: bool | None = None
    use_compel: bool | None = None
    cfg_locked: bool | None = None
    aliases: list[str] | None = None
    hf_id: str | None = None
    remote_sources: dict[str, RemoteSourceBody | str | None] | None = None


class MergeComponentBody(BaseModel):
    key: str
    weight: float = 1.0


class MergeBody(BaseModel):
    name: str
    components: list[MergeComponentBody]


class OverrideBody(BaseModel):
    """Create a composed model: registered SANA base + trained transformer file."""
    name: str
    base_key: str
    transformer_path: str


@router.get("/")
async def list_models(request: Request):
    """Return all registered models."""
    registry = request.app.state.registry
    models = registry.all()
    return {"models": [_entry_to_dict(m, registry) for m in models]}


@router.get("/bases")
async def list_bases():
    """All BaseSpec entries in the backend's specificity order.

    The frontend's single source of truth for base dropdowns, install hints,
    name→base guessing, sampling defaults, and capabilities (so adding a base
    in Python requires zero HTML/JS edits).
    """
    return {"bases": [spec_to_public_dict(s) for s in all_base_specs()]}


@router.get("/resolve")
async def resolve_model(ref: str, request: Request):
    """Resolve a model UUID, alias, human-readable name, HF repo ID, or source path."""
    registry = request.app.state.registry
    entry = registry.resolve(ref)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"No model matching {ref!r}")
    return _entry_to_dict(entry, registry)


class NullEmbedBody(BaseModel):
    """Request to provision a SANA trained-CFG-null sidecar (diffusers-ui-0p6).

    ``model_key`` is preferred (it carries the source + HF token); ``source`` is
    the fallback for unregistered repos. ``copy_from`` clones an existing sidecar
    (merges / composed models); ``pth_path`` points at a local raw checkpoint.
    """
    model_key: str | None = None
    source: str | None = None
    pth_path: str | None = None
    copy_from: str | None = None
    allow_download: bool = False


def _trained_null_entries(registry) -> list[ModelEntry]:
    """Registered models whose base declares ``trained_null`` (the ONE table).

    Capability-driven, so provisioning a new base that has a trained null needs
    no change here.
    """
    from backend.model_registry.bases import BASE_SPECS
    out = []
    for entry in registry.all():
        spec = BASE_SPECS.get(entry.base)
        if spec is not None and spec.capabilities.trained_null and entry.kind != "lora":
            out.append(entry)
    return out


@router.get("/sana-null-embed")
async def sana_null_embed_status(request: Request):
    """Trained-CFG-null situation for every SANA-base model, plus the sidecar dir.

    Probe-only: never touches the network (a cached checkpoint or an existing
    sidecar is all it looks at), so the Models page can call it on every load.
    """
    registry = request.app.state.registry
    items = []
    for entry in _trained_null_entries(registry):
        probed = await asyncio.to_thread(null_embed.probe, entry.source)
        job = null_embed.jobs.get(entry.source)
        items.append({
            "model_key": entry.key,
            "name": entry.name,
            "loaded": request.app.state.loader.loaded_key == entry.key,
            "probe": probed.to_dict(),
            "job": job.snapshot() if job else None,
        })
    sidecars = await asyncio.to_thread(null_embed.list_sidecars)
    return {"items": items, "sidecars": sidecars,
            "dir": str(null_embed.sidecar_root())}


@router.post("/sana-null-embed")
async def sana_null_embed_install(body: NullEmbedBody, request: Request):
    """Start provisioning a sidecar; returns immediately with the job snapshot.

    The Models page polls GET /sana-null-embed for progress. Extraction prefers a
    checkpoint already on disk, then HTTP range reads (~3 MB), and only fetches
    the multi-GB ``.pth`` when ``allow_download`` is set.
    """
    registry = request.app.state.registry
    entry = None
    if body.model_key:
        entry = registry.get(body.model_key)
        if entry is None:
            raise HTTPException(status_code=404,
                                detail=f"Model not found: {body.model_key!r}")
    source = entry.source if entry else (body.source or "")
    if not source:
        raise HTTPException(status_code=400,
                            detail="Provide model_key or source to provision a null embed")
    try:
        job = null_embed.jobs.start(
            source,
            pth_path=body.pth_path,
            copy_from=body.copy_from,
            allow_download=body.allow_download,
            token=(entry.hf_api_key if entry else None),
        )
    except null_embed.JobBusy as exc:
        raise HTTPException(status_code=409,
                            detail=f"A null-embed job for this model is already running: {exc}")
    return {"started": True, "job": job.snapshot()}


@router.get("/get_by_attrs")
async def get_by_attrs(name: str, type: str, base: str, request: Request):
    """Find a registered model by attributes (InvokeAI-compatible)."""
    registry = request.app.state.registry
    for entry in registry.all():
        if entry.name == name and entry.base == base:
            return _entry_to_dict(entry, registry)
    raise HTTPException(status_code=404, detail=f"Model not found: name={name!r} base={base!r}")


@router.post("/merge")
async def create_merge(body: MergeBody, request: Request):
    """Create a merge model specification (no weights are produced).

    Validates component architectures at definition time. On mismatch returns
    400 with a structured detail so the UI can flag the offending model rows:
    {"detail": {"error": "...", "components": {key: reason}}}
    """
    registry = request.app.state.registry
    pairs = [(c.key, c.weight) for c in body.components]

    try:
        entries = registry.resolve_merge_components(pairs)
    except ModelMergeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        from backend.model_registry.loader import validate_merge_components
        await asyncio.to_thread(validate_merge_components, entries)
    except ModelMergeError as exc:
        if exc.incompatible:
            raise HTTPException(
                status_code=400,
                detail={"error": str(exc), "components": exc.incompatible},
            )
        raise HTTPException(status_code=400, detail=str(exc))

    entry = registry.add_merge(body.name, pairs)
    return _entry_to_dict(entry, registry)


@router.post("/override")
async def create_override(body: OverrideBody, request: Request):
    """Register a composed model: base SANA pipeline + trained transformer file.

    Nothing is copied or linked on disk — PipelineLoader.load() swaps the
    override weights into the base pipeline's transformer at load time.
    Validates the override's key set against the base transformer at
    definition time (the file check may touch HF snapshots, so it runs in a
    thread — same pattern as /merge). On failure returns 400 with a plain
    string detail.
    """
    registry = request.app.state.registry
    base = registry.get(body.base_key)
    if base is None:
        raise HTTPException(status_code=400, detail=f"No model with key {body.base_key!r}.")
    try:
        registry.validate_override_base(base)
        from backend.model_registry.loader import validate_transformer_override
        await asyncio.to_thread(validate_transformer_override, base, body.transformer_path)
    except ModelMergeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    entry = registry.register_override(body.name, base, body.transformer_path)
    return _entry_to_dict(entry, registry)


@router.get("/safetensors")
async def list_safetensors(path: str, request: Request):
    """Loose .safetensors files under a directory — the Add Composed file picker.

    Files already registered as some composed model's transformer_override are
    omitted (the point of the picker is finding *new* trained weights).
    The walk may stat thousands of files, so it runs in a thread.
    """
    registry = request.app.state.registry
    root = Path(path).expanduser()
    if not root.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {path!r}")
    files, truncated = await asyncio.to_thread(find_safetensors_files, root)

    used = {os.path.realpath(e.transformer_override)
            for e in registry.all() if e.transformer_override}
    out = [f for f in files if os.path.realpath(f["path"]) not in used]
    return {"path": str(root), "files": out, "truncated": truncated}


@router.post("/install")
async def install_model(source: str, body: InstallBody, request: Request):
    """Register a new model in the registry."""
    registry = request.app.state.registry
    try:
        entry = registry.register_new(
            name=body.name,
            base=body.base,
            source=source,
            source_type=body.source_type,
            hf_api_key=body.hf_api_key,
            quantization=body.quantization,
            vae_tiling=body.vae_tiling,
            use_compel=body.use_compel,
            cfg_locked=body.cfg_locked,
            aliases=body.aliases,
            hf_id=body.hf_id,
            remote_sources=_coerce_remote_sources(body.remote_sources),
        )
    except ModelAliasConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except QuantizationNotSupportedError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:  # unknown base (registry BASE_SPECS validation)
        raise HTTPException(status_code=400, detail=str(exc))
    return _entry_to_dict(entry, registry)


@router.patch("/{key}")
async def update_model(key: str, body: UpdateBody, request: Request):
    """Update name and/or quantization for a registered model."""
    registry = request.app.state.registry
    try:
        entry = registry.get(key)
        if entry is None:
            raise ModelNotFoundError(f"No model with key {key!r}")
        if body.quantization is not None and entry.merge is not None:
            raise HTTPException(status_code=400, detail="Merge models do not support quantization.")
        if body.quantization is not None and entry.transformer_override:
            # Composed model (diffusers-ui-dox): a plain fp state dict cannot be
            # loaded into a bitsandbytes-quantized transformer module.
            raise HTTPException(
                status_code=400,
                detail="Composed models (custom transformer) do not support quantization.",
            )
        if body.quantization:
            # Already-quantized weights (diffusers-ui-qt8): diffusers drops the
            # request without warning, so accepting it here would leave the entry
            # claiming something the weights are not. The UI shows a read-only chip
            # for this model, so nothing legitimate sets it. Clearing ("") stays
            # allowed — that is the fix for entries created before detection, and
            # the loader deliberately only refuses *contradictions* so those
            # entries keep rendering until they are reset.
            # Install is not guarded: a repo id is normally not on disk yet at
            # that point, and the loader catches any contradiction later.
            precision = detect_precision(entry.source, entry.source_type, entry.hf_api_key)
            if precision is not None and precision.quantized:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"This model's weights are already {precision.label}; "
                        "quantization cannot be changed. Select none to load them as-is."
                    ),
                )
        if body.name is not None:
            entry = registry.rename(key, body.name)
        if body.quantization is not None or (
            # allow explicitly setting quantization to None via "" sentinel
            body.quantization == ""
        ):
            quant = body.quantization if body.quantization else None
            entry = registry.update_quantization(key, quant)
        if body.vae_tiling is not None:
            entry = registry.update_vae_tiling(key, body.vae_tiling)
        if body.use_compel is not None:
            entry = registry.update_use_compel(key, body.use_compel)
        if body.cfg_locked is not None:
            entry = registry.update_cfg_locked(key, body.cfg_locked)
        if body.aliases is not None:
            entry = registry.update_aliases(key, body.aliases)
        if body.hf_id is not None:
            entry = registry.update_hf_id(key, body.hf_id or None)
        if body.remote_sources is not None:
            entry = registry.update_remote_sources(
                key, _coerce_remote_sources(body.remote_sources) or {}
            )
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ModelAliasConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except QuantizationNotSupportedError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _entry_to_dict(entry, registry)


@router.delete("/{key}")
async def delete_model(key: str, request: Request):
    """Delete a model from the registry."""
    registry = request.app.state.registry
    try:
        registry.delete(key)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"deleted": key}


@router.get("/scan_hf_cache")
async def scan_hf_cache_endpoint(request: Request):
    """Return HF cache candidates. Does not modify the registry."""
    registry = request.app.state.registry
    candidates = scan_hf_cache()
    return {"candidates": [_entry_to_dict(c, registry) for c in candidates]}


@router.get("/scan_local_dir")
async def scan_local_dir_endpoint(path: str, request: Request):
    print("scanning", path)
    """Return local directory candidates. Does not modify the registry."""
    registry = request.app.state.registry
    candidates = scan_local_dir(Path(path))
    print("candidates", candidates)
    return {"candidates": [_entry_to_dict(c, registry) for c in candidates]}


@router.get("/loaded")
async def get_loaded_model(request: Request):
    """Return the key of the currently loaded model pipeline (null if none)."""
    worker = getattr(request.app.state, "worker", None)
    if worker is not None:
        return {"loaded_key": worker.loaded_model_key}
    loader = getattr(request.app.state, "loader", None)
    return {"loaded_key": loader.loaded_key if loader is not None else None}


@router.post("/unload_cache")
async def unload_model_cache(request: Request):
    """
    Unload the currently loaded model pipeline from memory/VRAM.

    Returns 409 if a generation is currently in progress (safe-guard —
    unloading while the pipeline is running would corrupt the inference).
    """
    worker = request.app.state.worker
    if not worker.is_idle:
        raise HTTPException(
            status_code=409,
            detail="Generation in progress — cannot unload model now. "
                   "Wait for the current job to finish.",
        )
    unloaded = await worker.unload_model()
    if not unloaded:
        return {"unloaded": False, "message": "No model was loaded."}
    return {"unloaded": True}


def _entry_to_dict(entry: ModelEntry, registry) -> dict:
    files_missing = False
    if entry.merge is None and entry.source_type == "local_path":
        files_missing = not Path(entry.source).exists()
    # Composed models keep their own missing-file flag (diffusers-ui-dox) —
    # deliberately separate from files_missing, which describes the base dir.
    override_missing = bool(entry.transformer_override) and not Path(entry.transformer_override).exists()
    try:
        effective_cfg_locked = (
            cfg_constraint_for(entry.base, entry.name, cfg_locked=entry.cfg_locked)
            is not None
        )
    except KeyError:
        effective_cfg_locked = bool(entry.cfg_locked)
    out = {
        "key": entry.key,
        "name": entry.name,
        "type": entry.base,   # legacy field kept for compat
        "base": entry.base,
        "source": entry.source,
        "source_type": entry.source_type,
        "kind": entry.kind,
        "has_api_key": entry.hf_api_key is not None,
        "quantization": entry.quantization,
        "vae_tiling": entry.vae_tiling,
        "use_compel": entry.use_compel,
        "cfg_locked": effective_cfg_locked,
        "files_missing": files_missing,
        "transformer_override": entry.transformer_override,
        "override_missing": override_missing,
        "aliases": list(entry.aliases),
        "hf_id": entry.hf_id,
        "effective_hf_id": entry.effective_hf_id,
        "remote_sources": {
            bid: {"source": rs.source, "source_type": rs.source_type}
            for bid, rs in entry.remote_sources.items()
        },
        "merge": (
            [
                {
                    "key": c.key,
                    "weight": c.weight,
                    "name": (registry.get(c.key).name if registry.get(c.key) else "(deleted)"),
                }
                for c in entry.merge
            ]
            if entry.merge
            else None
        ),
    }
    # On-disk precision (diffusers-ui-qt8): derived, never stored — a repo can be
    # re-downloaded between requests and models.json must not go stale. Absent
    # (None) means undeterminable (not cached yet), and the frontend then keeps
    # the editable Quantization select.
    if entry.merge is None and entry.kind != "lora":
        precision = detect_precision(entry.source, entry.source_type, entry.hf_api_key)
        if precision is not None:
            out.update(precision.to_dict())
    return out

