"""Standalone remote GPU render node ASGI server.

Run on each GPU machine:
    DIFFUSERS_UI_RENDER_TOKEN=secret uvicorn backend.render_node.app:app --host 127.0.0.1 --port 8766
"""
from __future__ import annotations

import asyncio
import base64
import hmac
import io
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.config import settings
from backend.domain import GenerationParams, ModelEntry, QueueItem
from backend.render_backend.protocol import (
    BatchCancelledEvent,
    BatchCompletedEvent,
    BatchFailedEvent,
    BatchOomEvent,
    BatchProcessingEvent,
    ModelLoadingEvent,
    PreviewFrameEvent,
    RenderStatusEvent,
    StepProgressEvent,
)
from backend.render_node.asset_store import AssetStore, AssetValidationError
from backend.render_node.gpu import GpuStatus, probe_gpu_status

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class AssetRef(BaseModel):
    kind: str
    sha256: str


class AssetCheckRequest(BaseModel):
    assets: list[AssetRef] = Field(default_factory=list)


class RenderItemPayload(BaseModel):
    item_id: int
    params: dict[str, Any]


class EmbeddingAssetInfo(BaseModel):
    sha256: str
    num_vectors: int = 1
    token: str = ""


class RenderAssetsPayload(BaseModel):
    loras: dict[str, str] = Field(default_factory=dict)          # lora_key -> sha256
    embeddings: dict[str, EmbeddingAssetInfo] = Field(default_factory=dict)  # name -> info
    images: dict[str, str] = Field(default_factory=dict)         # image_name -> sha256


class RenderBatchRequest(BaseModel):
    model: dict[str, Any]
    items: list[RenderItemPayload]
    assets: RenderAssetsPayload = Field(default_factory=RenderAssetsPayload)
    vae_slicing: bool | None = None


# ---------------------------------------------------------------------------
# Asset-backed adapters for LocalRenderBackend on the render node
# ---------------------------------------------------------------------------

class _AssetLoraResolver:
    """Resolves LoRA keys to cached SHA-256 paths in AssetStore."""

    def __init__(self, store: AssetStore) -> None:
        self._store = store
        self._mapping: dict[str, str] = {}

    def set_mapping(self, mapping: dict[str, str]) -> None:
        self._mapping = dict(mapping)

    def resolve_path(self, lora_key: str) -> Path | None:
        sha = self._mapping.get(lora_key)
        if sha:
            return self._store.path_for("lora", sha)
        return None


@dataclass
class _ResolvedEmbedding:
    name: str
    token: str
    path: str
    num_vectors: int
    embedding_dim: int = 0


class _AssetEmbeddingResolver:
    """Resolves TI embedding names to cached SHA-256 paths in AssetStore."""

    def __init__(self, store: AssetStore) -> None:
        self._store = store
        self._mapping: dict[str, EmbeddingAssetInfo] = {}

    def set_mapping(self, mapping: dict[str, EmbeddingAssetInfo]) -> None:
        self._mapping = dict(mapping)

    def get(self, name: str) -> _ResolvedEmbedding | None:
        info = self._mapping.get(name)
        if info is None:
            return None
        path = self._store.path_for("embedding", info.sha256)
        if path is None:
            return None
        return _ResolvedEmbedding(
            name=name,
            token=info.token or name,
            path=str(path),
            num_vectors=info.num_vectors,
        )


def _materialize_batch_images(
    store: AssetStore, image_map: dict[str, str], batch_dir: Path
) -> None:
    """Symlink/copy requested init/reference images into *batch_dir* by name."""
    batch_dir.mkdir(parents=True, exist_ok=True)
    for image_name, sha256 in image_map.items():
        cached = store.path_for("image", sha256)
        if cached is None:
            raise FileNotFoundError(
                f"Cached image asset {image_name!r} ({sha256}) not found on render node"
            )
        target = batch_dir / Path(image_name).name
        if target.exists() or target.is_symlink():
            target.unlink()
        try:
            os.symlink(cached.resolve(), target)
        except OSError:
            import shutil
            shutil.copy2(cached, target)


def _ndjson_line(obj: dict[str, Any]) -> bytes:
    return (json.dumps(obj) + "\n").encode("utf-8")


def _encode_pil_png(pil_image) -> str:
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _model_entry_from_dict(data: dict[str, Any]) -> ModelEntry:
    """Build a ModelEntry from the thin client's JSON payload.

    Never trusts a client-supplied hf_api_key — uses the GPU box's own
    ``HF_TOKEN`` environment variable for gated/private HF repos.
    """
    allowed = {
        "key",
        "name",
        "base",
        "source",
        "source_type",
        "quantization",
        "vae_tiling",
        "use_compel",
        "cfg_locked",
        "transformer_override",
        "merge",
    }
    kwargs = {k: v for k, v in data.items() if k in allowed}
    kwargs["hf_api_key"] = os.environ.get("HF_TOKEN") or None
    return ModelEntry(**kwargs)


def _maybe_provision_sana_sidecar(entry: ModelEntry) -> None:
    """Best-effort auto-provision of SANA y_embedding sidecar on the GPU node."""
    if entry.base != "sana":
        return
    try:
        from backend.model_registry import null_embed

        if null_embed.find_sidecar(entry, settings.sana_null_embeds_dir) is not None:
            return
        plan = null_embed.probe_model(entry, settings.sana_null_embeds_dir)
        if plan.get("status") == "missing" and plan.get("can_install"):
            logger.info("Auto-provisioning SANA y_embedding sidecar for %s on render node", entry.name)
            null_embed.install_sidecar(entry, settings.sana_null_embeds_dir)
    except Exception as exc:
        logger.warning("SANA sidecar auto-provision skipped for %s: %s", entry.name, exc)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_render_node_app(
    *,
    token: str | None = None,
    cache_dir: Path | None = None,
    render_backend=None,
    gpu_probe: Callable[..., GpuStatus] | None = None,
) -> FastAPI:
    """Build a standalone render-node FastAPI application."""
    expected_token = (
        token if token is not None else os.environ.get("DIFFUSERS_UI_RENDER_TOKEN", "")
    )
    root_cache = Path(
        cache_dir
        if cache_dir is not None
        else os.environ.get("DIFFUSERS_UI_RENDER_CACHE_DIR", "render_node_cache")
    )
    asset_store = AssetStore(root_cache)
    lora_resolver = _AssetLoraResolver(asset_store)
    embedding_resolver = _AssetEmbeddingResolver(asset_store)
    batch_images_dir = root_cache / "_batch_images"
    probe_fn = gpu_probe or probe_gpu_status

    if render_backend is None:
        from backend.model_registry.loader import PipelineLoader
        from backend.render_backend.local import LocalRenderBackend

        loader = PipelineLoader()
        backend = LocalRenderBackend(
            loader=loader,
            embedding_service=embedding_resolver,
            lora_registry=lora_resolver,
            images_dir_getter=lambda: batch_images_dir,
        )
    else:
        backend = render_backend

    render_lock = asyncio.Lock()

    async def verify_token(authorization: str | None = Header(default=None)) -> None:
        if not expected_token:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token")
        provided = authorization[len("Bearer ") :]
        if not hmac.compare_digest(provided, expected_token):
            raise HTTPException(status_code=401, detail="Invalid bearer token")

    app = FastAPI(title="diffusers-ui render node")
    app.state.asset_store = asset_store
    app.state.render_backend = backend
    app.state.lora_resolver = lora_resolver
    app.state.embedding_resolver = embedding_resolver
    app.state.render_lock = render_lock
    app.state.current_activity = None

    @app.get("/status", dependencies=[Depends(verify_token)])
    async def get_status(
        pixel_area: int = Query(default=512 * 512, ge=1),
        model_key: str | None = Query(default=None),
    ):
        loaded_key = backend.loaded_model_key
        model_already_loaded = bool(model_key and loaded_key == model_key)
        gpu = probe_fn(settings.device, model_already_loaded=model_already_loaded)
        rendering = render_lock.locked()
        if rendering or not gpu.can_render_bs1:
            max_bs = 0
        else:
            max_bs = await backend.get_max_batch_size(pixel_area)
        return {
            "status": "busy" if (rendering or not gpu.can_render_bs1) else "ready",
            "rendering": rendering,
            "loaded_model_key": loaded_key,
            "max_batch_size": max_bs,
            "probe_batch_size": backend.probe_batch_size,
            "vae_slicing": backend.vae_slicing,
            "gpu": gpu.to_dict(),
            "activity": app.state.current_activity,
        }

    @app.post("/assets/check", dependencies=[Depends(verify_token)])
    async def check_assets(body: AssetCheckRequest):
        try:
            present, missing = asset_store.check_many(
                [a.model_dump() for a in body.assets]
            )
        except AssetValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"present": present, "missing": missing}

    @app.put("/assets/{kind}/{sha256}", dependencies=[Depends(verify_token)])
    async def put_asset(
        kind: str,
        sha256: str,
        request: Request,
        x_asset_filename: str | None = Header(default=None),
    ):
        try:
            path, size = await asset_store.store_stream(
                kind, sha256, request.stream(), filename=x_asset_filename
            )
        except AssetValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "kind": kind,
            "sha256": sha256.lower(),
            "stored": True,
            "size": size,
            "filename": path.name,
        }

    @app.post("/render/batch", dependencies=[Depends(verify_token)])
    async def render_batch(body: RenderBatchRequest):
        if render_lock.locked():
            raise HTTPException(
                status_code=503,
                detail={"error": "gpu_busy", "message": "Render node is already running a batch"},
            )

        entry = _model_entry_from_dict(body.model)

        # Missing non-HF local path -> 404 model_unavailable so the pool can fail over.
        if entry.source_type == "local_path" and entry.merge is None:
            if not Path(entry.source).exists():
                raise HTTPException(
                    status_code=404,
                    detail={
                        "error": "model_unavailable",
                        "message": f"Local model path not found on render node: {entry.source}",
                    },
                )

        # bs=1 GPU contention check BEFORE acquiring/streaming.
        model_already_loaded = backend.loaded_model_key == entry.key
        gpu = probe_fn(settings.device, model_already_loaded=model_already_loaded)
        if not gpu.can_render_bs1:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "gpu_busy",
                    "message": gpu.reason or "GPU VRAM contended — cannot safely render bs=1",
                },
            )

        if not body.items:
            raise HTTPException(status_code=400, detail="Empty batch")

        # Acquire lock before returning the streaming response so concurrent
        # requests immediately get 503 gpu_busy.
        await render_lock.acquire()

        if body.vae_slicing is not None:
            backend.set_vae_slicing(bool(body.vae_slicing))

        lora_resolver.set_mapping(body.assets.loras)
        embedding_resolver.set_mapping(body.assets.embeddings)
        try:
            _materialize_batch_images(asset_store, body.assets.images, batch_images_dir)
        except FileNotFoundError as exc:
            render_lock.release()
            raise HTTPException(status_code=400, detail=str(exc))

        batch: list[QueueItem] = []
        try:
            for item_payload in body.items:
                params = GenerationParams(**item_payload.params)
                qi = QueueItem(item_id=item_payload.item_id, params=params)
                batch.append(qi)
        except TypeError as exc:
            render_lock.release()
            raise HTTPException(status_code=422, detail=f"Invalid generation params: {exc}")

        async def _event_stream():
            try:
                if entry.base == "sana":
                    sidecar_ev = RenderStatusEvent(
                        stage="preparing_sidecar",
                        model_name=entry.name,
                        message=f"Preparing SANA null embedding for {entry.name}…",
                    )
                    app.state.current_activity = sidecar_ev.to_dict()
                    yield _ndjson_line({"type": "status", **sidecar_ev.to_dict()})
                await asyncio.to_thread(_maybe_provision_sana_sidecar, entry)
                async for event in backend.render_batch(batch, entry):
                    if isinstance(event, RenderStatusEvent):
                        ev_dict = event.to_dict()
                        app.state.current_activity = ev_dict
                        yield _ndjson_line({"type": "status", **ev_dict})
                    elif isinstance(event, ModelLoadingEvent):
                        yield _ndjson_line({
                            "type": "loading",
                            "model_key": event.model_key,
                            "model_name": event.model_name,
                        })
                    elif isinstance(event, BatchProcessingEvent):
                        app.state.current_activity = RenderStatusEvent(
                            stage="rendering",
                            model_name=entry.name,
                            message=f"Rendering {entry.name}…",
                        ).to_dict()
                        yield _ndjson_line({
                            "type": "processing",
                            "item_ids": event.item_ids,
                        })
                    elif isinstance(event, StepProgressEvent):
                        prog = (
                            round(min(1.0, max(0.0, event.step / event.total_steps)), 4)
                            if event.total_steps > 0
                            else None
                        )
                        app.state.current_activity = RenderStatusEvent(
                            stage="rendering",
                            model_name=entry.name,
                            message=f"Rendering step {event.step}/{event.total_steps}…",
                            progress=prog,
                            items_done=event.step,
                            items_total=event.total_steps,
                        ).to_dict()
                        yield _ndjson_line({
                            "type": "progress",
                            "item_id": event.item_id,
                            "step": event.step,
                            "total_steps": event.total_steps,
                        })
                    elif isinstance(event, PreviewFrameEvent):
                        yield _ndjson_line({
                            "type": "preview",
                            "item_id": event.item_id,
                            "step": event.step,
                            "total_steps": event.total_steps,
                            "image_b64": base64.b64encode(event.jpeg_bytes).decode("ascii"),
                        })
                    elif isinstance(event, BatchCompletedEvent):
                        images_out = []
                        for img in event.images:
                            if img.image_bytes is not None:
                                b64 = base64.b64encode(img.image_bytes).decode("ascii")
                            elif img.pil_image is not None:
                                b64 = await asyncio.to_thread(_encode_pil_png, img.pil_image)
                            else:
                                b64 = ""
                            row_out = {
                                "item_id": img.item_id,
                                "image_b64": b64,
                                "width": img.width,
                                "height": img.height,
                                "effective_null_conditioning": img.effective_null_conditioning,
                                "effective_negative_prompt": img.effective_negative_prompt,
                                "nag_ran": img.nag_ran,
                                "media_type": img.media_type or "image",
                                "num_frames": img.num_frames,
                                "fps": img.fps,
                            }
                            if img.media_type == "video" and img.video_bytes is not None:
                                row_out["video_b64"] = base64.b64encode(
                                    img.video_bytes
                                ).decode("ascii")
                            images_out.append(row_out)
                        yield _ndjson_line({
                            "type": "completed",
                            "elapsed_seconds": event.elapsed_seconds,
                            "images": images_out,
                        })
                    elif isinstance(event, BatchCancelledEvent):
                        yield _ndjson_line({"type": "cancelled"})
                    elif isinstance(event, BatchOomEvent):
                        if hasattr(backend, "record_oom"):
                            backend.record_oom(event.batch_size)
                        yield _ndjson_line({
                            "type": "oom",
                            "error": event.error,
                            "batch_size": event.batch_size,
                        })
                    elif isinstance(event, BatchFailedEvent):
                        yield _ndjson_line({
                            "type": "failed",
                            "error": event.error,
                            "preflight": event.preflight,
                        })
            except Exception as exc:
                logger.exception("Unhandled error in render node stream")
                yield _ndjson_line({"type": "failed", "error": str(exc), "preflight": False})
            finally:
                app.state.current_activity = None
                render_lock.release()

        return StreamingResponse(_event_stream(), media_type="application/x-ndjson")

    @app.post("/render/cancel", dependencies=[Depends(verify_token)])
    async def cancel_render():
        backend.request_cancel()
        await backend.cancel()
        return {"cancelled": True}

    @app.post("/model/unload", dependencies=[Depends(verify_token)])
    async def unload_model():
        if render_lock.locked():
            raise HTTPException(
                status_code=409,
                detail="Generation in progress — cannot unload model now",
            )
        unloaded = await backend.unload_model()
        return {"unloaded": unloaded}

    return app


# Module-level ASGI app for `uvicorn backend.render_node.app:app`
app = create_render_node_app()
