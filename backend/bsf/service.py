"""Backend BSF service (diffusers-ui-fmq.5).

Glues the checkpoint runs (``settings.bsf_dir``) to the live SANA pipeline so
the BSF tab can list runs, serve pre-indexed top-patch thumbnails, and run a
single-step **inspection** pass (encode a real image's patch activations at
t≈0.5 through the trained BSF).

GPU sharing policy (locked epic decision #5): every GPU operation first
consults :meth:`BSFService._require_idle`; when the queue worker is mid-batch
or is unpaused with pending work we raise :class:`BSFBusyError` (→ HTTP 409).
The queue is never auto-paused or interrupted.

Testability seam: :meth:`BSFService._capture_tokens` is the ONLY code that
touches pipeline/GPU tensors; everything else (guards, checkpoint + index
reads, BSF encode math, response assembly) is pure CPU and exercised by the
integration tests. Real GPU forwards are validated on the remote host.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor

from backend.bsf import checkpoint
from backend.bsf.checkpoint import LoadedBSFRun

logger = logging.getLogger("backend.bsf.service")

BUSY_DETAIL = "Queue worker is busy — pause the queue to use BSF exploration."
MAX_CACHED_SESSIONS = 4
INSPECT_SANA_BASE = "sana"


class BSFError(Exception):
    """Base for BSF service failures (mapped to HTTP codes in api/bsf.py)."""


class BSFBusyError(BSFError):
    """Queue worker owns the GPU right now (→ 409)."""


class BSFNotFoundError(BSFError):
    """Unknown run / block / thumbnail / model (→ 404)."""


class BSFInvalidError(BSFError):
    """Bad request or unusable run (→ 422)."""


# ---------------------------------------------------------------------------
# Early-stop sentinel for the "generate" inspection source
# ---------------------------------------------------------------------------


class _CaptureDone(Exception):
    """Raised from the pipeline step callback once the t≈target forward has
    been captured — the denoising loop aborts without VAE-decoding a final
    image (same mechanism the queue's in-flight cancel relies on)."""

    def __init__(self, latents: Tensor | None):
        super().__init__("BSF inspection capture complete")
        self.latents = latents


def _jpeg_b64(image: Image.Image, max_edge: int = 512, quality: int = 85) -> str:
    preview = image.copy()
    if max(preview.size) > max_edge:
        scale = max_edge / max(preview.size)
        preview = preview.resize(
            (max(1, round(preview.width * scale)), max(1, round(preview.height * scale))),
            Image.LANCZOS,
        )
    buf = io.BytesIO()
    preview.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class BSFService:
    """Singleton wired as ``app.state.bsf_service``.

    ``_lock`` serializes BSF GPU runs (two inspections must not interleave
    hook attach/detach on the shared pipeline).
    """

    def __init__(self, pipeline_loader, model_registry, queue_manager, worker, broadcaster=None):
        self._loader = pipeline_loader
        self._registry = model_registry
        self._queue = queue_manager
        self._worker = worker
        self._broadcaster = broadcaster
        self._lock = asyncio.Lock()
        self._run_cache: dict[str, LoadedBSFRun] = {}
        self._index_cache: dict[str, dict[str, list[dict]]] = {}
        # session_id -> lightweight inspection context (kept for the t=0.5
        # fast-preview steering sessions that land with fmq.6).
        self._sessions: "OrderedDict[str, dict[str, Any]]" = OrderedDict()

    # -- GPU busy guard ------------------------------------------------------

    def _require_idle(self) -> None:
        if not self._worker.is_idle:
            raise BSFBusyError(BUSY_DETAIL)
        if not self._worker.is_paused:
            from backend.domain import ItemStatus

            pending = sum(1 for item in self._queue.all_items() if item.status == ItemStatus.PENDING)
            if pending:
                raise BSFBusyError(BUSY_DETAIL)

    # -- runs / index ----------------------------------------------------------

    def list_runs(self) -> list[dict]:
        """All checkpoints under ``settings.bsf_dir``, latest stats merged in."""
        runs = []
        for entry in checkpoint.list_bsf_runs(_bsf_dir()):
            stats: dict = {}
            stats_path = Path(entry["path"]) / checkpoint.STATS_FILE
            if stats_path.exists():
                try:
                    stats = json.loads(stats_path.read_text())
                except (json.JSONDecodeError, OSError):
                    logger.warning("BSF run %s: unreadable stats.json", entry["run_name"])
            runs.append(
                {
                    "run_id": entry["run_name"],
                    "model_base": entry.get("model_base"),
                    "model_source": entry.get("model_source"),
                    "target_layer": entry.get("target_layer"),
                    "num_blocks": entry.get("num_blocks"),
                    "block_dim": entry.get("block_dim"),
                    "top_k": entry.get("top_k"),
                    "timestep_range": entry.get("timestep_range"),
                    "created_at": entry.get("created_at"),
                    "has_index": entry.get("has_index", False),
                    "explained_variance": stats.get("explained_variance"),
                    "dead_block_pct": stats.get("dead_block_pct"),
                }
            )
        return runs

    def _run_dir(self, run_id: str) -> Path:
        if not run_id or Path(run_id).name != run_id or run_id.startswith("."):
            raise BSFNotFoundError(f"unknown BSF run: {run_id!r}")
        run_dir = _bsf_dir() / run_id
        if not (run_dir / checkpoint.CONFIG_FILE).exists():
            raise BSFNotFoundError(f"unknown BSF run: {run_id!r}")
        return run_dir

    def _load_run(self, run_id: str) -> LoadedBSFRun:
        """Cached checkpoint load (weights are small — a 4096×2 dictionary)."""
        cached = self._run_cache.get(run_id)
        if cached is not None:
            return cached
        loaded = checkpoint.load_bsf_checkpoint(self._run_dir(run_id), _torch_device())
        self._run_cache[run_id] = loaded
        return loaded

    def get_block_patches(self, run_id: str, block_id: int) -> dict:
        """Top-activating dataset patches for one block (from the run index)."""
        index = self._load_index(run_id)
        key = str(block_id)
        if key not in index:
            raise BSFNotFoundError(f"run {run_id}: no indexed patches for block {block_id}")
        entries = [
            {**entry, "thumb_url": f"/api/v1/bsf/runs/{run_id}/thumbs/{Path(entry['thumb']).name}"}
            for entry in index[key]
        ]
        return {"run_id": run_id, "block_id": block_id, "patches": entries}

    def _load_index(self, run_id: str) -> dict[str, list[dict]]:
        cached = self._index_cache.get(run_id)
        if cached is not None:
            return cached
        index_path = self._run_dir(run_id) / "index" / "top_patches.json"
        if not index_path.exists():
            raise BSFNotFoundError(f"run {run_id} has no top-patch index (run scripts/train_bsf.py)")
        index = json.loads(index_path.read_text())
        self._index_cache[run_id] = index
        return index

    def resolve_thumb_path(self, run_id: str, filename: str) -> Path:
        """Path-traversal-safe resolution inside ``<run>/index/thumbs/``."""
        thumbs_dir = (self._run_dir(run_id) / "index" / "thumbs").resolve()
        candidate = (thumbs_dir / filename).resolve()
        if candidate.parent != thumbs_dir or candidate.suffix.lower() not in {".jpg", ".jpeg"}:
            raise BSFNotFoundError(f"invalid thumbnail path: {filename!r}")
        if not candidate.is_file():
            raise BSFNotFoundError(f"thumbnail not found: {filename!r}")
        return candidate

    # -- inspection ------------------------------------------------------------

    async def inspect(self, req: dict) -> dict:
        """One capture + BSF encode over a patch grid. Serialized by `_lock`."""
        self._require_idle()
        run_id = req["run_id"]
        loaded = self._load_run(run_id)  # raises 404 synchronously
        target_layer = loaded.config.get("target_layer")
        entry = self._registry.get(req["model_key"])
        if entry is None:
            raise BSFNotFoundError(f"model not found in registry: {req['model_key']!r}")
        if entry.base != INSPECT_SANA_BASE:
            raise BSFInvalidError(
                f"BSF inspection v1 supports '{INSPECT_SANA_BASE}' models only "
                f"(model {entry.name!r} has base {entry.base!r})"
            )

        source = req.get("source", "gallery_image")
        image: Image.Image | None = None
        if source in ("gallery_image", "uploaded_image"):
            image, prompt = await self._resolve_image_source(req, source)
            if not req.get("prompt") and source == "gallery_image":
                req = {**req, "prompt": prompt}
        else:
            if source != "generate":
                raise BSFInvalidError(f"unknown inspection source: {source!r}")

        async with self._lock:
            self._require_idle()  # re-check after acquiring (queue may have started)
            return await asyncio.to_thread(self._inspect_sync, req, loaded, target_layer, image)

    async def _resolve_image_source(self, req: dict, source: str) -> tuple[Image.Image, str]:
        from backend.config import settings

        if source == "gallery_image":
            image_name = req.get("image_name")
            if not image_name:
                raise BSFInvalidError("gallery_image source requires 'image_name'")
            prompt = await self._gallery_prompt(image_name)
            path = settings.images_dir / image_name
            if not path.is_file():
                raise BSFNotFoundError(f"gallery image not found on disk: {image_name}")
            return Image.open(path).convert("RGB"), prompt
        image_b64 = req.get("image_b64")
        if not image_b64:
            raise BSFInvalidError("uploaded_image source requires 'image_b64'")
        try:
            raw = base64.b64decode(image_b64, validate=True)
            return Image.open(io.BytesIO(raw)).convert("RGB"), str(req.get("prompt", ""))
        except Exception as exc:  # noqa: BLE001 — decode errors become 422
            raise BSFInvalidError(f"uploaded image could not be decoded: {exc}") from exc

    async def _gallery_prompt(self, image_name: str) -> str:
        from backend.gallery.db import AsyncSessionLocal
        from backend.gallery.service import GalleryService

        async with AsyncSessionLocal() as session:
            record = await GalleryService(session).get_image(image_name)
        if record is None:
            raise BSFNotFoundError(f"gallery record not found: {image_name}")
        return record.prompt or ""

    def _inspect_sync(self, req: dict, loaded: LoadedBSFRun, target_layer: str | None,
                      image: Image.Image | None) -> dict:
        entry = self._registry.get(req["model_key"])
        pipeline = self._loader.load(entry, vae_slicing=False)
        if not target_layer:
            raise BSFInvalidError(f"run {req['run_id']}: checkpoint config.json has no target_layer")

        source = req.get("source", "gallery_image")
        t = float(req.get("t", 0.5))
        if not 0.05 <= t <= 0.95:
            raise BSFInvalidError(f"t must be in [0.05, 0.95], got {t}")

        if source == "generate":
            tokens, grid_h, grid_w, t_used, preview = self._generate_capture(pipeline, req, target_layer, t)
        else:
            tokens, grid_h, grid_w, t_used, preview = self._image_capture(pipeline, image, req, target_layer, t)

        result = self._encode_response(
            loaded, tokens, grid_h, grid_w, int(req.get("top_n_blocks", 64))
        )
        result.update(
            {
                "run_id": req["run_id"],
                "source": source,
                "grid_h": grid_h,
                "grid_w": grid_w,
                "t": t,
                "t_used": t_used,
                "image_b64": preview,
                "session_id": self._remember_session(req, loaded, grid_h, grid_w, t_used, tokens),
            }
        )
        return result

    # -- GPU capture (the remote-GPU-validated seam) ------------------------------

    def _image_capture(self, pipeline, image: Image.Image, req, target_layer, t):
        """VAE-encode ``image`` to z_0, flow-noise at exactly ``t``, single
        hooked transformer forward (mirrors backend.bsf.harvester math)."""
        from backend.bsf.harvester import snap_resolution
        from backend.bsf.hooks import SanaHookAdapter

        w, h = image.size
        budget = int(req.get("max_side", 1024))
        scale = min(1.0, budget / max(w, h))
        size_w = snap_resolution(w * scale)
        size_h = snap_resolution(h * scale)
        img = image.resize((size_w, size_h), Image.LANCZOS)

        device = pipeline.vae.device
        vae_dtype = pipeline.vae.dtype
        arr = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(size_h, size_w, 3)
        tensor = arr.permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=vae_dtype)
        z_0 = pipeline.vae.encode(tensor).latent_dist.sample()
        scaling_factor = getattr(pipeline.vae.config, "scaling_factor", None)
        if scaling_factor is not None:
            z_0 = z_0 * scaling_factor

        prompt = str(req.get("prompt", ""))
        embeds, mask = self._encode_caption(pipeline, prompt)

        seed = int(req.get("seed", 42))
        generator = torch.Generator(device=z_0.device.type).manual_seed(seed)
        eps = torch.randn(z_0.shape, generator=generator, device=z_0.device, dtype=z_0.dtype)
        z_t = (1.0 - t) * z_0 + t * eps

        adapter = SanaHookAdapter()
        module = adapter.resolve_module(pipeline, target_layer)
        timestep_scale = getattr(pipeline.transformer.config, "timestep_scale", 1000.0)
        with adapter.capture_context(pipeline, target_layer, cond_only=True) as buffer:
            module(
                z_t.to(dtype=pipeline.transformer.dtype),
                encoder_hidden_states=embeds.to(dtype=pipeline.transformer.dtype),
                encoder_attention_mask=mask,
                timestep=torch.full((1,), t * timestep_scale, device=z_t.device),
                return_dict=False,
            )
        tokens = buffer.last  # [1, gh*gw, d]
        _, latent_h, latent_w = z_0.shape
        grid_h, grid_w = adapter.patch_grid_shape(pipeline, latent_h, latent_w)
        return tokens.reshape(-1, tokens.shape[-1]), grid_h, grid_w, t, _jpeg_b64(img)

    def _generate_capture(self, pipeline, req, target_layer, t):
        """Denoise from seeded noise, aborting (via the step callback) right
        after the transformer forward whose sigma lands closest below ``t`` —
        the activations then sit on the model's *real* generation trajectory.
        The mid-run latents are decoded as the response preview image."""
        from backend.bsf.harvester import snap_resolution
        from backend.bsf.hooks import SanaHookAdapter

        adapter = SanaHookAdapter()
        num_steps = max(4, int(req.get("steps", 24)))
        sigmas = torch.linspace(1.0, 0.0, num_steps + 1)
        capture_step = int(torch.argmin((sigmas[:-1] - torch.tensor(t)).abs()))
        holder: dict[str, Any] = {"latents": None}

        def _on_step_end(_pipe, step, _timestep, kwargs):
            holder["latents"] = kwargs.get("latents")
            if step >= capture_step:
                raise _CaptureDone(kwargs.get("latents"))
            return kwargs

        generator = torch.Generator(device="cpu").manual_seed(int(req.get("seed", 42)))
        with adapter.capture_context(pipeline, target_layer, cond_only=True) as buffer:
            try:
                pipeline(
                    prompt=str(req.get("prompt", "")),
                    negative_prompt=str(req.get("negative_prompt", "")),
                    height=snap_resolution(int(req.get("height", 1024))),
                    width=snap_resolution(int(req.get("width", 1024))),
                    num_inference_steps=num_steps,
                    guidance_scale=float(req.get("guidance_scale", 4.5)),
                    generator=generator,
                    callback_on_step_end=_on_step_end,
                )
            except _CaptureDone:
                pass
        if not buffer.captures:
            raise BSFInvalidError("generation capture produced no activations (target layer never ran?)")
        tokens = buffer.captures[min(capture_step, len(buffer.captures) - 1)]
        latents = holder["latents"]
        grid_h = grid_w = None
        if latents is not None:
            grid_h, grid_w = adapter.patch_grid_shape(pipeline, latents.shape[-2], latents.shape[-1])
        if grid_h is None:
            side = int(round(tokens.shape[0] ** 0.5))
            grid_h = grid_w = side if side * side == tokens.shape[0] else 1
        t_used = float(sigmas[min(capture_step, num_steps - 1)])
        preview = self._decode_preview(pipeline, latents) if latents is not None else None
        return tokens.reshape(-1, tokens.shape[-1]), grid_h, grid_w, t_used, preview

    def _decode_preview(self, pipeline, latents: Tensor) -> str | None:
        try:
            with torch.no_grad():
                scaling_factor = getattr(pipeline.vae.config, "scaling_factor", None)
                z = latents.to(device=pipeline.vae.device, dtype=pipeline.vae.dtype)
                if scaling_factor:
                    z = z / scaling_factor
                image = pipeline.vae.decode(z).sample
            return _jpeg_b64(_tensor_to_pil(image[0]))
        except Exception as exc:  # noqa: BLE001 — preview is best-effort
            logger.warning("generate-preview decode failed: %s", exc)
            return None

    @staticmethod
    def _encode_caption(pipeline, prompt: str) -> tuple[Tensor, Tensor]:
        from backend.pipeline.compel_encoder import build_sana_prompt_embeds_native

        kwargs = build_sana_prompt_embeds_native(pipeline, [prompt], [""], guidance_scale=1.0)
        return kwargs["prompt_embeds"], kwargs["prompt_attention_mask"]

    # -- BSF encode -> response -------------------------------------------------

    def _encode_response(self, loaded: LoadedBSFRun, tokens: Tensor, grid_h: int, grid_w: int,
                         top_n: int) -> dict:
        model = loaded.model
        top_n = max(1, min(int(top_n), 256))
        c = model.config
        if tokens.shape[-1] != c.d:
            raise BSFInvalidError(
                f"run expects {c.d}-dim activations, capture produced {tokens.shape[-1]} "
                f"(wrong model/layer for this checkpoint?)"
            )
        with torch.no_grad():
            z, _pre_norms, idx = model.encode(tokens.to(next(model.parameters()).device))
        gated = z.norm(dim=-1).float().cpu()                       # [N, G]
        counts = torch.bincount(idx.reshape(-1).cpu(), minlength=c.num_blocks).float()
        peak = gated.max(dim=0).values
        mean = gated.sum(dim=0) / counts.clamp_min(1.0)

        stats = loaded.stats or {}
        p99 = stats.get("p99_norms") or []
        active = (counts > 0)
        order = torch.argsort(torch.where(active, peak, torch.full_like(peak, -1.0)), descending=True)
        chosen = [int(g) for g in order if bool(active[g])][:top_n]

        blocks = []
        for g in chosen:
            col = gated[:, g]
            dir_g = torch.nn.functional.normalize(z[:, g, :].float().cpu(), dim=-1)
            blocks.append(
                {
                    "block_id": g,
                    "peak_norm": round(float(peak[g]), 4),
                    "mean_norm": round(float(mean[g]), 4),
                    "activation_freq": round(float(counts[g]) / gated.shape[0], 5),
                    "p99_norm": round(float(p99[g]), 4) if g < len(p99) else None,
                    # per-patch values the overlay needs (grid_h * grid_w rows)
                    "norms": [round(float(v), 4) for v in col],
                    "directions": [round(float(v), 4) for v in dir_g.reshape(-1)],
                }
            )

        k_patch = min(5, gated.shape[1])
        patch_vals, patch_ids = torch.topk(gated, k_patch, dim=1)
        return {
            "num_blocks": c.num_blocks,
            "block_dim": c.block_dim,
            "top_k": c.top_k,
            "d": c.d,
            "blocks": blocks,
            "patch_top_blocks": {
                "block_ids": patch_ids.reshape(-1).tolist(),
                "norms": [[round(float(v), 4) for v in row] for row in patch_vals],
                "per_patch": k_patch,
            },
        }

    # -- session cache (feed for fmq.6 steering fast previews) -------------------

    def _remember_session(self, req, loaded, grid_h, grid_w, t_used, tokens) -> str:
        session_id = uuid.uuid4().hex[:12]
        self._sessions[session_id] = {
            "run_id": req["run_id"],
            "model_key": req["model_key"],
            "grid": (grid_h, grid_w),
            "t_used": t_used,
            "tokens": tokens.detach().to("cpu", copy=True),
        }
        while len(self._sessions) > MAX_CACHED_SESSIONS:
            self._sessions.popitem(last=False)
        return session_id

    def get_session(self, session_id: str) -> dict | None:
        return self._sessions.get(session_id)

    def forget_sessions(self) -> None:
        self._sessions.clear()

    # -- cache invalidation -------------------------------------------------------

    def invalidate(self, run_id: str | None = None) -> None:
        """Drop cached checkpoints/indices (after a retrain overwrites a run)."""
        if run_id is None:
            self._run_cache.clear()
            self._index_cache.clear()
        else:
            self._run_cache.pop(run_id, None)
            self._index_cache.pop(run_id, None)
        self.forget_sessions()


def _bsf_dir() -> Path:
    from backend.config import settings

    return settings.bsf_dir


def _torch_device() -> torch.device:
    from backend.config import settings

    return torch.device(settings.device)


def _tensor_to_pil(t: Tensor) -> Image.Image:
    """CHW float tensor in [-1, 1] -> RGB PIL (inverts the harvester's mapping)."""
    arr = ((t.permute(1, 2, 0) + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).numpy()
    return Image.fromarray(arr, mode="RGB")
