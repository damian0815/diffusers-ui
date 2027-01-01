from __future__ import annotations

import asyncio
import collections
import io
import logging
import time
import uuid
from typing import TYPE_CHECKING

from PIL import Image as PILImage

from backend.config import settings
from backend.domain import ItemStatus, QueueItem
from backend.model_registry.bases import EPSILON_SAMPLERS, FLOW_MATCH_SAMPLERS
from backend.pipeline.batcher import get_critical_params, nag_requested
from backend.render_backend.protocol import (
    BackendUnavailableEvent,
    BatchCancelledEvent,
    BatchCompletedEvent,
    BatchFailedEvent,
    BatchOomEvent,
    BatchProcessingEvent,
    ModelLoadingEvent,
    PreviewFrameEvent,
    RenderBackend,
    RenderStatusEvent,
    StepProgressEvent,
)

if TYPE_CHECKING:
    from backend.model_registry.loader import PipelineLoader
    from backend.model_registry.registry import ModelRegistry
    from backend.pipeline.preview import PreviewBroadcaster
    from backend.queue.manager import QueueManager

logger = logging.getLogger(__name__)

_WINDOW_SIZE = 20  # generations used for images/sec calculation

# Pure-Python sampler map (no torch/diffusers import) so thin-client imports
# stay lightweight while unit tests can still import SAMPLER_MAP from worker.
SAMPLER_MAP: dict[str, tuple[str, dict]] = {
    "dpmpp": ("DPMSolverMultistepScheduler", dict(
        algorithm_type="dpmsolver++", use_karras_sigmas=False, solver_order=1
    )),
    "dpmpp_sde_k": ("DPMSolverSDEScheduler", dict(use_karras_sigmas=True)),
    "dpmpp_sde": ("DPMSolverSDEScheduler", dict(use_karras_sigmas=False)),
    "dpmpp_2m_sde_k": ("DPMSolverMultistepScheduler", dict(
        algorithm_type="sde-dpmsolver++", use_karras_sigmas=True, solver_order=2
    )),
    "dpmpp_2m_sde": ("DPMSolverMultistepScheduler", dict(
        algorithm_type="sde-dpmsolver++", use_karras_sigmas=False, solver_order=2
    )),
    "dpmpp_2m": ("DPMSolverMultistepScheduler", dict(
        algorithm_type="dpmsolver++", use_karras_sigmas=False, solver_order=2
    )),
    "dpmpp_3m": ("DPMSolverMultistepScheduler", dict(
        algorithm_type="dpmsolver++", use_karras_sigmas=False, solver_order=3
    )),
    "euler": ("EulerDiscreteScheduler", {}),
    "euler_a": ("EulerAncestralDiscreteScheduler", {}),
    "euler_flowmatch_dynshift": (
        "SDPipelineInferenceFlowMatchEulerDiscreteScheduler",
        dict(shift=1, use_dynamic_shifting=True, time_shift_type="linear"),
    ),
    "euler_flowmatch_shift1": (
        "SDPipelineInferenceFlowMatchEulerDiscreteScheduler",
        dict(shift=1, use_dynamic_shifting=False, time_shift_type="linear"),
    ),
    "euler_flowmatch_shift8": (
        "SDPipelineInferenceFlowMatchEulerDiscreteScheduler",
        dict(shift=8, use_dynamic_shifting=False, time_shift_type="linear"),
    ),
    "ddim": ("DDIMScheduler", {}),
    "lms": ("LMSDiscreteScheduler", {}),
    "kdpm_2_a": ("KDPM2AncestralDiscreteScheduler", {}),
}

_FLOW_MATCH_SAMPLERS = frozenset(FLOW_MATCH_SAMPLERS)

_declared_samplers = set(EPSILON_SAMPLERS) | set(FLOW_MATCH_SAMPLERS)
_missing_samplers = _declared_samplers - set(SAMPLER_MAP)
if _missing_samplers:
    raise RuntimeError(
        "BASE_SPECS declares samplers missing from SAMPLER_MAP: "
        f"{sorted(_missing_samplers)}"
    )

KARRAS_SAMPLERS = {"dpmpp_sde_k", "dpmpp_2m_sde_k"}


def _should_use_nag(caps, params) -> bool:
    """Whether this batch must run with Normalized Attention Guidance."""
    return bool(caps.nag) and nag_requested(params)


# Lazy-forwarding shims for prompt encoders & preview decoder so worker.py
# stays torch-free on thin clients while preserving monkeypatch seams on
# backend.pipeline.worker.* used by existing unit/integration tests.
def build_prompt_embeds(*args, **kwargs):
    from backend.pipeline.compel_encoder import build_prompt_embeds as _fn
    return _fn(*args, **kwargs)


def build_sana_prompt_embeds(*args, **kwargs):
    from backend.pipeline.compel_encoder import build_sana_prompt_embeds as _fn
    return _fn(*args, **kwargs)


def build_sana_prompt_embeds_native(*args, **kwargs):
    from backend.pipeline.compel_encoder import build_sana_prompt_embeds_native as _fn
    return _fn(*args, **kwargs)


def build_zimage_prompt_embeds(*args, **kwargs):
    from backend.pipeline.compel_encoder import build_zimage_prompt_embeds as _fn
    return _fn(*args, **kwargs)


def latents_to_preview_image(*args, **kwargs):
    from backend.pipeline.preview import latents_to_preview_image as _fn
    return _fn(*args, **kwargs)


class _GenerationTimingTracker:
    """Rolling-window tracker for generation speed (images/sec)."""

    def __init__(self) -> None:
        self._samples: collections.deque[tuple[float, int]] = collections.deque(
            maxlen=_WINDOW_SIZE
        )

    def record(self, elapsed_seconds: float, batch_size: int) -> None:
        if elapsed_seconds > 0 and batch_size > 0:
            self._samples.append((elapsed_seconds, batch_size))

    @property
    def images_per_sec(self) -> float:
        if not self._samples:
            return 0.0
        total_images = sum(bs for _, bs in self._samples)
        total_seconds = sum(t for t, _ in self._samples)
        return total_images / total_seconds if total_seconds > 0 else 0.0


class PipelineWorker:
    """
    Runs as a single asyncio background task.
    Drains the queue in batches and delegates inference to a RenderBackend
    (local in-process diffusers or remote GPU pool).
    Saves output images to disk and records them in the gallery database.
    """

    def __init__(
        self,
        queue: QueueManager,
        registry: ModelRegistry,
        loader: PipelineLoader | None = None,
        broadcaster: PreviewBroadcaster | None = None,
        session_factory=None,
        default_board_id: str | None = None,
        embedding_service=None,
        lora_registry=None,
        render_backend: RenderBackend | None = None,
    ):
        self._queue = queue
        self._registry = registry
        self._loader = loader
        self._broadcaster = broadcaster
        self._session_factory = session_factory
        self._default_board_id = default_board_id
        self._embedding_service = embedding_service
        self._lora_registry_ref = lora_registry

        if render_backend is not None:
            self._backend: RenderBackend = render_backend
        else:
            from backend.render_backend.local import LocalRenderBackend

            self._backend = LocalRenderBackend(
                loader=loader,
                embedding_service=embedding_service,
                lora_registry=lora_registry,
            )

        self._running = False
        # _idle is SET when no generation is in flight; CLEARED while running one.
        self._idle = asyncio.Event()
        self._idle.set()
        # _paused is SET when the worker may pick up new work; CLEARED on pause.
        self._paused = asyncio.Event()
        self._paused.set()
        self._timing_tracker = _GenerationTimingTracker()
        self._current_status: dict | None = None

    # ------------------------------------------------------------------
    # Backend delegation & backward-compatible internal accessors
    # ------------------------------------------------------------------

    @property
    def render_backend(self) -> RenderBackend:
        return self._backend

    @property
    def loaded_model_key(self) -> str | None:
        return self._backend.loaded_model_key

    @property
    def _loaded_model_key(self) -> str | None:
        return self._backend.loaded_model_key

    @_loaded_model_key.setter
    def _loaded_model_key(self, value: str | None) -> None:
        if hasattr(self._backend, "_loaded_model_key"):
            self._backend._loaded_model_key = value

    @property
    def _mem_advisor(self):
        return getattr(self._backend, "_mem_advisor", None)

    @property
    def _cancel_event(self):
        return getattr(self._backend, "_cancel_event", None)

    @property
    def _apply_scheduler(self):
        return self._backend._apply_scheduler

    @_apply_scheduler.setter
    def _apply_scheduler(self, fn) -> None:
        self._backend._apply_scheduler = fn

    async def _load_loras(self, pipeline, batch: list[QueueItem], base: str) -> None:
        await self._backend._load_loras(pipeline, batch, base)

    @staticmethod
    def _adapter_key_prefix(weights_file) -> str | None:
        from backend.render_backend.local import LocalRenderBackend

        return LocalRenderBackend._adapter_key_prefix(weights_file)

    @staticmethod
    def _maybe_normalize_mixed_lora_state_dict(weights_file):
        from backend.render_backend.local import LocalRenderBackend

        return LocalRenderBackend._maybe_normalize_mixed_lora_state_dict(weights_file)

    @property
    def _loaded_loras(self):
        return getattr(self._backend, "_loaded_loras", set())

    @property
    def _lora_registry(self):
        return self._lora_registry_ref

    @_lora_registry.setter
    def _lora_registry(self, value) -> None:
        self._lora_registry_ref = value
        if hasattr(self._backend, "_lora_registry"):
            self._backend._lora_registry = value

    def _force_enable_vae_slicing(self) -> None:
        if self.vae_slicing:
            return
        logger.warning("Force-enabling VAE slicing as an OOM fallback.")
        self.set_vae_slicing(True)

    # ------------------------------------------------------------------
    # Worker lifecycle & controls
    # ------------------------------------------------------------------

    def _resolve_model(self, model_key: str):
        resolver = getattr(self._registry, "resolve", None)
        if callable(resolver):
            return resolver(model_key)
        return self._registry.get(model_key)

    async def run(self) -> None:
        """
        Main loop — scan the full queue depth to find compatible items and
        batch them together, then run inference.
        """
        self._running = True
        while self._running:
            await self._paused.wait()

            try:
                items = await self._queue.next_pending_batch_window(
                    0, limit=1, preferred_model_key=self._backend.loaded_model_key
                )
            except asyncio.CancelledError:
                break
            if not items:
                continue

            pivot = items[0]
            crit = get_critical_params(pivot.params)
            pivot_rank = pivot.priority_value
            entry = self._resolve_model(pivot.params.model_key)

            try:
                max_bs = await self._backend.get_max_batch_size(
                    crit.width * crit.height, model_entry=entry
                )
            except asyncio.CancelledError:
                await self._queue.requeue_items([pivot])
                break
            except Exception:
                logger.exception("Error querying max batch size from render backend")
                max_bs = 1

            batch = [pivot]
            if max_bs > 1:
                rest = await self._queue.dequeue_matching(
                    lambda item, _crit=crit, _rank=pivot_rank: (
                        item.priority_value == _rank
                        and get_critical_params(item.params) == _crit
                    ),
                    max_bs - 1,
                )
                batch.extend(rest)

            if not self._running:
                await self._queue.requeue_items(batch)
                break
            self._idle.clear()
            try:
                _ = await self._run_batch(batch)
            except Exception:
                logger.exception("Unhandled error in batch, continuing.")
            finally:
                self._idle.set()

    async def stop(self) -> None:
        """Signal the worker to stop and unblock any queue wait."""
        self._running = False
        self._queue.abort_wait()

    async def wait_idle(self) -> None:
        """Wait until no generation is actively running (safe to exit after this)."""
        await self._idle.wait()

    @property
    def is_idle(self) -> bool:
        """True when no generation is currently in flight."""
        return self._idle.is_set()

    @property
    def is_paused(self) -> bool:
        """True when the worker is paused (won't start new batches)."""
        return not self._paused.is_set()

    def pause(self) -> None:
        """Pause the worker after the current batch finishes."""
        self._paused.clear()
        logger.info("Worker paused — will not pick up new batches.")

    def resume(self) -> None:
        """Resume the worker so it picks up queued items again."""
        self._paused.set()
        logger.info("Worker resumed.")

    @property
    def max_batch_size(self) -> int:
        """Current user-set cap on batch size (0 = auto)."""
        return self._backend.max_batch_size

    @property
    def probe_batch_size(self) -> int:
        """Current adaptive probe batch size."""
        return self._backend.probe_batch_size

    @property
    def vae_slicing(self) -> bool:
        """Whether VAE slicing is forced on (batch-dimension decode split)."""
        return self._backend.vae_slicing

    @property
    def images_per_sec(self) -> float:
        """Rolling-window average images/sec over recent generations."""
        return self._timing_tracker.images_per_sec

    @property
    def current_status(self) -> dict | None:
        """Current live render/prep/download status snapshot, or None when idle."""
        return self._current_status

    async def _publish_status(self, payload: dict | None) -> None:
        self._current_status = payload
        if self._broadcaster is not None:
            await self._broadcaster.broadcast_event(
                "render_status", payload if payload is not None else {"stage": "idle"}
            )

    def save_batch_state(self) -> None:
        """Persist batch-size settings so they survive restarts."""
        self._backend.save_batch_state()

    def load_batch_state(self) -> None:
        """Load persisted batch-size settings (if available)."""
        self._backend.load_batch_state()

    def set_max_batch_size(self, n: int) -> None:
        """Set a user cap on batch size (0 = auto, let the advisor decide)."""
        self._backend.set_max_batch_size(n)

    def set_vae_slicing(self, enabled: bool) -> None:
        """Set the queue-level VAE slicing flag and persist it."""
        self._backend.set_vae_slicing(enabled)
        self.save_batch_state()

    def cancel_generation(self) -> None:
        """Request that the current in-flight generation be aborted."""
        self._backend.request_cancel()

    async def unload_model(self) -> bool:
        """Unload the currently loaded model on the active render backend."""
        return await self._backend.unload_model()

    # ------------------------------------------------------------------
    # Batch execution via RenderBackend event stream
    # ------------------------------------------------------------------

    async def _fail_batch(self, batch: list[QueueItem], error: str) -> None:
        """Fail every item of a batch with the same *error* (and log it once)."""
        for item in batch:
            await self._queue.mark_failed(item, error)
            await self._broadcaster.broadcast_event(
                "queue_item_failed",
                {"item_id": item.item_id, "error": error},
            )
        logger.error(error)

    async def _run_batch(self, batch: list[QueueItem]) -> bool:
        """Run a single batch through the configured RenderBackend.

        Returns True if the batch ended in an OOM (items have been requeued /
        failed by _handle_oom); False on success, cancellation, failover, or
        non-OOM failure.
        """
        entry = self._resolve_model(batch[0].params.model_key)
        if entry is None:
            error_msg = (
                f"Model key {batch[0].params.model_key!r} not found in registry "
                f"(have: {[e.key for e in self._registry.all()]})"
            )
            await self._fail_batch(batch, error_msg)
            return False

        item_by_id = {item.item_id: item for item in batch}
        first_step_at: float | None = None
        first_step_num: int = 0

        try:
            async for event in self._backend.render_batch(batch, entry):
                if isinstance(event, RenderStatusEvent):
                    await self._publish_status(event.to_dict())

                elif isinstance(event, ModelLoadingEvent):
                    logger.info(
                        "Backend loading model %s (%s)", event.model_key, event.model_name
                    )
                    if self._current_status is None:
                        await self._publish_status(
                            RenderStatusEvent(
                                stage="loading_model",
                                model_name=event.model_name or entry.name,
                                message=f"Loading {event.model_name or entry.name}…",
                                backend_id=event.backend_id,
                            ).to_dict()
                        )

                elif isinstance(event, BatchProcessingEvent):
                    for item in batch:
                        await self._queue.mark_processing(item)

                elif isinstance(event, StepProgressEvent):
                    prog = (
                        round(min(1.0, max(0.0, event.step / event.total_steps)), 4)
                        if event.total_steps > 0
                        else None
                    )
                    eta_s: float | None = None
                    now = time.monotonic()
                    if first_step_at is None:
                        first_step_at = now
                        first_step_num = event.step
                    elif event.total_steps > 0:
                        remaining = max(0, event.total_steps - event.step)
                        if remaining == 0:
                            eta_s = 0.0
                        else:
                            done_since_first = event.step - first_step_num
                            elapsed = now - first_step_at
                            if done_since_first > 0 and elapsed >= 0.25:
                                eta_s = round(remaining * (elapsed / done_since_first), 1)
                    backend_name = event.backend_name or (
                        (self._current_status or {}).get("backend_name", "")
                    )
                    await self._publish_status(
                        RenderStatusEvent(
                            stage="rendering",
                            model_name=entry.name,
                            message=f"Rendering step {event.step}/{event.total_steps}…",
                            progress=prog,
                            items_done=event.step,
                            items_total=event.total_steps,
                            eta_seconds=eta_s,
                            backend_id=event.backend_id,
                            backend_name=backend_name,
                        ).to_dict()
                    )

                elif isinstance(event, PreviewFrameEvent):
                    if (
                        self._current_status is not None
                        and self._current_status.get("stage") != "rendering"
                    ):
                        await self._publish_status(
                            RenderStatusEvent(
                                stage="rendering",
                                model_name=entry.name,
                                message=f"Rendering {entry.name}…",
                                progress=(
                                    round(min(1.0, max(0.0, event.step / event.total_steps)), 4)
                                    if event.total_steps > 0
                                    else None
                                ),
                                items_done=event.step,
                                items_total=event.total_steps,
                                backend_id=event.backend_id,
                                backend_name=(self._current_status or {}).get("backend_name", ""),
                            ).to_dict()
                        )
                    await self._broadcaster.broadcast(
                        event.item_id, event.step, event.total_steps, event.jpeg_bytes
                    )

                elif isinstance(event, BatchCompletedEvent):
                    self._timing_tracker.record(event.elapsed_seconds, len(batch))
                    for completed in event.images:
                        item = item_by_id.get(completed.item_id)
                        if item is None:
                            continue
                        if completed.effective_null_conditioning is not None:
                            item.params.null_conditioning = (
                                completed.effective_null_conditioning
                            )
                        if completed.effective_negative_prompt is not None:
                            item.params.negative_prompt = (
                                completed.effective_negative_prompt
                            )
                        pil_img = completed.pil_image
                        if pil_img is None and completed.image_bytes is not None:
                            pil_img = await asyncio.to_thread(
                                lambda b=completed.image_bytes: PILImage.open(
                                    io.BytesIO(b)
                                ).copy()
                            )
                        if completed.media_type == "video" and completed.video_bytes is not None:
                            if pil_img is None:
                                continue
                            image_name = await asyncio.to_thread(
                                _save_video, completed.video_bytes, pil_img
                            )
                        else:
                            if pil_img is None:
                                continue
                            image_name = await asyncio.to_thread(_save_image, pil_img)
                        await self._queue.mark_completed(item, image_name)
                        await self._broadcaster.broadcast_event(
                            "queue_item_completed",
                            {"item_id": item.item_id, "image_name": image_name},
                        )
                        await self._record_in_gallery(
                            item,
                            image_name,
                            entry.name,
                            nag_ran=completed.nag_ran,
                            width=completed.width or pil_img.width,
                            height=completed.height or pil_img.height,
                            media_type=completed.media_type or "image",
                            num_frames=completed.num_frames,
                            fps=completed.fps,
                        )
                    return False

                elif isinstance(event, BatchCancelledEvent):
                    logger.info(
                        "Generation cancelled by user — marking %d item(s) as cancelled.",
                        len(batch),
                    )
                    for item in batch:
                        await self._queue.mark_cancelled(item)
                        await self._broadcaster.broadcast_event(
                            "queue_item_cancelled",
                            {"item_id": item.item_id},
                        )
                    return False

                elif isinstance(event, BatchOomEvent):
                    await self._handle_oom(batch, event.error)
                    return True

                elif isinstance(event, BackendUnavailableEvent):
                    logger.warning(
                        "Render backend unavailable (%s) — returning %d item(s) to pending.",
                        event.reason,
                        len(batch),
                    )
                    await self._queue.requeue_items(batch)
                    return False

                elif isinstance(event, BatchFailedEvent):
                    if event.preflight:
                        await self._fail_batch(batch, event.error)
                    else:
                        for item in batch:
                            if item.status == ItemStatus.PROCESSING:
                                await self._queue.mark_failed(item, event.error)
                                await self._broadcaster.broadcast_event(
                                    "queue_item_failed",
                                    {"item_id": item.item_id, "error": event.error},
                                )
                    return False

            return False
        finally:
            await self._publish_status(None)

    async def _handle_oom(self, batch: list[QueueItem], error: str) -> None:
        """Respond to an out-of-memory error during inference."""
        if hasattr(self._backend, "record_oom"):
            self._backend.record_oom(len(batch))

        if len(batch) <= 1:
            logger.error(
                "OOM on single-item batch — failing item %s.", batch[0].item_id
            )
            oom_msg = "Out of memory — try reducing image size or number of steps."
            await self._queue.mark_failed(batch[0], oom_msg)
            await self._broadcaster.broadcast_event(
                "queue_item_failed",
                {"item_id": batch[0].item_id, "error": oom_msg},
            )
            return

        mid = max(1, len(batch) // 2)
        first_half = batch[:mid]
        second_half = batch[mid:]

        logger.warning(
            "OOM with batch size %d — halving: retrying %d now, requeueing %d.",
            len(batch),
            len(first_half),
            len(second_half),
        )

        await self._queue.requeue_items(second_half)
        _ = await self._run_batch(first_half)

    async def _record_in_gallery(
        self,
        item: QueueItem,
        image_name: str,
        model_name: str,
        *,
        nag_ran: bool = False,
        width: int | None = None,
        height: int | None = None,
        media_type: str = "image",
        num_frames: int | None = None,
        fps: int | None = None,
    ) -> None:
        """Record a completed image in the gallery database and broadcast the event."""
        board_id = item.params.board_id or self._default_board_id
        if self._session_factory is None or board_id is None:
            return
        try:
            from backend.gallery.service import GalleryService

            async with self._session_factory() as session:
                service = GalleryService(session)
                record = await service.record_image(
                    item,
                    image_name,
                    board_id,
                    model_name,
                    request_serial_number=item.item_id,
                    nag_scale=item.params.nag_scale if nag_ran else None,
                    nag_tau=item.params.nag_tau if nag_ran else None,
                    nag_alpha=item.params.nag_alpha if nag_ran else None,
                    width=width,
                    height=height,
                    media_type=media_type,
                    num_frames=num_frames,
                    fps=fps,
                )
                await session.commit()
                created_at = (
                    record.created_at.strftime("%Y-%m-%d %H:%M:%S.%f")
                    if record.created_at
                    else None
                )
                event_data = {
                    "image_name": image_name,
                    "board_id": board_id,
                    "prompt": item.params.prompt,
                    "negative_prompt": item.params.negative_prompt,
                    "seed": item.params.seed,
                    "width": record.width,
                    "height": record.height,
                    "steps": item.params.steps,
                    "cfg": item.params.cfg,
                    "cfg_rescale_multiplier": item.params.cfg_rescale_multiplier,
                    "sampler": item.params.sampler,
                    "prediction_type": item.params.prediction_type,
                    "null_conditioning": item.params.null_conditioning,
                    "nag_scale": item.params.nag_scale if nag_ran else None,
                    "nag_tau": item.params.nag_tau if nag_ran else None,
                    "nag_alpha": item.params.nag_alpha if nag_ran else None,
                    "model_key": item.params.model_key,
                    "model_name": model_name,
                    "lora_keys": item.params.lora_keys,
                    "lora_strengths": item.params.lora_strengths,
                    "reference_images": item.params.reference_images,
                    "media_type": record.media_type or "image",
                    "num_frames": record.num_frames,
                    "fps": record.fps,
                    "starred": False,
                    "request_serial_number": record.request_serial_number,
                    "created_at": created_at,
                    "tags": [],
                }
            await self._broadcaster.broadcast_event("image_created", event_data)
        except Exception:
            logger.exception("Failed to record image %r in gallery", image_name)


def _save_image(pil_image: PILImage.Image) -> str:
    """Save image + thumbnail; return the image filename."""
    is_png = settings.image_format.lower() == "png"
    name = f"{uuid.uuid4().hex}.{'png' if is_png else 'jpg'}"
    save_kwargs: dict = {} if is_png else {"quality": settings.jpeg_quality}

    out = pil_image
    if not is_png and out.mode != "RGB":
        out = out.convert("RGB")

    settings.images_dir.mkdir(parents=True, exist_ok=True)
    out.save(settings.images_dir / name, **save_kwargs)

    thumb = out.copy()
    thumb.thumbnail(settings.thumbnail_size)
    settings.thumbnails_dir.mkdir(parents=True, exist_ok=True)
    thumb.save(settings.thumbnails_dir / name, **save_kwargs)

    return name


def _save_video(video_bytes: bytes, poster_pil: PILImage.Image) -> str:
    """Save an MP4 video + resized JPEG middle-frame poster thumbnail."""
    stem = uuid.uuid4().hex
    video_name = f"{stem}.mp4"
    thumb_name = f"{stem}.jpg"

    settings.images_dir.mkdir(parents=True, exist_ok=True)
    (settings.images_dir / video_name).write_bytes(video_bytes)

    thumb = poster_pil.copy()
    if thumb.mode != "RGB":
        thumb = thumb.convert("RGB")
    thumb.thumbnail(settings.thumbnail_size)
    settings.thumbnails_dir.mkdir(parents=True, exist_ok=True)
    thumb.save(
        settings.thumbnails_dir / thumb_name,
        format="JPEG",
        quality=settings.jpeg_quality,
    )

    return video_name
