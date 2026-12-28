from __future__ import annotations

import asyncio
import collections
import logging
import threading
import time
import types
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image as PILImage
import diffusers
from diffusers import SanaPAGPipeline

from backend.config import settings
from backend.domain import GenerationCancelled, QueueItem, ItemStatus
from backend.model_registry.bases import (
    EPSILON_SAMPLERS,
    FLOW_MATCH_SAMPLERS,
    sampler_conflict_error,
    spec_for,
)
from backend.pipeline.batcher import (
    get_critical_params,
    nag_requested,
    normalize_lora_pairs,
)
from backend.pipeline.capabilities import (
    capabilities_for,
    img2img_impl_for,
    pipeline_call_extras,
    prompt_encoder_for,
    unsupported_feature_error,
)
from backend.pipeline.preview import (
    X0_STASH_VARIANTS,
    latents_to_preview_image,
    PreviewBroadcaster,
)
from backend.pipeline.compel_encoder import (
    build_prompt_embeds,
    build_sana_prompt_embeds,
    build_sana_prompt_embeds_native,
    build_zimage_prompt_embeds,
)
from backend.pipeline.mem_stats import MemoryAdvisor
from backend.pipeline.nag import nag_context
from backend.prompt_utils import EMBEDDING_RE, expand_prompt

_BATCH_STATE_FILENAME = "batch_state.json"

_WINDOW_SIZE = 20  # generations used for images/sec calculation

_DIFFUSERS_TO_PEFT_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".lora.down.weight", ".lora_A.weight"),
    (".lora.up.weight", ".lora_B.weight"),
    (".lora_linear_layer.down.weight", ".lora_A.weight"),
    (".lora_linear_layer.up.weight", ".lora_B.weight"),
)


class _GenerationTimingTracker:
    """Rolling-window tracker for generation speed (images/sec)."""

    def __init__(self) -> None:
        self._samples: collections.deque[tuple[float, int]] = collections.deque(maxlen=_WINDOW_SIZE)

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

if TYPE_CHECKING:
    import torch
    from backend.queue.manager import QueueManager
    from backend.model_registry.loader import PipelineLoader
    from backend.model_registry.registry import ModelRegistry

from backend.pipeline.flow_match_scheduler import SDPipelineInferenceFlowMatchEulerDiscreteScheduler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature flag: use the scheduler's predicted-original-sample for previews
# instead of the current (noisy) latent.
#
# When True the step callback requests "pred_original_sample" from the
# scheduler and, if it is available, passes it to latents_to_preview_image.
# This gives a much cleaner preview from step ~10 onward, but not every
# scheduler exposes pred_original_sample — those fall back gracefully to the
# noisy latent.
#
# See PRED_ORIGINAL_SAMPLE_howto_enable.md for how to enable this.
# ---------------------------------------------------------------------------
USE_PRED_ORIGINAL_SAMPLE: bool = True  # ← set to True to enable

# Map domain sampler names → diffusers scheduler class names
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
    "euler_flowmatch_dynshift": ("SDPipelineInferenceFlowMatchEulerDiscreteScheduler", dict(shift=1, use_dynamic_shifting=True, time_shift_type='linear')),
    "euler_flowmatch_shift1": ("SDPipelineInferenceFlowMatchEulerDiscreteScheduler", dict(shift=1, use_dynamic_shifting=False, time_shift_type='linear')),
    "euler_flowmatch_shift8": ("SDPipelineInferenceFlowMatchEulerDiscreteScheduler", dict(shift=8, use_dynamic_shifting=False, time_shift_type='linear')),
    "ddim": ("DDIMScheduler", {}),
    "lms": ("LMSDiscreteScheduler", {}),
    "kdpm_2_a": ("KDPM2AncestralDiscreteScheduler", {}),
}

# SAMPLER_MAP keys that are (variants of) euler flow-match — the family the
# serialized custom schedulers of swap-less bases (openmoss) approximate, and
# the only family flow-prediction bases (sana) can run. Declared once in
# BASE_SPECS (bases.py); this is the same tuple, re-exported for the "sampler
# ignored" warning. Never used to swap anything.
_FLOW_MATCH_SAMPLERS = frozenset(FLOW_MATCH_SAMPLERS)

# SAMPLER_MAP must know a class for every sampler name the BaseSpec table
# declares — bases.py stays torch-free so the pairing is asserted here, at
# import time.
_declared_samplers = set(EPSILON_SAMPLERS) | set(FLOW_MATCH_SAMPLERS)
_missing_samplers = _declared_samplers - set(SAMPLER_MAP)
if _missing_samplers:
    raise RuntimeError(
        "BASE_SPECS declares samplers missing from SAMPLER_MAP: "
        f"{sorted(_missing_samplers)}"
    )

# Samplers that use Karras sigma sigmas
KARRAS_SAMPLERS = {"dpmpp_sde_k", "dpmpp_2m_sde_k"}


def _is_oom(exc: Exception) -> bool:
    """Return True if *exc* looks like a GPU/CPU out-of-memory error."""
    # torch.cuda.OutOfMemoryError is a RuntimeError subclass (PyTorch ≥ 2.0)
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    msg = str(exc).lower()
    return "out of memory" in msg or "outofmemory" in msg


def _should_use_nag(caps, params) -> bool:
    """Whether this batch must run with Normalized Attention Guidance
    (diffusers-ui-cx3): the base declares the capability AND the request asks
    for it (CFG-free run, non-blank negative, nag_scale > 1.0).

    Batch-level by construction: CriticalParams groups on the params half
    (``batcher.nag_requested``), so every item of a batch agrees once the model
    (and therefore the capability row) is shared.
    """
    return bool(caps.nag) and nag_requested(params)


def _flow_match_x0_estimate(sched, model_output, timestep, sample):
    """Denoised estimate x̂₀ = x_t − σ_t·v for a flow-match scheduler.

    Mirrors FlowMatchEulerDiscreteScheduler.step()'s pred_original_sample —
    including capturing sigma BEFORE step() advances _step_index (see
    diffusers-ui-bi4). Never raises: returns None when the scheduler doesn't
    quack like a flow-match one (or model_output is missing, e.g. test
    fakes), letting the preview fall back to the raw latent.
    """
    try:
        import torch
        if sched.step_index is None:
            sched._init_step_index(timestep)
        sigma = sched.sigmas[sched.step_index]
        return (sample.to(torch.float32)
                - sigma * model_output.to(torch.float32)).to(model_output.dtype)
    except Exception:
        return None  # preview embellishment must never break a run


class PipelineWorker:
    """
    Runs as a single asyncio background task.
    Drains the queue in batches and calls the diffusers pipeline.
    Saves output images to disk and records them in the gallery database.
    """

    def __init__(
        self,
        queue: QueueManager,
        registry: ModelRegistry,
        loader: PipelineLoader,
        broadcaster: PreviewBroadcaster,
        session_factory=None,
        default_board_id: str | None = None,
        embedding_service=None,
        lora_registry=None,
    ):
        self._queue = queue
        self._registry = registry
        self._loader = loader
        self._broadcaster = broadcaster
        self._session_factory = session_factory
        self._default_board_id = default_board_id
        self._embedding_service = embedding_service
        self._lora_registry = lora_registry
        self._running = False
        # _idle is SET when no generation is in flight; CLEARED while running one.
        self._idle = asyncio.Event()
        self._idle.set()
        # _paused is SET when the worker may pick up new work; CLEARED on pause.
        # The current batch always finishes before pausing takes effect.
        self._paused = asyncio.Event()
        self._paused.set()
        # Thread-safe event signalled by cancel_generation() and checked in the
        # pipeline step callback (which runs in a thread-pool thread).
        self._cancel_event = threading.Event()
        # Adaptive batch-size advisor: starts at probe=1, ramps up by +1 on each
        # successful run, regresses on OOM, and fits a power-law memory model.
        self._mem_advisor = MemoryAdvisor(device=settings.device)
        # Rolling-window timing tracker for ETA calculation.
        self._timing_tracker = _GenerationTimingTracker()
        # Key of the model currently loaded in the PipelineLoader. Used to
        # prefer same-model work when choosing the next batch, minimising
        # model swaps. None until the first batch loads a model.
        self._loaded_model_key: str | None = None
        # Track currently loaded LoRAs on the active pipeline instance to avoid
        # redundant load/unload cycles. A sentinel token stamped onto the
        # pipeline detects swaps/reloads without holding a strong reference.
        self._loaded_loras: set[str] = set()
        self._loaded_adapter_names: dict[str, str] = {}
        self._loaded_loras_token: object | None = None
        self._loras_dirty: bool = False

    async def run(self) -> None:
        """
        Main loop — scan the full queue depth to find compatible items and
        batch them together, then run inference.
        """
        self._running = True
        while self._running:
            # Pause before dequeuing the next batch (current batch always
            # completes first).
            await self._paused.wait()

            try:
                # Get exactly one item (blocks until available). When a model
                # is already loaded, prefer a pending item that uses it so we
                # minimise model-swap time.
                items = await self._queue.next_pending_batch_window(
                    0, limit=1, preferred_model_key=self._loaded_model_key
                )
            except asyncio.CancelledError:
                break
            if not items:
                continue

            pivot = items[0]

            crit = get_critical_params(pivot.params)
            pivot_rank = pivot.priority_value
            max_bs = self._mem_advisor.get_max_batch_size(crit.width * crit.height)
            batch = [pivot]
            if max_bs > 1:
                # Chunk by priority: a batch never mixes priority levels, so
                # only items sharing the pivot's exact rank can join it.
                rest = await self._queue.dequeue_matching(
                    lambda item, _crit=crit, _rank=pivot_rank:
                        item.priority_value == _rank and get_critical_params(item.params) == _crit,
                    max_bs - 1,
                )
                batch.extend(rest)

            if not self._running:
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
        return self._mem_advisor.max_batch_size_override

    @property
    def vae_slicing(self) -> bool:
        """Whether VAE slicing is forced on (batch-dimension decode split)."""
        return self._mem_advisor.vae_slicing

    @property
    def images_per_sec(self) -> float:
        """Rolling-window average images/sec over recent generations."""
        return self._timing_tracker.images_per_sec

    @property
    def _batch_state_path(self) -> Path:
        return settings.images_dir / _BATCH_STATE_FILENAME

    def save_batch_state(self) -> None:
        """Persist batch-size settings so they survive restarts."""
        try:
            self._mem_advisor.save_state(self._batch_state_path)
        except Exception:
            logger.warning("Failed to persist batch-size state", exc_info=True)

    def load_batch_state(self) -> None:
        """Load persisted batch-size settings (if available)."""
        try:
            self._mem_advisor.load_state(self._batch_state_path)
        except Exception:
            logger.warning("Failed to load batch-size state", exc_info=True)

    def set_max_batch_size(self, n: int) -> None:
        """Set a user cap on batch size (0 = auto, let the advisor decide).

        If the requested value is larger than the current probe the probe is
        bumped immediately so the new value takes effect on the next batch.
        If the requested value is smaller than or equal to the probe, the
        override is kept so the UI accurately reflects the chosen cap while
        the adaptive probe restarts from that value.
        """
        n = max(0, n)
        advisor = self._mem_advisor
        if n == 0:
            # Auto — clear any user cap, keep current probe.
            advisor.max_batch_size_override = 0
            logger.info("Max batch size set to 0 (auto, probe=%d)", advisor._probe_batch_size)
        elif n > advisor._probe_batch_size:
            # User wants larger batches than we've discovered.
            advisor.max_batch_size_override = n
            advisor._probe_batch_size = n
            logger.info("Max batch size set to %d (larger than probe; probe bumped)", n)
        else:
            # User wants smaller batches — start discovery from this point.
            advisor.max_batch_size_override = n
            advisor._probe_batch_size = n
            advisor._max_batch_size_is_known = False
            advisor._gen_count_at_current_batch_size = 0
            logger.info("Max batch size set to %d (reverting to discovery mode)", n)
        self.save_batch_state()

    def cancel_generation(self) -> None:
        """Request that the current in-flight generation be aborted.

        Thread-safe — sets a ``threading.Event`` that the pipeline step callback
        checks on every denoising step.  Returns immediately; the worker will
        cancel the current batch asynchronously.
        """
        self._cancel_event.set()

    def set_vae_slicing(self, enabled: bool) -> None:
        """Set the queue-level VAE slicing flag and persist it.

        Enabling also applies immediately to the currently loaded pipeline so
        the very next generation benefits. Disabling takes effect on the next
        model load (VAE slicing stays active on the loaded pipeline until then).
        """
        enabled = bool(enabled)
        self._mem_advisor.vae_slicing = enabled
        self.save_batch_state()
        if enabled:
            try:
                self._loader.enable_vae_slicing_on_loaded()
            except Exception:
                logger.exception("Failed to enable VAE slicing on the loaded pipeline")
        logger.info("VAE slicing %s", "enabled" if enabled else "disabled")

    def _force_enable_vae_slicing(self) -> None:
        """OOM fallback: turn on VAE slicing (persisted) unless already on."""
        if self.vae_slicing:
            return
        logger.warning("Force-enabling VAE slicing as an OOM fallback.")
        self.set_vae_slicing(True)

    def _reset_lora_cache_if_pipeline_changed(self, pipeline) -> None:
        """Clear tracked LoRA state when *pipeline* is a fresh instance.

        Stamps a sentinel token onto the pipeline rather than holding a strong
        reference to it, so ``PipelineLoader._unload()`` can still GC the old
        pipeline and reclaim VRAM immediately.
        """
        if (
            self._loaded_loras_token is not None
            and getattr(pipeline, "_loaded_loras_token", None) is self._loaded_loras_token
        ):
            return
        self._loaded_loras.clear()
        self._loaded_adapter_names.clear()
        self._loras_dirty = False
        token = object()
        self._loaded_loras_token = token
        pipeline._loaded_loras_token = token

    def _resolve_lora_location(self, lora_key: str) -> tuple[Path, str]:
        """Resolve a LoRA key (UUID, filename, or name) to (directory, weight_name)."""
        if self._lora_registry is not None:
            resolved = self._lora_registry.resolve_path(lora_key)
            if resolved is not None:
                return resolved.parent, resolved.name
        return settings.loras_dir, lora_key

    async def _load_loras(self, pipeline, batch: list[QueueItem], base: str) -> None:
        """Load and activate LoRAs for the current batch.

        Compares the batch's LoRA set against the currently loaded set and
        only loads/unloads when the set changes. After loading, sets the
        per-item adapter weights.

        The injection ROUTE follows the base's ``BaseSpec.lora_target``
        (diffusers-ui-pg6): native pipelines take adapters through their
        LoraPipeline mixin (``pipeline.load_lora_weights`` — which also runs
        the community-format converters for krea2/zimage); remote-code
        pipelines without a pipeline-level LoRA API (openmoss) get PEFT
        adapters injected directly on their ``ModelMixin`` transformer.
        """
        self._reset_lora_cache_if_pipeline_changed(pipeline)

        # Collect unique LoRA filenames from the batch
        batch_loras: dict[str, float] = {}
        for item in batch:
            for key, strength in normalize_lora_pairs(
                item.params.lora_keys, item.params.lora_strengths
            ):
                if key not in batch_loras:
                    batch_loras[key] = strength

        batch_lora_set = set(batch_loras.keys())
        if not batch_lora_set and not self._loaded_loras and not self._loras_dirty:
            return  # nothing to do — never touch pipeline LoRA state at all

        if spec_for(base).lora_target == "pipeline":
            def load_one(lora_key: str, adapter_name: str) -> None:
                lora_dir, weight_name = self._resolve_lora_location(lora_key)
                normalized_sd = self._maybe_normalize_mixed_lora_state_dict(
                    lora_dir / weight_name
                )
                if normalized_sd is not None:
                    pipeline.load_lora_weights(normalized_sd, adapter_name=adapter_name)
                else:
                    pipeline.load_lora_weights(
                        lora_dir, weight_name=weight_name, adapter_name=adapter_name
                    )
            def enable() -> None:
                pipeline.enable_lora()
            def set_weights(names: list[str], weights: list[float]) -> None:
                pipeline.set_adapters(names, adapter_weights=weights)
            def unload() -> None:
                pipeline.unload_lora_weights()
        else:
            # Attribute lookups stay INSIDE the closures: a no-op batch must not
            # require pipeline.transformer to exist.
            def load_one(lora_key: str, adapter_name: str) -> None:
                lora_dir, weight_name = self._resolve_lora_location(lora_key)
                weights_file = lora_dir / weight_name
                # State dicts may be bare (transformer module names),
                # ``transformer.``-prefixed, or ComfyUI-style with a
                # ``diffusion_model.`` prefix — resolve from the file.
                prefix = self._adapter_key_prefix(weights_file)
                normalized_sd = self._maybe_normalize_mixed_lora_state_dict(weights_file)
                if normalized_sd is not None:
                    pipeline.transformer.load_lora_adapter(
                        normalized_sd, adapter_name=adapter_name, prefix=prefix
                    )
                else:
                    pipeline.transformer.load_lora_adapter(
                        lora_dir,
                        weight_name=weight_name,
                        adapter_name=adapter_name,
                        prefix=prefix,
                    )
            def enable() -> None:
                pipeline.transformer.enable_lora()
            def set_weights(names: list[str], weights: list[float]) -> None:
                pipeline.transformer.set_adapters(names, weights=weights)
            def unload() -> None:
                pipeline.transformer.unload_lora()

        # Assign short, stable adapter names. Sorted so the same set always maps
        # the same file to the same name across batch boundaries.
        adapter_name_for = {
            filename: f"lora_adapter_{i}" for i, filename in enumerate(sorted(batch_lora_set))
        }

        # Skip reload if the LoRA set hasn't changed and the cache is clean
        if batch_lora_set == self._loaded_loras and not self._loras_dirty:
            # Same set — just update weights (they may differ per batch).
            # Reuse the adapter names recorded at load time so an earlier
            # partial failure doesn't drift the lora_adapter_N index.
            if batch_lora_set:
                ordered = sorted(batch_lora_set)
                adapter_names = [self._loaded_adapter_names[f] for f in ordered]
                weights = [batch_loras[f] for f in ordered]
                try:
                    await asyncio.to_thread(enable)
                    await asyncio.to_thread(set_weights, adapter_names, weights)
                except Exception:
                    self._loras_dirty = True
                    raise
            return

        # Unload previous LoRAs (or partial-load residue) before loading
        if self._loaded_loras or self._loras_dirty:
            await asyncio.to_thread(unload)
            self._loaded_loras.clear()
            self._loaded_adapter_names.clear()
            self._loras_dirty = False

        # Load new LoRAs
        if batch_lora_set:
            for filename in sorted(batch_lora_set):
                # Mark dirty before touching the pipeline: a load that fails
                # mid-way (e.g. succeeds on unet, fails on text_encoder) can
                # still leave adapter residue behind that must be unloaded.
                self._loras_dirty = True
                try:
                    await asyncio.to_thread(load_one, filename, adapter_name_for[filename])
                    self._loaded_loras.add(filename)
                    self._loaded_adapter_names[filename] = adapter_name_for[filename]
                except Exception as exc:
                    logger.error("Failed to load LoRA %s: %s", filename, exc)
                    # Skip this LoRA but continue with others
                    continue

            # Activate successfully loaded LoRAs with their weights
            ordered_loaded = sorted(self._loaded_loras)
            adapter_names = [self._loaded_adapter_names[f] for f in ordered_loaded]
            weights = [batch_loras[f] for f in ordered_loaded]
            if adapter_names:
                await asyncio.to_thread(enable)
                await asyncio.to_thread(set_weights, adapter_names, weights)
                self._loras_dirty = False

    @staticmethod
    def _adapter_key_prefix(weights_file) -> str | None:
        """State-dict prefix a transformer-level ``load_lora_adapter`` call
        must filter on (diffusers-ui-pg6). Reads only the safetensors header.

        ``None`` means the file uses bare transformer module names — pass no
        filter so every key is kept.
        """
        try:
            from safetensors import safe_open
            with safe_open(str(weights_file), framework="pt") as f:
                keys = list(f.keys())
        except Exception:
            return None
        if any(k.startswith("transformer.") for k in keys):
            return "transformer"
        if any(k.startswith("diffusion_model.") for k in keys):
            return "diffusion_model"
        return None

    @staticmethod
    def _maybe_normalize_mixed_lora_state_dict(
        weights_file: Path,
    ) -> dict[str, torch.Tensor] | None:
        """Normalize mixed PEFT/diffusers LoRA checkpoints to pure PEFT keys.

        Diffusers' ``convert_state_dict_to_diffusers()`` renames attention keys
        to ``.lora.down``/``.lora.up`` (or ``.lora_linear_layer.down``/``.up``)
        while leaving non-attention linear layers as ``.lora_A``/``.lora_B``.
        Because ``PeftAdapterMixin.load_lora_adapter`` inspects only the first
        sorted key, a mixed file causes diffusers to skip conversion and PEFT
        to silently drop all attention adapters.

        Inspects only the safetensors header on the common (non-mixed) path and
        returns ``None`` so pure PEFT, pure diffusers, and non-safetensors files
        keep the existing path-based load unchanged.
        """
        try:
            from safetensors import safe_open
            with safe_open(str(weights_file), framework="pt") as f:
                keys = list(f.keys())
        except Exception:
            return None

        diffusers_suffixes = tuple(old for old, _ in _DIFFUSERS_TO_PEFT_SUFFIXES)
        has_peft = any(".lora_A." in k or ".lora_B." in k for k in keys)
        has_diffusers = any(k.endswith(diffusers_suffixes) for k in keys)
        if not (has_peft and has_diffusers):
            return None

        from safetensors.torch import load_file
        state_dict = load_file(str(weights_file), device="cpu")
        normalized: dict[str, torch.Tensor] = {}
        rewritten = 0
        for key, tensor in state_dict.items():
            new_key = key
            for old_suffix, new_suffix in _DIFFUSERS_TO_PEFT_SUFFIXES:
                if key.endswith(old_suffix):
                    new_key = key[: -len(old_suffix)] + new_suffix
                    rewritten += 1
                    break
            normalized[new_key] = tensor

        logger.info(
            "Normalized %d mixed diffusers/PEFT LoRA keys in %s",
            rewritten,
            Path(weights_file).name,
        )
        return normalized

    async def _apply_embedding(self, pipeline, embedding_path: str, name: str) -> None:
        """Load a .safetensors TI and inject its weights into the text encoder.

        Tokens are named ``name.0``, ``name.1``, … where *name* is the
        embedding file stem (e.g. ``my_dog``).
        """
        import torch

        try:
            from safetensors.torch import load_file
            embeds_dict = load_file(embedding_path)
            tensor = embeds_dict[list(embeds_dict.keys())[0]]  # [num_vectors, dim]

            tokenizer = pipeline.tokenizer
            text_encoder = pipeline.text_encoder
            num_vectors = tensor.shape[0]

            tokens = [f"{name}.{i}" for i in range(num_vectors)]

            # Only add tokens that aren't already present (idempotent for
            # repeated batches with the same embedding).
            existing = set(tokenizer.get_vocab().keys())
            new_tokens = [t for t in tokens if t not in existing]
            if new_tokens:
                tokenizer.add_tokens(new_tokens)
                text_encoder.resize_token_embeddings(len(tokenizer))

            token_ids = tokenizer.convert_tokens_to_ids(tokens)
            with torch.no_grad():
                for i, tid in enumerate(token_ids):
                    text_encoder.get_input_embeddings().weight[tid] = tensor[i]

            logger.info("Applied TI embedding %r (%d vectors) from %s - mean weights %s", name, num_vectors, embedding_path, f'{tensor.mean(dim=1)}')
        except Exception as e:
            logger.error("Failed to apply TI embedding %s: %s", embedding_path, e)
            raise

    async def _resolve_prompt_embeddings(
        self, pipeline, prompts: list[str], neg_prompts: list[str]
    ) -> tuple[list[str], list[str]]:
        """Scan prompts for <name> tokens, load embeddings, rewrite prompts."""
        if self._embedding_service is None:
            return prompts, neg_prompts

        # 1. Collect all unique names from both prompt lists.
        all_text = " ".join(prompts + neg_prompts)
        names = set(EMBEDDING_RE.findall(all_text))
        if not names:
            return prompts, neg_prompts

        # 2. Load each embedding and patch the pipeline.
        loaded: dict[str, int] = {}  # name → num_vectors
        for name in names:
            entry = self._embedding_service.get(name)
            if entry is None:
                logger.warning("TI embedding %r not found in embeddings_dir", name)
                continue
            await self._apply_embedding(pipeline, entry.path, name)
            loaded[name] = entry.num_vectors

        if not loaded:
            return prompts, neg_prompts

        # 3. Rewrite prompts.
        return [expand_prompt(p, loaded) for p in prompts], [expand_prompt(p, loaded) for p in neg_prompts]

    async def _fail_batch(self, batch: list[QueueItem], error: str) -> None:
        """Fail every item of a batch with the same *error* (and log it once).

        The single way ``_run_batch`` reports work that cannot run at all —
        unknown model, unsupported feature, unusable sampler, load failure —
        so the message the queue shows is always the real cause, never a
        half-started generation that dies later.
        """
        for item in batch:
            await self._queue.mark_failed(item, error)
            await self._broadcaster.broadcast_event(
                "queue_item_failed",
                {"item_id": item.item_id, "error": error},
            )
        logger.error(error)

    async def _run_batch(self, batch: list[QueueItem]) -> bool:
        """Run a single batch: load model, generate, save, record.

        Returns True if the batch ended in an OOM (items have been requeued /
        failed by _handle_oom); False on success or non-OOM failure.
        """
        # Reset the cancel signal so this batch can run unless interrupted.
        self._cancel_event.clear()

        entry = self._registry.get(batch[0].params.model_key)
        if entry is None:
            error_msg = f"Model key {batch[0].params.model_key!r} not found in registry (have: {[e.key for e in self._registry.all()]})"
            await self._fail_batch(batch, error_msg)
            return False

        # Pre-flight gate: consult the per-base table BEFORE loading (loading is
        # the expensive step) and fail the batch with a clear message when the
        # request asks for something the base cannot do — img2img on the
        # flow-match bases, LoRAs on bases whose row sets loras=False (none
        # today), or a sampler from the wrong prediction family.
        caps = capabilities_for(entry.base)
        params = batch[0].params
        preflight_error = None
        if params.init_image and not caps.img2img:
            preflight_error = unsupported_feature_error(entry.base, "img2img")
        elif params.reference_images and (
                not caps.img2img or img2img_impl_for(entry.base) != "reference_edit"):
            # Multi-reference (diffusers-ui-2xi.5) is a reference_edit concept:
            # the FLUX.2 Klein __call__ reads image=[…] as multiple references for
            # one generation. On native/precomputed_timesteps bases the list would
            # be silently misread, so fail loud instead.
            preflight_error = unsupported_feature_error(entry.base, "multiple reference images")
        elif params.lora_keys and not caps.loras:
            preflight_error = unsupported_feature_error(entry.base, "LoRAs")
        elif caps.scheduler_swap:
            # A flow-prediction base given an epsilon sampler (SANA + the queue's
            # historical euler_a — diffusers-ui-43e) builds a scheduler that only
            # fails inside step(), minutes into the run; the reverse silently
            # generates noise. enqueue_batch rejects the same pair up front, so
            # this guard covers restored and resubmitted items. Swap-less bases
            # keep their serialized scheduler and ignore the sampler entirely.
            preflight_error = sampler_conflict_error(entry.base, params.sampler)
        if preflight_error is not None:
            await self._fail_batch(batch, preflight_error)
            return False

        try:
            pipeline = await asyncio.to_thread(self._loader.load, entry, self.vae_slicing)
        except Exception as exc:
            self._loaded_model_key = None
            await self._fail_batch(batch, f"Pipeline load failed: {exc}")
            return False

        self._loaded_model_key = entry.key

        # Base behaviour is table-driven (backend/pipeline/capabilities.py);
        # caps was resolved with the feature guard above.
        preview_variant = caps.preview_variant

        if caps.scheduler_swap:
            # The family guard already ran in the pre-flight gate above; a raise
            # here means the serialized config could not build this scheduler.
            try:
                await asyncio.to_thread(
                    self._apply_scheduler,
                    pipeline,
                    params.sampler,
                    params.prediction_type,
                )
            except Exception as exc:
                await self._fail_batch(
                    batch,
                    f"Sampler {params.sampler!r} could not be applied to model "
                    f"{entry.name!r}: {exc}",
                )
                return False
        else:
            # The base ships its own tuned scheduler (openmoss) — swapping it
            # would break the serialized shift semantics, and prediction_type
            # is ignored for such bases as well.
            if params.sampler not in _FLOW_MATCH_SAMPLERS:
                logger.warning(
                    "Base %r uses its serialized flow-match scheduler: sampler "
                    "%r and prediction_type are ignored.", entry.base,
                    params.sampler,
                )

        # Load and activate LoRAs for this batch
        try:
            await self._load_loras(pipeline, batch, entry.base)
        except Exception as exc:
            await self._fail_batch(batch, f"Failed to load LoRAs: {exc}")
            return False

        # Scan prompts for <name> TI tokens, load & rewrite
        raw_prompts = [item.params.prompt for item in batch]
        raw_neg = [item.params.negative_prompt for item in batch]
        prompts, neg_prompts = await self._resolve_prompt_embeddings(
            pipeline, raw_prompts, raw_neg
        )
        for i, p in enumerate(prompts):
            if p != raw_prompts[i]:
                logging.info(f"prompt {i}: '{raw_prompts[i]}' -> '{p}'")
        for i, p in enumerate(neg_prompts):
            if p != raw_neg[i]:
                logging.info(f"prompt {i}: '{raw_neg[i]}' -> '{p}'")


        for item in batch:
            await self._queue.mark_processing(item)

        seeds = [item.params.seed for item in batch]

        # Encode prompts.
        # When use_compel is ON (default), encode via Compel — this supports
        # weighted syntax and long prompts. CompelForSana handles SANA's Gemma
        # text encoder; CompelForZImage (compel>=2.7) the Z-Image Qwen3 chat
        # template (diffusers-ui-xt4). When OFF, pass raw strings and let the
        # pipeline encode internally. Encoding runs in a thread because it calls
        # the GPU-bound text encoder.
        # Per-item CFG-null choice (diffusers-ui-gs7): rows that asked for the
        # trained null need us to hold the negative embeddings, which both sana
        # encoders do — the choice is deliberately independent of use_compel.
        # The whole block fails loud: an encode error after mark_processing
        # would otherwise leave the batch stuck in "processing" (a raise that
        # escapes _run_batch is only logged by the worker loop).
        trained_null_flags = [i.params.null_conditioning == "trained" for i in batch]
        try:
            if entry.use_compel and caps.compel:
                encoder = prompt_encoder_for(entry.base)
                if encoder == "sana":
                    prompt_kwargs: dict = await asyncio.to_thread(
                        build_sana_prompt_embeds, pipeline, prompts, neg_prompts,
                        trained_null_flags,
                    )
                elif encoder == "zimage":
                    prompt_kwargs = await asyncio.to_thread(
                        build_zimage_prompt_embeds, pipeline, prompts, neg_prompts,
                    )
                else:
                    prompt_kwargs = await asyncio.to_thread(
                        build_prompt_embeds, pipeline, prompts, neg_prompts,
                        is_sdxl=(encoder == "sdxl"),
                    )
            elif caps.trained_null and any(
                wanted and not n.strip()
                for wanted, n in zip(trained_null_flags, neg_prompts)
            ):
                # Compel off, but a trained null is asked for: precompute with the
                # pipeline's own encoder — same prompt semantics as the raw-string
                # path, and the override becomes possible (diffusers-ui-gs7).
                prompt_kwargs = await asyncio.to_thread(
                    build_sana_prompt_embeds_native, pipeline, prompts, neg_prompts,
                    trained_null_flags,
                    guidance_scale=params.cfg,
                    complex_human_instruction=pipeline_call_extras(entry.base).get(
                        "complex_human_instruction"),
                )
            else:
                prompt_kwargs = {
                    "prompt": prompts if len(prompts) > 1 else prompts[0],
                }
                # Bases whose __call__ has no negative_prompt kwarg (FLUX.2
                # Klein — diffusers-ui-2xi.3) would TypeError on it; their
                # uncond branch is the pipeline's own "" encoding.
                if caps.negative_prompt:
                    prompt_kwargs["negative_prompt"] = (
                        neg_prompts if len(neg_prompts) > 1 else neg_prompts[0])
        except Exception as exc:
            logger.exception("Prompt encoding failed for base %s", entry.base)
            await self._fail_batch(batch, f"Prompt encoding failed: {exc}")
            return False

        # Metadata must describe the render: with no recovered y_embedding, a blank
        # negative used the encoded empty string whatever was asked. (Items with a
        # typed negative keep their value — the choice is inert there, and recording
        # "empty" would misdescribe a render that used their prompt.)
        if caps.trained_null and getattr(pipeline, "_sana_null_embed", None) is None:
            for item in batch:
                if (item.params.null_conditioning == "trained"
                        and not item.params.negative_prompt.strip()):
                    item.params.null_conditioning = "empty"

        # Metadata must describe the render (diffusers-ui-2xi.3): a base whose
        # raw-string path cannot receive the negative at all conditions its
        # uncond branch on the encoded "" whatever was typed — record "", the
        # null_conditioning rule again. (The Compel embeds path is excluded: it
        # hands the pipeline negative_prompt_embeds, which Klein does accept.)
        if not caps.negative_prompt and "negative_prompt" not in prompt_kwargs:
            for item in batch:
                if item.params.negative_prompt.strip():
                    logger.warning(
                        "Base %r has no negative_prompt kwarg — recording the "
                        "render's effective negative as empty", entry.base)
                    item.params.negative_prompt = ""

        # NAG decision + conditioning (diffusers-ui-cx3), once per batch.
        # It is batch-uniform by construction (CriticalParams groups on the
        # params half of the predicate and every item shares model_key → same
        # capability row). nag_embeds are the RAW text-encoder negative
        # embeddings (cap_feat_dim space) that nag_context refines internally;
        # the compel path already produced them, the raw-string path encodes
        # them here via the pipeline's own encoder.
        nag_active = _should_use_nag(caps, params)
        nag_embeds: list | None = None
        if nag_active:
            neg_embeds = prompt_kwargs.get("negative_prompt_embeds")
            if neg_embeds is None:
                try:
                    # encode neg_prompts as the *prompt* argument with CFG off:
                    # ZImagePipeline.encode_prompt returns (encoded_prompt, [])
                    # in that mode, so the negatives are the FIRST output.
                    neg_embeds, _ = await asyncio.to_thread(
                        pipeline.encode_prompt,
                        prompt=neg_prompts,
                        device=pipeline._execution_device,
                        do_classifier_free_guidance=False,
                    )
                except Exception as exc:
                    logger.exception("NAG negative encoding failed for base %s", entry.base)
                    await self._fail_batch(batch, f"NAG negative encoding failed: {exc}")
                    return False
            if neg_embeds:
                nag_embeds = list(neg_embeds)
                # At CFG==0 the pipeline never reads the negatives, so pull them
                # out of call_kwargs and let NAG own the negative stream. At
                # 0 < CFG <= 1 the pipeline's own uncond branch still needs them
                # and the two coexist (see nag.py's CFG-double handling).
                if params.cfg <= 0.0:
                    prompt_kwargs.pop("negative_prompt_embeds", None)
            else:
                nag_active = False

        # Mutable holder so the in-thread pipeline call can report whether the
        # NAG hook actually guided any step (drives the metadata rule below).
        nag_ran: dict[str, bool] = {"value": False}

        step_counter: dict[str, int] = {"n": 0}
        # snapped output dims — filled by _run_pipeline before the call; the
        # tiny decoders need them to unpack packed (token-sequence) latents.
        preview_dims: dict[str, int] = {}
        event_loop = asyncio.get_event_loop()

        def _emit_preview_frames(pipe, step_no: int, sample) -> None:
            """Decode + broadcast a preview frame for every batch item.
            Never raises — a preview failure must not break a run."""
            if sample is None:
                return
            for i, item in enumerate(batch):
                try:
                    preview = latents_to_preview_image(
                        sample[i: i + 1], variant=preview_variant,
                        pipeline=pipe,
                        height=preview_dims.get("height"),
                        width=preview_dims.get("width"),
                    )
                    asyncio.run_coroutine_threadsafe(
                        self._broadcaster.broadcast(
                            item.item_id, step_no, params.steps, preview
                        ),
                        event_loop,
                    )
                except Exception:
                    pass  # preview failure is non-fatal

        def on_step(pipe, step: int, timestep, callback_kwargs: dict) -> dict:
            # Check for user-requested cancellation on every denoising step.
            if self._cancel_event.is_set():
                raise GenerationCancelled()

            step_counter["n"] += 1
            # preview_variant None => this base's latent space has no decoder
            # here. The step callback still runs so cancellation stays
            # per-step, but decoding is skipped entirely.
            # "vae" (diffusers-ui-bi4) decodes the x̂₀ estimate with the
            # pipeline's own resident VAE; "taef1"/"taef2"/"taew21"
            # (diffusers-ui-j2a) decode it with the matching TAE-family tiny
            # decoder. The pipeline object is passed so preview.py can reach
            # pipeline.vae / pipeline._unpack_latents.
            if (preview_variant is not None
                    and step_counter["n"] % settings.preview_every_n_steps == 0):
                # ------------------------------------------------------------------
                # USE_PRED_ORIGINAL_SAMPLE block (disabled by default).
                # When enabled, prefer the scheduler's denoised estimate over the
                # raw noisy latent — produces a cleaner preview from ~step 10 on.
                # Sources checked in order:
                #   1. pipe.scheduler._last_pred_original_sample — set by our
                #      SDPipelineInferenceFlowMatchEulerDiscreteScheduler.step()
                #      override (and any future scheduler overrides).
                #      NOTE: callback_on_step_end_tensor_inputs cannot include
                #      "pred_original_sample" because diffusers validates that list
                #      against a fixed pipeline-defined whitelist; the scheduler
                #      attribute is the only reliable cross-scheduler path.
                #   2. callback_kwargs["latents"] — noisy-latent fallback for
                #      schedulers that set no attribute.
                # See PRED_ORIGINAL_SAMPLE_howto_enable.md to enable.
                # ------------------------------------------------------------------
                if USE_PRED_ORIGINAL_SAMPLE:
                    sample = getattr(pipe.scheduler, "_last_pred_original_sample", None)
                    if sample is None:
                        # Scheduler doesn't expose it — fall back gracefully.
                        sample = callback_kwargs.get("latents")
                else:
                    sample = callback_kwargs.get("latents")
                # ------------------------------------------------------------------

                _emit_preview_frames(pipe, step, sample)
            return callback_kwargs

        try:
            import torch
            generators = [
                torch.Generator(device=settings.seed_device).manual_seed(s)
                for s in seeds
            ]
            if isinstance(pipeline.scheduler,
                          SDPipelineInferenceFlowMatchEulerDiscreteScheduler) and pipeline.scheduler.config.use_dynamic_shifting:
                image_pixel_count = params.width * params.height
                # for linear shift, we go from 1 to 3 over 1 megapixel
                assert pipeline.scheduler.config.time_shift_type == 'linear'
                shift = 1.0 + 0.5 * (image_pixel_count / 1024 ** 2)
                pipeline.scheduler.set_shift(shift)

            # Fast-path: if cancellation was requested before inference started,
            # skip straight to the GenerationCancelled handler.
            if self._cancel_event.is_set():
                raise GenerationCancelled()

            # Reset peak-memory counter immediately before the pipeline call so
            # that capture_peak() below reflects only this inference run.
            self._mem_advisor.reset_peak()

            # AMP autocast:
            # - SD1/SDXL: float16 autocast resolves mixed dtype mismatches.
            # - bf16-native bases (SANA, ...): float16 autocast would be wrong —
            #   the capability table marks them fp16_autocast=False.
            # - CPU/MPS: no-op regardless.
            import contextlib
            if settings.device.startswith("cuda") and caps.fp16_autocast:
                _device_type = "cuda"
                _autocast_ctx = torch.amp.autocast(device_type=_device_type, dtype=torch.float16)
            else:
                _autocast_ctx = contextlib.nullcontext()

            def _run_pipeline():
                with _autocast_ctx:
                    _step = caps.resolution_step
                    w = max(256, round(params.width  / _step) * _step)
                    h = max(256, round(params.height / _step) * _step)
                    # preview unpacking (packed-latent bases) wants the REAL
                    # output dims, not the requested ones.
                    preview_dims.update(width=w, height=h)
                    call_kwargs = dict(
                        **prompt_kwargs,
                        width=w,
                        height=h,
                        num_inference_steps=params.steps,
                        generator=generators,
                    )
                    if caps.step_callback:
                        call_kwargs["callback_on_step_end"] = on_step
                        call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]
                    # else: custom __call__ signatures without these kwargs (openmoss)
                    # would TypeError on the extra params; their cancel/progress path
                    # is the scheduler-step wrapper (see the worker bead).
                    _img2img_cleanup = None
                    if params.init_image:
                        import PIL.Image as PILImage_
                        init_path = settings.images_dir / params.init_image
                        logger.warning("crop: init_path=%s exists=%s", init_path, init_path.exists())
                        init_pil = PILImage_.open(init_path).convert("RGB")
                        logger.warning("crop: init_pil loaded size=%s mode=%s", init_pil.size, init_pil.mode)
                        impl = img2img_impl_for(entry.base)
                        if params.crop_width > 0:
                            src_w, src_h = init_pil.size
                            out_w, out_h = params.width, params.height
                            logger.warning("crop: entering crop branch crop=(%s,%s,%s,%s) out=%sx%s src=%sx%s",
                                        params.crop_left, params.crop_top, params.crop_width, params.crop_height,
                                        out_w, out_h, src_w, src_h)
                            rough_w = min(params.crop_width * 1.2, 1.0)
                            rough_h = min(params.crop_height * 1.2, 1.0)
                            rough_l = max(params.crop_left - (rough_w - params.crop_width) / 2, 0.0)
                            rough_t = max(params.crop_top - (rough_h - params.crop_height) / 2, 0.0)
                            rough_l = min(rough_l, 1.0 - rough_w)
                            rough_t = min(rough_t, 1.0 - rough_h)
                            px_left = int(rough_l * src_w)
                            px_top = int(rough_t * src_h)
                            px_right = int((rough_l + rough_w) * src_w)
                            px_bottom = int((rough_t + rough_h) * src_h)
                            init_pil = init_pil.crop((px_left, px_top, px_right, px_bottom))
                            rough_out_w = int(out_w * 1.2)
                            rough_out_h = int(out_h * 1.2)
                            init_pil = init_pil.resize((rough_out_w, rough_out_h), PILImage.LANCZOS)
                            x0 = (rough_out_w - out_w) // 2
                            y0 = (rough_out_h - out_h) // 2
                            init_pil = init_pil.crop((x0, y0, x0 + out_w, y0 + out_h))
                            logger.warning("crop: after crop branch final size=%s", init_pil.size)
                        else:
                            if impl == "reference_edit":
                                # Squashing the source to the requested output
                                # dims distorts the subject — Klein conditions on
                                # the reference's own layout (diffusers-ui-2xi.2);
                                # let the pipeline do its aspect flooring instead.
                                logger.warning("reference_edit: passing un-squashed %s", init_pil.size)
                            else:
                                init_pil = init_pil.resize((params.width, params.height), PILImage.LANCZOS)
                                logger.warning("crop: after direct resize final size=%s", init_pil.size)
                        if impl == "precomputed_timesteps":
                            # Pre-compute truncated timesteps.
                            pipeline.scheduler.set_timesteps(params.steps, device=pipeline._execution_device)
                            init_t = min(int(params.steps * params.strength), params.steps)
                            t_start = max(params.steps - init_t, 0)
                            order = getattr(pipeline.scheduler, 'order', 1)
                            pipeline._img2img_timesteps = pipeline.scheduler.timesteps[t_start * order:]
                            pipeline._img2img_image = init_pil
                            logger.warning("crop: SANA img2img set _img2img_image=%s timesteps=%s",
                                        init_pil.size if init_pil else None,
                                        pipeline._img2img_timesteps.shape if hasattr(pipeline._img2img_timesteps, 'shape') else len(pipeline._img2img_timesteps))

                            # Patch scheduler.set_timesteps so that after
                            # retrieve_timesteps() generates the full schedule
                            # inside __call__, it immediately gets overwritten
                            # with our truncated schedule.
                            _orig_st = pipeline.scheduler.set_timesteps

                            def _patched_st(self, num_inference_steps=None, device=None, **kwargs):
                                _orig_st(num_inference_steps, device=device, **kwargs)
                                self.timesteps = pipeline._img2img_timesteps.to(
                                    device=device if device else self.timesteps.device)
                                self.sigmas = self.sigmas[-(len(self.timesteps) + 1):]  # keep sigmas aligned
                                pipeline._img2img_start_timestep = self.timesteps[:1]
                                self.set_begin_index(0)  # ← add this so scale_noise uses the right sigma

                            #def _patched_st(self, num_inference_steps=None, device=None, **kwargs):
                            #    _orig_st(num_inference_steps, device=device, **kwargs)
                            #    self.timesteps = pipeline._img2img_timesteps.to(device=device)
                            #    pipeline._img2img_start_timestep = self.timesteps[:1]
                            pipeline.scheduler.set_timesteps = types.MethodType(_patched_st, pipeline.scheduler)

                            def _img2img_cleanup():
                                pipeline._img2img_image = None
                                pipeline._img2img_start_timestep = None
                                if hasattr(pipeline, '_img2img_timesteps'):
                                    del pipeline._img2img_timesteps
                                pipeline.scheduler.set_timesteps = _orig_st
                        else:
                            # Klein treats a LIST of images as multiple references
                            # for ONE generation — never one-per-batch-item, so
                            # the whole batch shares this list (CriticalParams
                            # groups on init_image + reference_images to keep
                            # that safe; diffusers-ui-2xi.2 / -2xi.5). A single
                            # reference stays a plain PIL (the 2xi.2 contract).
                            refs: list = [init_pil]
                            for extra_name in params.reference_images:
                                extra_path = settings.images_dir / extra_name
                                if not extra_path.exists():
                                    raise FileNotFoundError(
                                        f"Reference image {extra_name!r} not found "
                                        f"under {settings.images_dir}")
                                refs.append(PILImage_.open(extra_path).convert("RGB"))
                            call_kwargs['image'] = refs if len(refs) > 1 else refs[0]
                            if impl != "reference_edit":
                                call_kwargs['strength'] = params.strength
                    if type(pipeline) is SanaPAGPipeline:
                        call_kwargs['guidance_scale'] = 0
                        call_kwargs['pag_scale'] = params.cfg
                        call_kwargs['pag_adaptive_scale'] = params.cfg_rescale_multiplier
                    else:
                        call_kwargs['guidance_scale'] = params.cfg
                        # Base-keyed extras (sana's binning/instruction flags).
                        call_kwargs.update(pipeline_call_extras(entry.base))
                        # guidance_rescale is an SD1/SDXL concept; bases whose
                        # __call__ rejects it (sana, flow-match customs) skip it.
                        if caps.cfg_rescale:
                            call_kwargs['guidance_rescale'] = params.cfg_rescale_multiplier
                    try:
                        #logger.warning(f"running pipeline with kwargs {call_kwargs}")
                        # AT MOST ONE temporary scheduler.step instance-patch,
                        # restored in the finally below. Two reasons to wrap:
                        #
                        # 1. step_callback=False (openmoss): no callback hook
                        #    exists, so cancellation rides the wrapper (worker
                        #    bead precedent), and since diffusers-ui-j2a the
                        #    preview frames are emitted from it too — do NOT
                        #    add a second scheduler patch.
                        # 2. X0_STASH_VARIANTS (diffusers-ui-bi4 + j2a): the
                        #    "vae"/taef1/taef2/taew21 previews need the
                        #    scheduler's denoised estimate x̂₀ = x_t − σ_t·v.
                        #    These bases keep their stock flow-match
                        #    scheduler (scheduler_swap=False) and its step()
                        #    does not expose x̂₀, so we stash it on
                        #    scheduler._last_pred_original_sample — the
                        #    attribute the USE_PRED_ORIGINAL_SAMPLE path in
                        #    on_step() already prefers.
                        _sched_step_restore = None
                        if not caps.step_callback or preview_variant in X0_STASH_VARIANTS:
                            orig_step = pipeline.scheduler.step

                            if not caps.step_callback:
                                def _wrapped_step(model_output, timestep, sample, *a, **kw):
                                    if self._cancel_event.is_set():
                                        raise GenerationCancelled()
                                    x0 = _flow_match_x0_estimate(
                                        pipeline.scheduler, model_output, timestep, sample)
                                    out = orig_step(
                                        model_output, timestep, sample, *a, **kw)
                                    if x0 is not None:
                                        pipeline.scheduler._last_pred_original_sample = x0
                                    # Progress + preview from the same wrapper:
                                    # broadcast needs frames, and this base has
                                    # no other per-step hook.
                                    step_counter["n"] += 1
                                    if (preview_variant is not None
                                            and step_counter["n"] % settings.preview_every_n_steps == 0):
                                        _emit_preview_frames(
                                            pipeline, step_counter["n"],
                                            x0 if x0 is not None else sample,
                                        )
                                    return out
                            else:
                                def _wrapped_step(model_output, timestep, sample, *a, **kw):
                                    x0 = _flow_match_x0_estimate(
                                        pipeline.scheduler, model_output, timestep, sample)
                                    out = orig_step(
                                        model_output, timestep, sample, *a, **kw)
                                    if x0 is not None:
                                        pipeline.scheduler._last_pred_original_sample = x0
                                    return out

                            pipeline.scheduler.step = _wrapped_step
                            _sched_step_restore = orig_step
                        # NAG wraps the whole pipeline call so its hooks live
                        # exactly for the denoising duration (diffusers-ui-cx3).
                        if nag_active:
                            _nag_ctx = nag_context(
                                pipeline, entry.base, nag_embeds,
                                scale=params.nag_scale, tau=params.nag_tau,
                                alpha=params.nag_alpha,
                            )
                        else:
                            _nag_ctx = contextlib.nullcontext(None)
                        try:
                            with _nag_ctx as _nag_state:
                                result = pipeline(**call_kwargs)
                            nag_ran["value"] = bool(
                                _nag_state is not None and _nag_state.applied)
                            return result
                        finally:
                            if _sched_step_restore is not None:
                                pipeline.scheduler.step = _sched_step_restore
                    finally:
                        if _img2img_cleanup is not None:
                            _img2img_cleanup()

            _t0 = time.perf_counter()
            result = await asyncio.to_thread(_run_pipeline)
            self._timing_tracker.record(time.perf_counter() - _t0, len(batch))

            # Capture peak memory and record the run in the advisor.
            peak_bytes = self._mem_advisor.capture_peak()
            pixel_area = params.width * params.height
            self._mem_advisor.record_success(pixel_area, len(batch), peak_bytes)

            for item, pil_image in zip(batch, result.images):
                image_name = await asyncio.to_thread(_save_image, pil_image)
                await self._queue.mark_completed(item, image_name)
                await self._broadcaster.broadcast_event(
                    "queue_item_completed",
                    {"item_id": item.item_id, "image_name": image_name},
                )
                await self._record_in_gallery(
                    item, image_name, entry.name,
                    nag_ran=nag_ran["value"],
                    width=pil_image.width,
                    height=pil_image.height,
                )

            return False  # success — no OOM

        except GenerationCancelled:
            logger.info("Generation cancelled by user — marking %d item(s) as cancelled.", len(batch))
            for item in batch:
                await self._queue.mark_cancelled(item)
                await self._broadcaster.broadcast_event(
                    "queue_item_cancelled",
                    {"item_id": item.item_id},
                )
            return False

        except Exception as exc:
            if _is_oom(exc):
                await self._handle_oom(batch, exc)
                return True
            else:
                logger.exception("Pipeline inference failed")
                for item in batch:
                    if item.status == ItemStatus.PROCESSING:
                        await self._queue.mark_failed(item, str(exc))
                        await self._broadcaster.broadcast_event(
                            "queue_item_failed",
                            {"item_id": item.item_id, "error": str(exc)},
                        )
                return False

    async def _handle_oom(self, batch: list[QueueItem], exc: Exception) -> None:
        """
        Respond to an out-of-memory error during inference.

        Strategy:
        - Free the VRAM cache immediately.
        - Notify the MemoryAdvisor so it regresses the probe batch size (halves it).
        - If the batch has more than one item, split it in half: immediately retry
          the first half and requeue the second half at the front of the queue.
        - If the batch is already a single item it cannot be split further;
          mark it as failed with a clear OOM message.
        """
        logger.exception("OOM during inference")  # log the actual traceback
        import torch
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        if len(batch) <= 1:
            # Single item — cannot split further.
            self._mem_advisor.record_oom(1)
            logger.error("OOM on single-item batch — failing item %s.", batch[0].item_id)
            await self._queue.mark_failed(
                batch[0],
                "Out of memory — try reducing image size or number of steps.",
            )
            await self._broadcaster.broadcast_event(
                "queue_item_failed",
                {"item_id": batch[0].item_id,
                 "error": "Out of memory — try reducing image size or number of steps."},
            )
            return

        # Record OOM and regress the probe.
        self._mem_advisor.record_oom(len(batch))

        # Staggered fallback: an OOM at batch size >1 also force-enables VAE
        # slicing (batch-dimension decode split), so the halved retry below runs
        # with lower decode VRAM. Persisted so future loads keep it.
        self._force_enable_vae_slicing()

        # Split the batch in half.
        mid = max(1, len(batch) // 2)
        first_half = batch[:mid]
        second_half = batch[mid:]

        logger.warning(
            "OOM with batch size %d — halving: retrying %d now, requeueing %d.",
            len(batch), len(first_half), len(second_half),
        )

        # Requeue the second half (re-inserted at its priority rank).
        await self._queue.requeue_items(second_half)

        # Immediately retry first half.
        _ = await self._run_batch(first_half)

    def _apply_scheduler(self, pipeline, sampler: str, prediction_type: str = 'default') -> None:
        """Swap the pipeline scheduler in-place based on the sampler name.

        Raises on any failure. Swallowing it would leave the pipeline holding a
        scheduler that disagrees with what the model predicts, and the real
        cause would only surface much later inside ``scheduler.step()`` — or not
        at all, as a silently wrong parameterisation. Callers report it as a
        failed batch before a single denoising step runs.
        """
        scheduler_class_name_and_kwargs = SAMPLER_MAP.get(sampler)
        if scheduler_class_name_and_kwargs is None:
            raise ValueError(f"Unknown sampler '{sampler}'")
        config = dict(pipeline.scheduler.config)
        scheduler_class_name, scheduler_kwargs = scheduler_class_name_and_kwargs
        is_flow_match = scheduler_class_name == "SDPipelineInferenceFlowMatchEulerDiscreteScheduler"
        if is_flow_match:
            scheduler_cls = SDPipelineInferenceFlowMatchEulerDiscreteScheduler
        else:
            scheduler_cls = getattr(diffusers, scheduler_class_name, None)
            if scheduler_cls is None:
                raise ValueError(f"No scheduler in diffusers for class name '{scheduler_class_name}'")
        if sampler in KARRAS_SAMPLERS:
            config["use_karras_sigmas"] = True
        # Apply prediction_type override when requested (skip for flow-match schedulers
        # which use their own step logic and don't accept this parameter).
        if prediction_type and prediction_type != 'default' and not is_flow_match:
            config["prediction_type"] = prediction_type
        config.update(**scheduler_kwargs)
        try:
            pipeline.scheduler = scheduler_cls.from_config(config, **scheduler_kwargs)
        except Exception as exc:
            raise ValueError(
                f"Could not build scheduler {scheduler_class_name} for sampler "
                f"'{sampler}': {exc}"
            ) from exc
        logger.debug(
            "scheduler swap %s → %s (prediction_type=%r)", sampler,
            scheduler_class_name,
            getattr(pipeline.scheduler.config, "prediction_type", None),
        )

    async def _record_in_gallery(
        self, item: QueueItem, image_name: str, model_name: str,
        *, nag_ran: bool = False,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        """Record a completed image in the gallery database and broadcast the event.

        ``nag_ran`` (diffusers-ui-cx3): True only when NAG actually drove this
        render — then the item's NAG hyper-parameters are recorded; otherwise the
        columns stay NULL so gallery metadata describes the render, not an inert
        request value (the null_conditioning rule again).

        ``width`` / ``height``: actual rendered pixel dimensions of the saved
        image (e.g. after snapping to ``caps.resolution_step``), defaulting to
        ``item.params.width`` / ``height`` when omitted.
        """
        board_id = item.params.board_id or self._default_board_id
        if self._session_factory is None or board_id is None:
            return
        try:
            from backend.gallery.service import GalleryService
            async with self._session_factory() as session:
                service = GalleryService(session)
                record = await service.record_image(
                    item, image_name, board_id, model_name,
                    request_serial_number=item.item_id,
                    nag_scale=item.params.nag_scale if nag_ran else None,
                    nag_tau=item.params.nag_tau if nag_ran else None,
                    nag_alpha=item.params.nag_alpha if nag_ran else None,
                    width=width,
                    height=height,
                )
                await session.commit()
                # Build event payload (same shape as _image_record_to_dict / _image_record_to_dict)
                created_at = record.created_at.strftime("%Y-%m-%d %H:%M:%S.%f") if record.created_at else None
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
                    # Same "describe the render" rule as the DB columns above.
                    "nag_scale": item.params.nag_scale if nag_ran else None,
                    "nag_tau": item.params.nag_tau if nag_ran else None,
                    "nag_alpha": item.params.nag_alpha if nag_ran else None,
                    "model_key": item.params.model_key,
                    "model_name": model_name,
                    "lora_keys": item.params.lora_keys,
                    "lora_strengths": item.params.lora_strengths,
                    "reference_images": item.params.reference_images,
                    "starred": False,
                    "request_serial_number": record.request_serial_number,
                    "created_at": created_at,
                    "tags": [],
                }
            await self._broadcaster.broadcast_event("image_created", event_data)
        except Exception:
            logger.exception("Failed to record image %r in gallery", image_name)


def _save_image(pil_image: PILImage.Image) -> str:
    """Save image + thumbnail; return the image filename.

    Format is driven by ``settings.image_format`` ("jpg" or "png"); JPEG gets
    ``settings.jpeg_quality`` and an RGB conversion (JPEG has no alpha).
    """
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

