"""Local in-process RenderBackend wrapping diffusers/torch inference."""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import TYPE_CHECKING, AsyncIterator

import numpy as np
from PIL import Image as PILImage
import diffusers
from diffusers import SanaPAGPipeline

from backend.config import settings
from backend.domain import GenerationCancelled, QueueItem
from backend.model_registry.bases import (
    EPSILON_SAMPLERS,
    FLOW_MATCH_SAMPLERS,
    sampler_conflict_error,
    spec_for,
)
from backend.pipeline.batcher import nag_requested, normalize_lora_pairs
from backend.pipeline.capabilities import (
    capabilities_for,
    img2img_impl_for,
    pipeline_call_extras,
    prompt_encoder_for,
    unsupported_feature_error,
)
from backend.pipeline.compel_encoder import (
    build_prompt_embeds,
    build_sana_prompt_embeds,
    build_sana_prompt_embeds_native,
    build_zimage_prompt_embeds,
)
from backend.pipeline.flow_match_scheduler import (
    SDPipelineInferenceFlowMatchEulerDiscreteScheduler,
)
from backend.pipeline.mem_stats import MemoryAdvisor
from backend.pipeline.nag import nag_context
from backend.pipeline.preview import X0_STASH_VARIANTS, latents_to_preview_image
from backend.prompt_utils import EMBEDDING_RE, expand_prompt
from backend.render_backend.progress import TqdmProgressHook
from backend.render_backend.protocol import (
    BatchCancelledEvent,
    BatchCompletedEvent,
    BatchFailedEvent,
    BatchOomEvent,
    BatchProcessingEvent,
    CompletedGeneration,
    ModelLoadingEvent,
    PreviewFrameEvent,
    RenderEvent,
    RenderStatusEvent,
    StepProgressEvent,
)

if TYPE_CHECKING:
    import torch
    from backend.model_registry.loader import PipelineLoader

logger = logging.getLogger(__name__)

_BATCH_STATE_FILENAME = "batch_state.json"

_DIFFUSERS_TO_PEFT_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".lora.down.weight", ".lora_A.weight"),
    (".lora.up.weight", ".lora_B.weight"),
    (".lora_linear_layer.down.weight", ".lora_A.weight"),
    (".lora_linear_layer.up.weight", ".lora_B.weight"),
)

# Feature flag: prefer scheduler's pred_original_sample for previews when available.
USE_PRED_ORIGINAL_SAMPLE: bool = True

# Map domain sampler names -> diffusers scheduler class names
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


def is_oom(exc: Exception) -> bool:
    """Return True if *exc* looks like a GPU/CPU out-of-memory error."""
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    msg = str(exc).lower()
    return "out of memory" in msg or "outofmemory" in msg


def should_use_nag(caps, params) -> bool:
    """Whether this batch must run with Normalized Attention Guidance."""
    return bool(caps.nag) and nag_requested(params)


def flow_match_x0_estimate(sched, model_output, timestep, sample):
    """Denoised estimate x̂₀ = x_t − σ_t·v for a flow-match scheduler."""
    try:
        import torch
        if sched.step_index is None:
            sched._init_step_index(timestep)
        sigma = sched.sigmas[sched.step_index]
        return (
            sample.to(torch.float32) - sigma * model_output.to(torch.float32)
        ).to(model_output.dtype)
    except Exception:
        return None


def _clear_cuda_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _filter_call_kwargs(pipe, call_kwargs: dict) -> dict:
    """Filter *call_kwargs* to parameters accepted by ``pipe.__call__``.

    If ``pipe.__call__`` accepts ``**kwargs``, returns *call_kwargs* unchanged.
    Prevents TypeError on video pipelines (e.g. ``WanPipeline``) that do not
    accept image-only kwargs.
    """
    try:
        sig = inspect.signature(pipe.__call__)
    except (TypeError, ValueError):
        return call_kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return call_kwargs
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in call_kwargs.items() if k in allowed}


def _build_zero_copy_wan_i2v(pipeline):
    """Construct a ``WanImageToVideoPipeline`` sharing *pipeline*'s loaded weights.

    Preserves ``expand_timesteps`` from ``pipeline.config`` so Wan 2.2 5B TI2V
    runs first-frame I2V with zero weight reload (diffusers-ui-dok.5).
    """
    if type(pipeline).__name__ == "WanImageToVideoPipeline":
        return pipeline
    from diffusers import WanImageToVideoPipeline

    cfg = getattr(pipeline, "config", None)
    expand_timesteps = bool(getattr(cfg, "expand_timesteps", False))
    init_kwargs: dict = {
        "transformer": pipeline.transformer,
        "text_encoder": pipeline.text_encoder,
        "tokenizer": pipeline.tokenizer,
        "vae": pipeline.vae,
        "scheduler": pipeline.scheduler,
        "expand_timesteps": expand_timesteps,
    }
    for optional_attr in ("transformer_2", "image_encoder", "image_processor"):
        val = getattr(pipeline, optional_attr, None)
        if val is not None:
            init_kwargs[optional_attr] = val
    i2v_pipe = WanImageToVideoPipeline(**init_kwargs)
    # Preserve CPU-offload hooks registered on the source pipeline so
    # ``i2v_pipe.maybe_free_model_hooks()`` offloads components after I2V.
    src_hooks = getattr(pipeline, "_all_hooks", None)
    if src_hooks:
        i2v_pipe._all_hooks = list(src_hooks)
    return i2v_pipe


def _extract_middle_frame_pil(frames) -> PILImage.Image:
    """Extract the middle frame of a video sequence as an RGB ``PIL.Image``.

    Guards float32/float16 frames in ``[0.0, 1.0]`` by clamping and scaling
    to ``uint8`` before constructing the PIL image.
    """
    mid_frame = frames[len(frames) // 2]
    if isinstance(mid_frame, PILImage.Image):
        return mid_frame.convert("RGB")
    arr = np.asarray(mid_frame)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return PILImage.fromarray(arr).convert("RGB")


def _encode_video_output(frames, fps: int) -> tuple[bytes, PILImage.Image]:
    """Export video *frames* to MP4 bytes and extract the middle-frame poster."""
    from diffusers.utils import export_to_video

    poster_pil = _extract_middle_frame_pil(frames)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "output.mp4"
        export_to_video(frames, str(tmp_path), fps=fps)
        mp4_bytes = tmp_path.read_bytes()
    return mp4_bytes, poster_pil


def _maybe_enable_staged_cpu_offload(active_pipe) -> None:
    """Enable component-level CPU offload on CUDA for 16 GB VRAM budgets."""
    if not settings.device.startswith("cuda"):
        return
    if hasattr(active_pipe, "enable_model_cpu_offload"):
        transformer = getattr(active_pipe, "transformer", None)
        if getattr(transformer, "_hf_hook", None) is None:
            active_pipe.enable_model_cpu_offload(device=settings.device)
    vae = getattr(active_pipe, "vae", None)
    if vae is not None and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()


def _staged_cpu_post_cleanup(active_pipe) -> None:
    """Offload staged-CPU components back to CPU and clear CUDA cache.

    Runs in ``finally`` after both normal completion and mid-run cancellation
    so no component (including the FP8 transformer when aborted mid-denoise)
    remains stranded on CUDA.
    """
    if not settings.device.startswith("cuda"):
        return
    if hasattr(active_pipe, "maybe_free_model_hooks"):
        try:
            active_pipe.maybe_free_model_hooks()
        except Exception:
            pass
    for attr in ("text_encoder", "transformer", "transformer_2", "vae"):
        mod = getattr(active_pipe, attr, None)
        if mod is None:
            continue
        hook = getattr(mod, "_hf_hook", None)
        if hook is not None:
            offload_fn = getattr(hook, "offload", None)
            if callable(offload_fn):
                try:
                    offload_fn(mod)
                except Exception:
                    pass
        else:
            try:
                mod.to("cpu")
            except Exception:
                pass
    _clear_cuda_cache()


class LocalRenderBackend:
    """In-process diffusers RenderBackend for local GPU/MPS/CPU execution."""

    def __init__(
        self,
        loader: PipelineLoader,
        embedding_service=None,
        lora_registry=None,
        images_dir_getter=None,
    ) -> None:
        self._loader = loader
        self._embedding_service = embedding_service
        self._lora_registry = lora_registry
        self._images_dir_getter = images_dir_getter or (lambda: settings.images_dir)
        self._cancel_event = threading.Event()
        self._mem_advisor = MemoryAdvisor(device=settings.device)
        self._loaded_model_key: str | None = None
        self._loaded_loras: set[str] = set()
        self._loaded_adapter_names: dict[str, str] = {}
        self._loaded_loras_token: object | None = None
        self._loras_dirty: bool = False

    @property
    def loaded_model_key(self) -> str | None:
        return self._loaded_model_key

    @property
    def max_batch_size(self) -> int:
        return self._mem_advisor.max_batch_size_override

    @property
    def probe_batch_size(self) -> int:
        return self._mem_advisor._probe_batch_size

    @property
    def vae_slicing(self) -> bool:
        return self._mem_advisor.vae_slicing

    @property
    def _batch_state_path(self) -> Path:
        return self._images_dir_getter() / _BATCH_STATE_FILENAME

    def save_batch_state(self) -> None:
        try:
            self._mem_advisor.save_state(self._batch_state_path)
        except Exception:
            logger.warning("Failed to persist batch-size state", exc_info=True)

    def load_batch_state(self) -> None:
        try:
            self._mem_advisor.load_state(self._batch_state_path)
        except Exception:
            logger.warning("Failed to load batch-size state", exc_info=True)

    def set_max_batch_size(self, n: int) -> None:
        n = max(0, n)
        advisor = self._mem_advisor
        if n == 0:
            advisor.max_batch_size_override = 0
            logger.info("Max batch size set to 0 (auto, probe=%d)", advisor._probe_batch_size)
        elif n > advisor._probe_batch_size:
            advisor.max_batch_size_override = n
            advisor._probe_batch_size = n
            logger.info("Max batch size set to %d (larger than probe; probe bumped)", n)
        else:
            advisor.max_batch_size_override = n
            advisor._probe_batch_size = n
            advisor._max_batch_size_is_known = False
            advisor._gen_count_at_current_batch_size = 0
            logger.info("Max batch size set to %d (reverting to discovery mode)", n)
        self.save_batch_state()

    def set_vae_slicing(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self._mem_advisor.vae_slicing = enabled
        self.save_batch_state()
        if enabled:
            try:
                self._loader.enable_vae_slicing_on_loaded()
            except Exception:
                logger.exception("Failed to enable VAE slicing on the loaded pipeline")
        logger.info("VAE slicing %s", "enabled" if enabled else "disabled")

    def force_enable_vae_slicing(self) -> None:
        if self.vae_slicing:
            return
        logger.warning("Force-enabling VAE slicing as an OOM fallback.")
        self.set_vae_slicing(True)

    async def get_max_batch_size(self, pixel_area: int, model_entry=None) -> int:
        if model_entry is not None:
            try:
                if capabilities_for(model_entry.base).media_type == "video":
                    return 1
            except KeyError:
                pass
        return self._mem_advisor.get_max_batch_size(pixel_area)

    def request_cancel(self) -> None:
        self._cancel_event.set()

    async def cancel(self) -> None:
        self._cancel_event.set()

    async def unload_model(self) -> bool:
        if self._loader.loaded_key is None:
            self._loaded_model_key = None
            return False
        await asyncio.to_thread(self._loader.unload)
        self._loaded_model_key = None
        return True

    def record_oom(self, batch_size: int) -> None:
        _clear_cuda_cache()
        self._mem_advisor.record_oom(batch_size)
        if batch_size > 1:
            self.force_enable_vae_slicing()

    # ------------------------------------------------------------------
    # LoRA & TI embedding helpers
    # ------------------------------------------------------------------

    def _reset_lora_cache_if_pipeline_changed(self, pipeline) -> None:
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
        if self._lora_registry is not None:
            resolved = self._lora_registry.resolve_path(lora_key)
            if resolved is not None:
                return resolved.parent, resolved.name
        return settings.loras_dir, lora_key

    async def _load_loras(self, pipeline, batch: list[QueueItem], base: str) -> None:
        self._reset_lora_cache_if_pipeline_changed(pipeline)

        batch_loras: dict[str, float] = {}
        for item in batch:
            for key, strength in normalize_lora_pairs(
                item.params.lora_keys, item.params.lora_strengths
            ):
                if key not in batch_loras:
                    batch_loras[key] = strength

        batch_lora_set = set(batch_loras.keys())
        if not batch_lora_set and not self._loaded_loras and not self._loras_dirty:
            return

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
            def load_one(lora_key: str, adapter_name: str) -> None:
                lora_dir, weight_name = self._resolve_lora_location(lora_key)
                weights_file = lora_dir / weight_name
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

        adapter_name_for = {
            filename: f"lora_adapter_{i}" for i, filename in enumerate(sorted(batch_lora_set))
        }

        if batch_lora_set == self._loaded_loras and not self._loras_dirty:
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

        if self._loaded_loras or self._loras_dirty:
            await asyncio.to_thread(unload)
            self._loaded_loras.clear()
            self._loaded_adapter_names.clear()
            self._loras_dirty = False

        if batch_lora_set:
            for filename in sorted(batch_lora_set):
                self._loras_dirty = True
                try:
                    await asyncio.to_thread(load_one, filename, adapter_name_for[filename])
                    self._loaded_loras.add(filename)
                    self._loaded_adapter_names[filename] = adapter_name_for[filename]
                except Exception as exc:
                    logger.error("Failed to load LoRA %s: %s", filename, exc)
                    continue

            ordered_loaded = sorted(self._loaded_loras)
            adapter_names = [self._loaded_adapter_names[f] for f in ordered_loaded]
            weights = [batch_loras[f] for f in ordered_loaded]
            if adapter_names:
                await asyncio.to_thread(enable)
                await asyncio.to_thread(set_weights, adapter_names, weights)
                self._loras_dirty = False

    @staticmethod
    def _adapter_key_prefix(weights_file) -> str | None:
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
        import torch

        try:
            from safetensors.torch import load_file
            embeds_dict = load_file(embedding_path)
            tensor = embeds_dict[list(embeds_dict.keys())[0]]

            tokenizer = pipeline.tokenizer
            text_encoder = pipeline.text_encoder
            num_vectors = tensor.shape[0]

            tokens = [f"{name}.{i}" for i in range(num_vectors)]

            existing = set(tokenizer.get_vocab().keys())
            new_tokens = [t for t in tokens if t not in existing]
            if new_tokens:
                tokenizer.add_tokens(new_tokens)
                text_encoder.resize_token_embeddings(len(tokenizer))

            token_ids = tokenizer.convert_tokens_to_ids(tokens)
            with torch.no_grad():
                for i, tid in enumerate(token_ids):
                    text_encoder.get_input_embeddings().weight[tid] = tensor[i]

            logger.info(
                "Applied TI embedding %r (%d vectors) from %s - mean weights %s",
                name, num_vectors, embedding_path, f"{tensor.mean(dim=1)}",
            )
        except Exception as e:
            logger.error("Failed to apply TI embedding %s: %s", embedding_path, e)
            raise

    async def _resolve_prompt_embeddings(
        self, pipeline, prompts: list[str], neg_prompts: list[str]
    ) -> tuple[list[str], list[str]]:
        if self._embedding_service is None:
            return prompts, neg_prompts

        all_text = " ".join(prompts + neg_prompts)
        names = set(EMBEDDING_RE.findall(all_text))
        if not names:
            return prompts, neg_prompts

        loaded: dict[str, int] = {}
        for name in names:
            entry = self._embedding_service.get(name)
            if entry is None:
                logger.warning("TI embedding %r not found in embeddings_dir", name)
                continue
            await self._apply_embedding(pipeline, entry.path, name)
            loaded[name] = entry.num_vectors

        if not loaded:
            return prompts, neg_prompts

        return (
            [expand_prompt(p, loaded) for p in prompts],
            [expand_prompt(p, loaded) for p in neg_prompts],
        )

    def _apply_scheduler(
        self, pipeline, sampler: str, prediction_type: str = "default"
    ) -> None:
        scheduler_class_name_and_kwargs = SAMPLER_MAP.get(sampler)
        if scheduler_class_name_and_kwargs is None:
            raise ValueError(f"Unknown sampler '{sampler}'")
        config = dict(pipeline.scheduler.config)
        scheduler_class_name, scheduler_kwargs = scheduler_class_name_and_kwargs
        is_flow_match = (
            scheduler_class_name == "SDPipelineInferenceFlowMatchEulerDiscreteScheduler"
        )
        if is_flow_match:
            scheduler_cls = SDPipelineInferenceFlowMatchEulerDiscreteScheduler
        else:
            scheduler_cls = getattr(diffusers, scheduler_class_name, None)
            if scheduler_cls is None:
                raise ValueError(
                    f"No scheduler in diffusers for class name '{scheduler_class_name}'"
                )
        if sampler in KARRAS_SAMPLERS:
            config["use_karras_sigmas"] = True
        if prediction_type and prediction_type != "default" and not is_flow_match:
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
            "scheduler swap %s -> %s (prediction_type=%r)",
            sampler,
            scheduler_class_name,
            getattr(pipeline.scheduler.config, "prediction_type", None),
        )

    # ------------------------------------------------------------------
    # Main inference stream
    # ------------------------------------------------------------------

    async def render_batch(
        self, batch: list[QueueItem], model_entry
    ) -> AsyncIterator[RenderEvent]:
        self._cancel_event.clear()

        entry = model_entry
        caps = capabilities_for(entry.base)
        params = batch[0].params

        # Pre-flight gate before expensive model load
        preflight_error = None
        if params.init_image and not caps.img2img:
            preflight_error = unsupported_feature_error(entry.base, "img2img")
        elif params.reference_images and (
            not caps.img2img or img2img_impl_for(entry.base) != "reference_edit"
        ):
            preflight_error = unsupported_feature_error(
                entry.base, "multiple reference images"
            )
        elif params.lora_keys and not caps.loras:
            preflight_error = unsupported_feature_error(entry.base, "LoRAs")
        elif caps.scheduler_swap:
            preflight_error = sampler_conflict_error(entry.base, params.sampler)
        if preflight_error is not None:
            yield BatchFailedEvent(error=preflight_error, preflight=True)
            return

        yield ModelLoadingEvent(model_key=entry.key, model_name=entry.name)
        try:
            if self._loader.loaded_key == entry.key:
                pipeline = await asyncio.to_thread(
                    self._loader.load, entry, self.vae_slicing
                )
            else:
                yield RenderStatusEvent(
                    stage="loading_model",
                    model_name=entry.name,
                    message=f"Loading {entry.name}…",
                )
                event_loop = asyncio.get_running_loop()
                load_status_q: asyncio.Queue[RenderStatusEvent | None] = asyncio.Queue()

                def _load_with_hook():
                    with TqdmProgressHook(
                        model_name=entry.name,
                        on_status=lambda ev: event_loop.call_soon_threadsafe(
                            load_status_q.put_nowait, ev
                        ),
                    ):
                        return self._loader.load(entry, self.vae_slicing)

                load_task = asyncio.create_task(asyncio.to_thread(_load_with_hook))
                load_task.add_done_callback(
                    lambda _t: load_status_q.put_nowait(None)
                )
                while True:
                    status_ev = await load_status_q.get()
                    if status_ev is None:
                        break
                    yield status_ev
                pipeline = await load_task
        except Exception as exc:
            self._loaded_model_key = None
            yield BatchFailedEvent(error=f"Pipeline load failed: {exc}", preflight=True)
            return

        self._loaded_model_key = entry.key
        preview_variant = caps.preview_variant

        if caps.scheduler_swap:
            try:
                await asyncio.to_thread(
                    self._apply_scheduler,
                    pipeline,
                    params.sampler,
                    params.prediction_type,
                )
            except Exception as exc:
                yield BatchFailedEvent(
                    error=(
                        f"Sampler {params.sampler!r} could not be applied to model "
                        f"{entry.name!r}: {exc}"
                    ),
                    preflight=True,
                )
                return
        else:
            if params.sampler not in _FLOW_MATCH_SAMPLERS:
                logger.warning(
                    "Base %r uses its serialized flow-match scheduler: sampler "
                    "%r and prediction_type are ignored.",
                    entry.base,
                    params.sampler,
                )

        lora_keys_in_batch = sorted(
            {k for item in batch for k in (item.params.lora_keys or [])}
        )
        if lora_keys_in_batch:
            yield RenderStatusEvent(
                stage="loading_loras",
                model_name=entry.name,
                message=(
                    "Applying LoRA…"
                    if len(lora_keys_in_batch) == 1
                    else f"Applying {len(lora_keys_in_batch)} LoRAs…"
                ),
                detail=", ".join(lora_keys_in_batch),
            )
        try:
            await self._load_loras(pipeline, batch, entry.base)
        except Exception as exc:
            yield BatchFailedEvent(error=f"Failed to load LoRAs: {exc}", preflight=True)
            return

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

        yield BatchProcessingEvent(item_ids=[item.item_id for item in batch])
        yield RenderStatusEvent(
            stage="encoding_prompts",
            model_name=entry.name,
            message="Encoding prompts…",
        )

        seeds = [item.params.seed for item in batch]
        trained_null_flags = [i.params.null_conditioning == "trained" for i in batch]

        from backend.pipeline import worker as _worker_mod

        try:
            if entry.use_compel and caps.compel:
                encoder = prompt_encoder_for(entry.base)
                if encoder == "sana":
                    prompt_kwargs: dict = await asyncio.to_thread(
                        _worker_mod.build_sana_prompt_embeds,
                        pipeline,
                        prompts,
                        neg_prompts,
                        trained_null_flags,
                    )
                elif encoder == "zimage":
                    prompt_kwargs = await asyncio.to_thread(
                        _worker_mod.build_zimage_prompt_embeds, pipeline, prompts, neg_prompts
                    )
                else:
                    prompt_kwargs = await asyncio.to_thread(
                        _worker_mod.build_prompt_embeds,
                        pipeline,
                        prompts,
                        neg_prompts,
                        is_sdxl=(encoder == "sdxl"),
                    )
            elif caps.trained_null and any(
                wanted and not n.strip()
                for wanted, n in zip(trained_null_flags, neg_prompts)
            ):
                prompt_kwargs = await asyncio.to_thread(
                    _worker_mod.build_sana_prompt_embeds_native,
                    pipeline,
                    prompts,
                    neg_prompts,
                    trained_null_flags,
                    guidance_scale=params.cfg,
                    complex_human_instruction=pipeline_call_extras(entry.base).get(
                        "complex_human_instruction"
                    ),
                )
            else:
                prompt_kwargs = {
                    "prompt": prompts if len(prompts) > 1 else prompts[0],
                }
                if caps.negative_prompt:
                    prompt_kwargs["negative_prompt"] = (
                        neg_prompts if len(neg_prompts) > 1 else neg_prompts[0]
                    )
        except Exception as exc:
            logger.exception("Prompt encoding failed for base %s", entry.base)
            yield BatchFailedEvent(error=f"Prompt encoding failed: {exc}")
            return

        # Effective metadata overrides ("metadata describes the render")
        effective_nulls: dict[int, str] = {}
        if caps.trained_null and getattr(pipeline, "_sana_null_embed", None) is None:
            for item in batch:
                if (
                    item.params.null_conditioning == "trained"
                    and not item.params.negative_prompt.strip()
                ):
                    item.params.null_conditioning = "empty"
                    effective_nulls[item.item_id] = "empty"

        effective_negs: dict[int, str] = {}
        if not caps.negative_prompt and "negative_prompt" not in prompt_kwargs:
            for item in batch:
                if item.params.negative_prompt.strip():
                    logger.warning(
                        "Base %r has no negative_prompt kwarg — recording the "
                        "render's effective negative as empty",
                        entry.base,
                    )
                    item.params.negative_prompt = ""
                    effective_negs[item.item_id] = ""

        nag_active = should_use_nag(caps, params)
        nag_embeds: list | None = None
        if nag_active:
            neg_embeds = prompt_kwargs.get("negative_prompt_embeds")
            if neg_embeds is None:
                try:
                    neg_embeds, _ = await asyncio.to_thread(
                        pipeline.encode_prompt,
                        prompt=neg_prompts,
                        device=pipeline._execution_device,
                        do_classifier_free_guidance=False,
                    )
                except Exception as exc:
                    logger.exception("NAG negative encoding failed for base %s", entry.base)
                    yield BatchFailedEvent(error=f"NAG negative encoding failed: {exc}")
                    return
            if neg_embeds:
                nag_embeds = list(neg_embeds)
                if params.cfg <= 0.0:
                    prompt_kwargs.pop("negative_prompt_embeds", None)
            else:
                nag_active = False

        nag_ran: dict[str, bool] = {"value": False}
        step_counter: dict[str, int] = {"n": 0}
        preview_dims: dict[str, int] = {}
        event_loop = asyncio.get_running_loop()
        preview_queue: asyncio.Queue[StepProgressEvent | PreviewFrameEvent | None] = asyncio.Queue()

        def _effective_total_steps(pipe) -> int:
            timesteps = getattr(getattr(pipe, "scheduler", None), "timesteps", None)
            if timesteps is not None:
                try:
                    n = len(timesteps)
                    if n > 0:
                        return n
                except TypeError:
                    pass
            return params.steps

        def _emit_step_progress(pipe, step_no: int) -> None:
            event_loop.call_soon_threadsafe(
                preview_queue.put_nowait,
                StepProgressEvent(
                    item_id=batch[0].item_id,
                    step=step_no,
                    total_steps=_effective_total_steps(pipe),
                ),
            )

        def _emit_preview_frames(pipe, step_no: int, sample) -> None:
            if sample is None:
                return
            for i, item in enumerate(batch):
                try:
                    preview = _worker_mod.latents_to_preview_image(
                        sample[i : i + 1],
                        variant=preview_variant,
                        pipeline=pipe,
                        height=preview_dims.get("height"),
                        width=preview_dims.get("width"),
                    )
                    event_loop.call_soon_threadsafe(
                        preview_queue.put_nowait,
                        PreviewFrameEvent(
                            item_id=item.item_id,
                            step=step_no,
                            total_steps=params.steps,
                            jpeg_bytes=preview,
                        ),
                    )
                except Exception:
                    pass

        def on_step(pipe, step: int, timestep, callback_kwargs: dict) -> dict:
            if self._cancel_event.is_set():
                raise GenerationCancelled()

            step_counter["n"] += 1
            _emit_step_progress(pipe, step_counter["n"])
            if (
                preview_variant is not None
                and step_counter["n"] % settings.preview_every_n_steps == 0
            ):
                if USE_PRED_ORIGINAL_SAMPLE:
                    sample = getattr(pipe.scheduler, "_last_pred_original_sample", None)
                    if sample is None:
                        sample = callback_kwargs.get("latents")
                else:
                    sample = callback_kwargs.get("latents")

                _emit_preview_frames(pipe, step, sample)
            return callback_kwargs

        try:
            import torch

            generators = [
                torch.Generator(device=settings.seed_device).manual_seed(s)
                for s in seeds
            ]
            if (
                isinstance(
                    pipeline.scheduler,
                    SDPipelineInferenceFlowMatchEulerDiscreteScheduler,
                )
                and pipeline.scheduler.config.use_dynamic_shifting
            ):
                image_pixel_count = params.width * params.height
                assert pipeline.scheduler.config.time_shift_type == "linear"
                shift = 1.0 + 0.5 * (image_pixel_count / 1024**2)
                pipeline.scheduler.set_shift(shift)

            if self._cancel_event.is_set():
                raise GenerationCancelled()

            self._mem_advisor.reset_peak()

            if settings.device.startswith("cuda") and caps.fp16_autocast:
                _autocast_ctx = torch.amp.autocast(
                    device_type="cuda", dtype=torch.float16
                )
            else:
                _autocast_ctx = contextlib.nullcontext()

            images_dir = self._images_dir_getter()

            def _run_pipeline():
                with _autocast_ctx:
                    _step = caps.resolution_step
                    w = max(256, round(params.width / _step) * _step)
                    h = max(256, round(params.height / _step) * _step)
                    preview_dims.update(width=w, height=h)
                    call_kwargs = dict(
                        **prompt_kwargs,
                        width=w,
                        height=h,
                        num_inference_steps=params.steps,
                        generator=generators,
                    )
                    if caps.media_type == "video":
                        call_kwargs["num_frames"] = (
                            params.num_frames
                            if params.num_frames is not None
                            else (caps.default_frames or 49)
                        )
                    if caps.step_callback:
                        call_kwargs["callback_on_step_end"] = on_step
                        call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

                    active_pipe = pipeline
                    _img2img_cleanup = None
                    if params.init_image:
                        init_path = images_dir / params.init_image
                        logger.warning(
                            "crop: init_path=%s exists=%s", init_path, init_path.exists()
                        )
                        init_pil = PILImage.open(init_path).convert("RGB")
                        logger.warning(
                            "crop: init_pil loaded size=%s mode=%s",
                            init_pil.size,
                            init_pil.mode,
                        )
                        impl = img2img_impl_for(entry.base)
                        if params.crop_width > 0:
                            src_w, src_h = init_pil.size
                            out_w, out_h = (w, h) if impl == "first_frame" else (params.width, params.height)
                            rough_w = min(params.crop_width * 1.2, 1.0)
                            rough_h = min(params.crop_height * 1.2, 1.0)
                            rough_l = max(
                                params.crop_left - (rough_w - params.crop_width) / 2, 0.0
                            )
                            rough_t = max(
                                params.crop_top - (rough_h - params.crop_height) / 2, 0.0
                            )
                            rough_l = min(rough_l, 1.0 - rough_w)
                            rough_t = min(rough_t, 1.0 - rough_h)
                            px_left = int(rough_l * src_w)
                            px_top = int(rough_t * src_h)
                            px_right = int((rough_l + rough_w) * src_w)
                            px_bottom = int((rough_t + rough_h) * src_h)
                            init_pil = init_pil.crop((px_left, px_top, px_right, px_bottom))
                            rough_out_w = int(out_w * 1.2)
                            rough_out_h = int(out_h * 1.2)
                            init_pil = init_pil.resize(
                                (rough_out_w, rough_out_h), PILImage.LANCZOS
                            )
                            x0 = (rough_out_w - out_w) // 2
                            y0 = (rough_out_h - out_h) // 2
                            init_pil = init_pil.crop((x0, y0, x0 + out_w, y0 + out_h))
                        else:
                            if impl == "reference_edit":
                                logger.warning(
                                    "reference_edit: passing un-squashed %s", init_pil.size
                                )
                            elif impl == "first_frame":
                                init_pil = init_pil.resize((w, h), PILImage.LANCZOS)
                            else:
                                init_pil = init_pil.resize(
                                    (params.width, params.height), PILImage.LANCZOS
                                )

                        if impl == "precomputed_timesteps":
                            pipeline.scheduler.set_timesteps(
                                params.steps, device=pipeline._execution_device
                            )
                            init_t = min(int(params.steps * params.strength), params.steps)
                            t_start = max(params.steps - init_t, 0)
                            order = getattr(pipeline.scheduler, "order", 1)
                            pipeline._img2img_timesteps = pipeline.scheduler.timesteps[
                                t_start * order :
                            ]
                            pipeline._img2img_image = init_pil

                            _orig_st = pipeline.scheduler.set_timesteps

                            def _patched_st(
                                self, num_inference_steps=None, device=None, **kwargs
                            ):
                                _orig_st(num_inference_steps, device=device, **kwargs)
                                self.timesteps = pipeline._img2img_timesteps.to(
                                    device=device if device else self.timesteps.device
                                )
                                self.sigmas = self.sigmas[-(len(self.timesteps) + 1) :]
                                pipeline._img2img_start_timestep = self.timesteps[:1]
                                self.set_begin_index(0)

                            pipeline.scheduler.set_timesteps = types.MethodType(
                                _patched_st, pipeline.scheduler
                            )

                            def _img2img_cleanup():
                                pipeline._img2img_image = None
                                pipeline._img2img_start_timestep = None
                                if hasattr(pipeline, "_img2img_timesteps"):
                                    del pipeline._img2img_timesteps
                                pipeline.scheduler.set_timesteps = _orig_st
                        elif impl == "first_frame":
                            active_pipe = _build_zero_copy_wan_i2v(pipeline)
                            call_kwargs["image"] = init_pil
                        else:
                            refs: list = [init_pil]
                            for extra_name in params.reference_images:
                                extra_path = images_dir / extra_name
                                if not extra_path.exists():
                                    raise FileNotFoundError(
                                        f"Reference image {extra_name!r} not found "
                                        f"under {images_dir}"
                                    )
                                refs.append(PILImage.open(extra_path).convert("RGB"))
                            call_kwargs["image"] = refs if len(refs) > 1 else refs[0]
                            if impl != "reference_edit":
                                call_kwargs["strength"] = params.strength

                    if type(active_pipe) is SanaPAGPipeline:
                        call_kwargs["guidance_scale"] = 0
                        call_kwargs["pag_scale"] = params.cfg
                        call_kwargs["pag_adaptive_scale"] = params.cfg_rescale_multiplier
                    else:
                        call_kwargs["guidance_scale"] = params.cfg
                        call_kwargs.update(pipeline_call_extras(entry.base))
                        if caps.cfg_rescale:
                            call_kwargs["guidance_rescale"] = (
                                params.cfg_rescale_multiplier
                            )

                    if caps.media_type == "video":
                        call_kwargs = _filter_call_kwargs(active_pipe, call_kwargs)

                    spec = spec_for(entry.base)
                    staged_cpu = spec.offload_strategy == "staged_cpu"
                    if staged_cpu:
                        _maybe_enable_staged_cpu_offload(active_pipe)

                    try:
                        _sched_step_restore = None
                        if (
                            not caps.step_callback
                            or preview_variant in X0_STASH_VARIANTS
                        ):
                            orig_step = active_pipe.scheduler.step

                            if not caps.step_callback:
                                def _wrapped_step(
                                    model_output, timestep, sample, *a, **kw
                                ):
                                    if self._cancel_event.is_set():
                                        raise GenerationCancelled()
                                    x0 = flow_match_x0_estimate(
                                        active_pipe.scheduler,
                                        model_output,
                                        timestep,
                                        sample,
                                    )
                                    out = orig_step(
                                        model_output, timestep, sample, *a, **kw
                                    )
                                    if x0 is not None:
                                        active_pipe.scheduler._last_pred_original_sample = x0
                                    step_counter["n"] += 1
                                    _emit_step_progress(
                                        active_pipe, step_counter["n"]
                                    )
                                    if (
                                        preview_variant is not None
                                        and step_counter["n"]
                                        % settings.preview_every_n_steps
                                        == 0
                                    ):
                                        _emit_preview_frames(
                                            active_pipe,
                                            step_counter["n"],
                                            x0 if x0 is not None else sample,
                                        )
                                    return out
                            else:
                                def _wrapped_step(
                                    model_output, timestep, sample, *a, **kw
                                ):
                                    x0 = flow_match_x0_estimate(
                                        active_pipe.scheduler,
                                        model_output,
                                        timestep,
                                        sample,
                                    )
                                    out = orig_step(
                                        model_output, timestep, sample, *a, **kw
                                    )
                                    if x0 is not None:
                                        active_pipe.scheduler._last_pred_original_sample = x0
                                    return out

                            active_pipe.scheduler.step = _wrapped_step
                            _sched_step_restore = orig_step

                        if nag_active:
                            _nag_ctx = nag_context(
                                active_pipe,
                                entry.base,
                                nag_embeds,
                                scale=params.nag_scale,
                                tau=params.nag_tau,
                                alpha=params.nag_alpha,
                            )
                        else:
                            _nag_ctx = contextlib.nullcontext(None)

                        try:
                            with _nag_ctx as _nag_state:
                                result = active_pipe(**call_kwargs)
                            nag_ran["value"] = bool(
                                _nag_state is not None and _nag_state.applied
                            )
                            return result
                        finally:
                            if _sched_step_restore is not None:
                                active_pipe.scheduler.step = _sched_step_restore
                            if staged_cpu:
                                _staged_cpu_post_cleanup(active_pipe)
                    finally:
                        if _img2img_cleanup is not None:
                            _img2img_cleanup()

            _t0 = time.perf_counter()
            pipeline_task = asyncio.create_task(asyncio.to_thread(_run_pipeline))
            pipeline_task.add_done_callback(
                lambda _t: preview_queue.put_nowait(None)
            )

            while True:
                ev = await preview_queue.get()
                if ev is None:
                    break
                yield ev

            result = await pipeline_task
            elapsed = time.perf_counter() - _t0

            peak_bytes = self._mem_advisor.capture_peak()
            pixel_area = params.width * params.height
            self._mem_advisor.record_success(pixel_area, len(batch), peak_bytes)

            if caps.media_type == "video":
                effective_fps = (
                    params.fps if params.fps is not None else (caps.default_fps or 24)
                )
                effective_num_frames = (
                    params.num_frames
                    if params.num_frames is not None
                    else (caps.default_frames or 49)
                )
                completed = []
                for item, seq in zip(batch, result.frames):
                    mp4_bytes, poster_pil = await asyncio.to_thread(
                        _encode_video_output, seq, effective_fps
                    )
                    completed.append(
                        CompletedGeneration(
                            item_id=item.item_id,
                            media_type="video",
                            video_bytes=mp4_bytes,
                            pil_image=poster_pil,
                            width=poster_pil.width,
                            height=poster_pil.height,
                            num_frames=effective_num_frames,
                            fps=effective_fps,
                            effective_null_conditioning=effective_nulls.get(item.item_id),
                            effective_negative_prompt=effective_negs.get(item.item_id),
                            nag_ran=nag_ran["value"],
                        )
                    )
            else:
                completed = [
                    CompletedGeneration(
                        item_id=item.item_id,
                        pil_image=pil_image,
                        width=pil_image.width,
                        height=pil_image.height,
                        effective_null_conditioning=effective_nulls.get(item.item_id),
                        effective_negative_prompt=effective_negs.get(item.item_id),
                        nag_ran=nag_ran["value"],
                    )
                    for item, pil_image in zip(batch, result.images)
                ]
            yield BatchCompletedEvent(images=completed, elapsed_seconds=elapsed)

        except GenerationCancelled:
            yield BatchCancelledEvent()
        except Exception as exc:
            if is_oom(exc):
                logger.exception("OOM during inference")
                yield BatchOomEvent(error=str(exc), batch_size=len(batch))
            else:
                logger.exception("Pipeline inference failed")
                yield BatchFailedEvent(error=str(exc))
