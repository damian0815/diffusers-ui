from __future__ import annotations

import gc
import logging
import types
from pathlib import Path

import torch
from diffusers.utils.torch_utils import randn_tensor
from tqdm.auto import tqdm

from backend.config import settings
from backend.domain import ModelEntry
from backend.model_registry import null_embed
from backend.model_registry.bases import BaseSpec, spec_for
from backend.model_registry.mlx_affine import load_prequant_safetensors_dir
from backend.model_registry.precision import detect_precision, quant_request_conflict

class _MatMulCastLogFilter(logging.Filter):
    """Drop bitsandbytes' dtype-cast notice (a log record, not a warning)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "MatMul8bitLt: inputs will be cast from" not in record.getMessage()


def _suppress_bnb_cast_log_noise() -> None:
    """Silence the per-matmul "inputs will be cast ... to float16" log line.

    Bitsandbytes emits this via the ``logging`` module on every quantized
    matmul (including during generation), so a ``warnings.filterwarnings``
    never suppressed it. Attaching a filter to the emitting logger is
    process-global once done, so it also holds across the worker thread and
    asyncio tasks regardless of import order or logging configuration.
    """
    logging.getLogger("bitsandbytes.autograd._functions").addFilter(
        _MatMulCastLogFilter()
    )


_suppress_bnb_cast_log_noise()


class PipelineLoadError(Exception):
    """Raised when a pipeline fails to load."""


class PipelineLoader:
    """
    Loads and unloads a single DiffusionPipeline.
    Only one model is loaded at a time (memory-efficient for local use).
    """

    def __init__(self, registry=None):
        self._pipeline = None
        self._loaded_key: str | None = None
        self._registry = registry   # ModelRegistry, used to resolve merge components

    def load(self, entry: ModelEntry, vae_slicing: bool = False):
        """Load the pipeline for the given model entry. No-op if already loaded.

        ``vae_slicing`` is a queue-level request to also split the VAE decode
        across the batch dimension (force-enabled as an OOM fallback). Per-model
        ``entry.vae_tiling`` is applied independently when set.
        """
        if self._loaded_key == entry.key:
            return self._pipeline
        self._unload()
        try:
            spec = spec_for(entry.base)
            if not entry.merge:
                # Weights that arrive quantized cannot be re-quantized, and
                # diffusers ignores the attempt silently (diffusers-ui-qt8) —
                # refuse before any VRAM is spent rather than running something
                # other than what the entry claims. Only a *contradiction* is
                # refused: an entry predating detection may carry the same value
                # the disk already has, and that request is simply a no-op.
                conflict = quant_request_conflict(
                    entry.quantization,
                    detect_precision(entry.source, entry.source_type, entry.hf_api_key),
                )
                if conflict:
                    raise PipelineLoadError(conflict)
            if entry.merge:
                self._pipeline = _load_merge_pipeline(entry, self._registry)
            elif spec.loader_kind == "sana":
                self._pipeline = _load_sana_pipeline(entry)
                if entry.transformer_override:
                    # Composed model (diffusers-ui-dox): swap the trained
                    # transformer weights in memory; nothing is written to disk.
                    _apply_transformer_override(self._pipeline, entry)
            elif spec.loader_kind == "modern":
                self._pipeline = _load_modern_pipeline(entry, spec)
            else:
                from diffusers import DiffusionPipeline
                kwargs: dict = {"dtype": _dtype_for_device(settings.device)}
                if entry.hf_api_key:
                    kwargs["token"] = entry.hf_api_key
                logging.info(f"Loading model {entry.name} from {entry.source} onto {settings.device} @{settings.dtype}")
                self._pipeline = DiffusionPipeline.from_pretrained(
                    entry.source, **kwargs
                ).to(device=settings.device, dtype=settings.dtype)
                self._pipeline.vae = self._pipeline.vae.to(dtype=settings.vae_dtype)
                _enable_fast_attention(self._pipeline)
            _maybe_enable_vae_tiling(self._pipeline, entry, spec)
            _maybe_enable_vae_slicing(self._pipeline, entry.name, vae_slicing)
            self._loaded_key = entry.key
        except Exception as exc:
            raise PipelineLoadError(
                f"Failed to load model {entry.name!r} from {entry.source!r}: {exc}"
            ) from exc
        return self._pipeline

    def _unload(self) -> None:
        if self._pipeline is None:
            return
        logging.info("Unloading pipeline (key=%s)", self._loaded_key)
        pipeline = self._pipeline
        self._pipeline = None
        self._loaded_key = None

        try:
            import torch
            is_cuda = settings.device.startswith("cuda")

            # ── Step 0: offload model-cpu-offload hooks before stripping ─
            # Pipelines using enable_model_cpu_offload() (e.g. Wan 2.2 5B)
            # may still have a component resident on CUDA if aborted mid-run.
            if is_cuda and hasattr(pipeline, "maybe_free_model_hooks"):
                try:
                    pipeline.maybe_free_model_hooks()
                except Exception:
                    pass

            # ── Step 1: strip accelerate device-map hooks ────────────────
            # device_map pipelines (e.g. quantised SANA) register forward
            # hooks on every sub-module that hold strong references.  Removing
            # them lets the GC collect the modules once we del the pipeline.
            try:
                from accelerate.hooks import remove_hook_from_module
                for _name, mod in pipeline.components.items():
                    remove_hook_from_module(mod, recurse=True)
            except Exception:
                pass  # accelerate not installed, or no hooks — fine either way

            # ── Step 2: move every sub-module to CPU ────────────────────
            # Calling .to("cpu") replaces each CUDA tensor with a CPU copy
            # and releases the CUDA allocation *immediately*, before GC runs.
            # We iterate over ALL named children (not just a known subset)
            # so that components like the scheduler, safety_checker,
            # controlnet, etc. are covered.  Each child is wrapped in
            # try/except so quantised modules (e.g. bitsandbytes 4-bit)
            # that cannot be moved to CPU fail gracefully without aborting.
            if is_cuda:
                for _name, mod in pipeline.components.items():
                    # If hook stripping failed, accelerate still owns the
                    # module; .to() would only log the "dispatched using
                    # accelerate hooks" warning and do nothing, so skip it.
                    if getattr(mod, "_hf_hook", None) is not None:
                        continue
                    try:
                        mod.to("cpu")
                    except Exception:
                        pass

            # ── Step 3: release Python object and run GC ─────────────────
            del pipeline
            gc.collect()

            # ── Step 4: synchronise then return freed blocks ────────────
            # synchronize() must come BEFORE empty_cache() so any pending
            # CUDA operations complete first, otherwise the allocator may
            # keep blocks alive that reference in-flight work.
            if is_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        except Exception:
            logging.exception("Error during pipeline unload — VRAM may not be fully freed")

    def unload(self) -> None:
        """Public API: unload the current pipeline and free VRAM."""
        self._unload()

    def enable_vae_slicing_on_loaded(self) -> None:
        """Enable VAE slicing on the currently loaded pipeline (if any).

        Used by the worker's OOM fallback so a retried batch immediately
        benefits without waiting for a full reload.
        """
        if self._pipeline is None:
            logging.info("VAE slicing requested but no pipeline is loaded.")
            return
        _maybe_enable_vae_slicing(self._pipeline, self._loaded_key or "unknown", True)

    @property
    def loaded_key(self) -> str | None:
        return self._loaded_key


# ---------------------------------------------------------------------------
# SANA-specific loader
# ---------------------------------------------------------------------------

def _attach_sana_null_embed(pipeline, entry: ModelEntry) -> None:
    """Attach the model's trained CFG null (y_embedding) to a SANA pipeline.

    Why this exists (diffusers-ui-vus): SANA trains its CFG unconditional by
    having ``CaptionEmbedder.token_drop`` replace dropped caption rows with the
    transformer's ``y_embedder.y_embedding`` buffer ([model_max_length,
    caption_channels] in *text-encoder* space, i.e. pre caption_projection).
    Gemma's encoding of "" — what ``SanaPipeline`` falls back to — is NOT that
    vector, so plain diffusers CFG steers along an untrained direction. The
    diffusers conversion drops the buffer
    (convert_sana_to_diffusers.py: ``state_dict.pop("y_embedder.y_embedding")``),
    so it is recovered once from the official raw .pth into a sidecar under
    ``settings.sana_null_embeds_dir`` (see that setting's comment for naming).

    Silently no-ops when no sidecar exists or it doesn't match the transformer:
    behavior then stays as before (encoded "" negatives).
    """
    from safetensors.torch import load_file

    # Defensive attribute chain: test doubles / odd pipelines may not expose a
    # real transformer config — this feature must fail soft into "no sidecar".
    config = getattr(getattr(pipeline, "transformer", None), "config", None)
    cc = getattr(config, "caption_channels", None)
    if not cc:
        return

    # ONE naming rule, shared with the provisioning module (diffusers-ui-0p6):
    # the source basename, and that name with "_diffusers" stripped (the raw
    # checkpoint the buffer comes from has no such suffix).
    for path in null_embed.sidecar_candidates(entry.source):
        if not path.is_file():
            continue
        try:
            y = load_file(str(path))["y_embedding"]
        except Exception as exc:
            logging.warning("SANA null embed %s unusable: %s — ignoring", path, exc)
            continue
        if y.ndim != 2 or y.shape[1] != cc:
            logging.warning(
                "SANA null embed %s has shape %s but the transformer expects "
                "caption_channels=%s — ignoring", path, tuple(y.shape), cc,
            )
            continue
        pipeline._sana_null_embed = y.to(torch.float32)
        logging.info("SANA trained CFG null (y_embedding, %s) loaded from %s",
                     tuple(y.shape), path)
        return


def _load_sana_pipeline(entry: ModelEntry):
    """
    Load a SanaPipeline with optional bitsandbytes quantization.

    SANA dtype requirements:
      - The whole pipeline is loaded as bfloat16 via ``dtype`` in
        ``from_pretrained``; diffusers keeps any float32-only modules
        (e.g. VAE upsamplers) in float32 automatically.
      - Device placement is a plain ``.to(device=...)`` — no dtype casts.
    With quantization (int8 / int4):
      - Both text_encoder and transformer are loaded with BitsAndBytesConfig.
      - device_map="balanced" handles placement automatically (no manual .to()).
    """
    import torch
    from diffusers import SanaPipeline

    quant = entry.quantization  # None | 'int8' | 'int4'
    logging.info(
        "Loading SANA model %r from %s (quantization=%s)",
        entry.name, entry.source, quant or "none",
    )

    if quant in ("int8", "int4"):
        # CUDA-only policy (shared helper added by diffusers-ui-2e7.8, to which
        # this branch was silently non-conforming before: MPS/CPU used to crash
        # inside bitsandbytes with a raw error).
        _reject_quant_on_non_cuda()
        try:
            from transformers import BitsAndBytesConfig as TransformersBnBConfig, AutoModel
            from diffusers import BitsAndBytesConfig as DiffusersBnBConfig, SanaTransformer2DModel
        except ImportError as exc:
            raise PipelineLoadError(
                "bitsandbytes is required for quantized SANA loading. "
                "Install it with: pip install bitsandbytes"
            ) from exc

        load_in_8bit = quant == "int8"
        load_in_4bit = quant == "int4"

        bnb_kwargs_te = dict(load_in_8bit=load_in_8bit, load_in_4bit=load_in_4bit)
        bnb_kwargs_tr = dict(load_in_8bit=load_in_8bit, load_in_4bit=load_in_4bit)

        te_quant_cfg = TransformersBnBConfig(**bnb_kwargs_te)
        text_encoder = AutoModel.from_pretrained(
            entry.source,
            subfolder="text_encoder",
            quantization_config=te_quant_cfg,
            dtype=torch.bfloat16,
            token=entry.hf_api_key,
        )

        tr_quant_cfg = DiffusersBnBConfig(**bnb_kwargs_tr)
        transformer = SanaTransformer2DModel.from_pretrained(
            entry.source,
            subfolder="transformer",
            quantization_config=tr_quant_cfg,
            dtype=torch.bfloat16,
            token=entry.hf_api_key,
        )

        pipeline = SanaPipeline.from_pretrained(
            entry.source,
            text_encoder=text_encoder,
            transformer=transformer,
            dtype=torch.bfloat16,
            device_map="balanced",
            token=entry.hf_api_key,
        )
    else:
        # Standard (non-quantized) SANA loading. Pass the dtype to
        # from_pretrained directly: diffusers casts the model and keeps any
        # float32-only modules (VAE upsamplers) in float32 itself, instead of
        # us casting afterwards with .to() (which emits the "should be kept in
        # float32" / "accelerate hooks" warnings).
        load_kwargs: dict = {"dtype": torch.bfloat16}
        if entry.hf_api_key:
            load_kwargs["token"] = entry.hf_api_key
        pipeline = SanaPipeline.from_pretrained(entry.source, **load_kwargs)
        pipeline.to(device=settings.device)

    # ── img2img monkey patches ──────────────────────────────────────
    _apply_sana_img2img_patches(pipeline)

    # ── trained CFG null sidecar, if recovered for this model (vus) ─
    _attach_sana_null_embed(pipeline, entry)

    return pipeline


# ---------------------------------------------------------------------------
# Modern pipeline loading (declarative, one code path for every BaseSpec
# with loader_kind == "modern": openmoss, krea2, zimage, future FLUX/…)
# ---------------------------------------------------------------------------

_DTYPE_BY_NAME: dict[str, object] = {}


def _resolve_dtype(spec_dtype: str | dict):
    """Map BaseSpec dtype name(s) to torch dtypes.

    BaseSpec.dtype is a string or a per-module dict (e.g.
    ``{"default": "bfloat16", "vae": "float32"}``) so ``bases.py`` stays
    torch-free at import; diffusers ``from_pretrained`` accepts the resolved
    dict as-is for mixed-dtype pipelines.
    """
    if not _DTYPE_BY_NAME:
        _DTYPE_BY_NAME.update({
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float16": torch.float16,
        })
    if isinstance(spec_dtype, dict):
        return {module: _resolve_dtype(name) for module, name in spec_dtype.items()}
    try:
        return _DTYPE_BY_NAME[spec_dtype]
    except KeyError:
        raise PipelineLoadError(
            f"BaseSpec declares unknown dtype {spec_dtype!r} "
            f"(known: {', '.join(sorted(_DTYPE_BY_NAME))})"
        ) from None


def _resolve_custom_pipeline_arg(entry: ModelEntry, module_name: str) -> str:
    """Resolve the custom_pipeline argument for a remote-code pipeline load.

    For an HF repo id the bare module name is correct — diffusers fetches
    ``<module_name>.py`` from the repo root. For a local directory the copy
    convention requires that .py to ship inside the dir, but diffusers'
    name-based lookup targets the Hub download cache rather than arbitrary
    local dirs, so we pass the absolute file path instead (documented quirk).
    """
    source = Path(entry.source)
    if entry.source_type == "local_path" or source.is_dir():
        py = source / f"{module_name}.py"
        if not py.is_file():
            raise PipelineLoadError(
                f"{entry.base} local dir {entry.source!r} is missing "
                f"{module_name}.py — register a COMPLETE copy of the repo "
                f"(the pipeline class ships as remote code inside it)."
            )
        return str(py)
    return module_name


def _torchao_component_config(component: str, *, weight_mode: str = "int8"):
    """TorchAO weight-only config for one pipeline component, using the config
    class native to that component's library.

    transformers' torchao quantizer reads
    ``quantization_config.include_input_output_embeddings``, an attribute
    diffusers' ``TorchAoConfig`` does not define — so the mapping value must
    match the component's library (diffusers-ui-mxv.1 F4): ``transformer*``
    components get diffusers' ``TorchAoConfig``, everything else
    (``text_encoder*``) gets transformers'.

    ``weight_mode`` is ``"int8"`` (``Int8WeightOnlyConfig``) or ``"fp8"``
    (``Float8WeightOnlyConfig``, used for transformer in ``fp8_int8`` mode).
    """
    if weight_mode == "fp8":
        from torchao.quantization import Float8WeightOnlyConfig
        quant_type = Float8WeightOnlyConfig()
    else:
        from torchao.quantization import Int8WeightOnlyConfig
        quant_type = Int8WeightOnlyConfig()

    if component.startswith("transformer"):
        from diffusers import TorchAoConfig
    else:
        from transformers.utils.quantization_config import TorchAoConfig
    return TorchAoConfig(quant_type)


def _safe_cast_component_dtype(mod, dtype) -> None:
    """Cast *mod* to *dtype* only when it is not already quantized.

    Pre-quantized TorchAO / bitsandbytes modules carry ``hf_quantizer`` and
    must never be bulk-cast via ``module.to(dtype=...)`` (diffusers-ui-dok.4).
    """
    if mod is None or getattr(mod, "hf_quantizer", None) is not None:
        return
    mod.to(dtype=dtype)


def _read_model_index_expand_timesteps(entry: ModelEntry) -> bool | None:
    """Read ``expand_timesteps`` from a Wan repo's ``model_index.json``, if set.

    Wan 2.2 5B TI2V sets ``expand_timesteps: true`` in ``model_index.json``;
    passing it explicitly ensures both ``WanPipeline`` and zero-copy
    ``WanImageToVideoPipeline`` preserve it (diffusers-ui-dok.4).
    """
    import json

    index_path: Path | None = None
    source = Path(entry.source)
    if entry.source_type == "local_path" or source.is_dir():
        candidate = source / "model_index.json"
        if candidate.is_file():
            index_path = candidate
    else:
        try:
            from huggingface_hub import hf_hub_download
            downloaded = hf_hub_download(
                entry.source,
                "model_index.json",
                token=entry.hf_api_key,
            )
            index_path = Path(downloaded)
        except Exception:
            return None

    if index_path is None:
        return None
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    val = data.get("expand_timesteps")
    return bool(val) if isinstance(val, bool) else None


def _detect_prequantized_components(
    entry: ModelEntry,
    components: tuple[str, ...],
) -> set[str]:
    """Return the subset of *components* whose ``<comp>/config.json`` already
    declares a ``quantization_config`` (e.g. pre-quantized TorchAO repos like
    ``damian0815/Wan2.2-TI2V-5B-torchao-fp8wo-diffusers``).

    Passing a second ``quantization_config`` on top of already-quantized
    components breaks loading; callers skip or filter those components out.
    """
    import json

    prequant: set[str] = set()
    source = Path(entry.source)
    is_local = entry.source_type == "local_path" or source.is_dir()

    for comp in components:
        cfg_path: Path | None = None
        if is_local:
            candidate = source / comp / "config.json"
            if candidate.is_file():
                cfg_path = candidate
        else:
            try:
                from huggingface_hub import hf_hub_download

                downloaded = hf_hub_download(
                    entry.source,
                    f"{comp}/config.json",
                    token=entry.hf_api_key,
                )
                cfg_path = Path(downloaded)
            except Exception:
                continue

        if cfg_path is None:
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and isinstance(data.get("quantization_config"), dict):
            prequant.add(comp)

    return prequant


def _build_modern_quant_config(
    quant: str,
    spec: BaseSpec,
    entry: ModelEntry,
    *,
    components_override: tuple[str, ...] | None = None,
) -> tuple[object, bool, bool]:
    """Build ``PipelineQuantizationConfig`` for a modern base.

    Returns ``(quant_config, use_balanced_device_map, allow_low_ram_cuda_map)``.
    Raises ``PipelineLoadError`` if *quant* is disallowed for *spec* or
    unsupported on the current device.
    """
    _reject_quant_on_non_cuda()
    target_components = (
        components_override
        if components_override is not None
        else spec.quantizable_components
    )
    if not target_components:
        raise PipelineLoadError(
            f"Quantization is not supported for base {entry.base!r}"
        )
    if spec.allowed_quantizations is not None and quant not in spec.allowed_quantizations:
        allowed_str = ", ".join(repr(q) for q in spec.allowed_quantizations)
        raise PipelineLoadError(
            f"Quantization {quant!r} is not supported for base {entry.base!r}: "
            f"use {allowed_str} instead (bitsandbytes is not supported for this base)."
        )

    from diffusers.quantizers import PipelineQuantizationConfig

    if quant in ("int8", "fp8_int8"):
        try:
            quant_mapping = {
                c: _torchao_component_config(
                    c,
                    weight_mode=(
                        "fp8"
                        if quant == "fp8_int8" and c.startswith("transformer")
                        else "int8"
                    ),
                )
                for c in target_components
            }
            qcfg = PipelineQuantizationConfig(quant_mapping=quant_mapping)
        except ImportError as exc:
            raise PipelineLoadError(
                f"{quant} quantization requires torchao. Install it with: "
                "uv sync (torchao is a project dependency)."
            ) from exc
        return qcfg, False, True

    qcfg = PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs={
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": torch.bfloat16,
        },
        # VAE deliberately absent: it must stay unquantized.
        components_to_quantize=list(target_components),
    )
    return qcfg, True, False


# Host-RAM floor for the int8 no-device_map path (diffusers-ui-jnh). Loading
# int8 without a device_map makes diffusers materialize the FULL bf16 weights
# on CPU before quantizing; measured host peak ~23 GiB for Z-Image-Turbo
# (diffusers-ui-mxv.3 first attempt was OOM-killed by the kernel there on a
# 15 GiB-RAM box). Hosts with less MemAvailable than this dispatch per-shard
# straight onto the GPU via an explicit device_map instead.
_LOW_RAM_INT8_MEM_AVAILABLE_GIB = 24.0


def _mem_available_gib(proc_meminfo: str = "/proc/meminfo") -> float | None:
    """MemAvailable in GiB, or None where /proc/meminfo is absent (macOS) or
    unparsable — callers treat None as "assume enough host RAM"."""
    try:
        with open(proc_meminfo) as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except (OSError, ValueError):
        return None
    return None


def _use_low_ram_int8_device_map() -> bool:
    """Whether the int8 TorchAO load should dispatch via an explicit
    all-CUDA device_map (diffusers-ui-jnh).

    The pipeline-level ``device_map="cuda"`` string short-circuits diffusers'
    "balanced" planner (which sizes components in unquantized bf16 and
    CPU-parks them on tight hosts — the mxv.1 F5 trap): every model component
    is instead meta-initialized and materialized shard-by-shard directly on
    the GPU, already int8-quantized, so host RAM peaks near one shard.
    TorchAO tensor subclasses survive that dispatch (bitsandbytes does not —
    this mode is deliberately int8-only). ``low_ram_int8_load``: "on"/"off"
    force it; "auto" (default) decides from MemAvailable.
    """
    mode = getattr(settings, "low_ram_int8_load", "auto")
    if mode == "on":
        return True
    if mode == "off":
        return False
    avail = _mem_available_gib()
    return avail is not None and avail < _LOW_RAM_INT8_MEM_AVAILABLE_GIB


def _load_modern_pipeline(entry: ModelEntry, spec: BaseSpec):
    """Load a modern bf16/mixed-dtype diffusers pipeline declaratively.

    Every native modern DiT pipeline (Krea2Pipeline, ZImagePipeline,
    MOSSImagePipeline, FLUX, SD3.5, …) loads through
    ``DiffusionPipeline.from_pretrained`` (dispatch via
    ``model_index.json["_class_name"]``) with the recipe held in its
    ``BaseSpec``:

    - ``dtype``: single string or per-module dict (openmoss keeps its fp32
      FLUX.2 VAE while the DiT/LLM run bf16 — sacred, do not unify).
    - ``custom_pipeline``: repos shipping the pipeline class as remote code
      (openmoss) additionally pass ``trust_remote_code=True``, which executes
      Python from the model repo; leave the loaded pipeline exactly as shipped
      (no silent class substitutions, no post-hoc casts).
    - ``reinit_scheduler``: model cards that serialize precomputed shift
      state require a fresh scheduler built from its config. Runs after BOTH
      quantized and unquantized loads.
    - Quantization (CUDA-only policy): int8 uses TorchAO weight-only int8 via
      a granular ``PipelineQuantizationConfig(quant_mapping=...)`` whose values
      are the per-library-native ``TorchAoConfig(Int8WeightOnlyConfig())`` (see
      ``_torchao_component_config``); by default components quantize on CPU and
      are placed with the regular post-load ``pipeline.to()``. On low-host-RAM
      boxes (auto-detected, or forced via ``settings.low_ram_int8_load``) int8
      instead passes the explicit device-type map ``device_map="cuda"`` so
      weights materialize shard-by-shard on the GPU, already quantized
      (diffusers-ui-jnh). int4 uses bitsandbytes NF4 via the global backend
      form with ``device_map="balanced"``, because bnb weights cannot be
      ``.to()``-moved afterwards. Only ``spec.quantizable_components`` are
      quantized either way, so the VAE is never quantized.

    ``load_error_hint`` (when set) is appended to every load failure.

    Bases whose ``BaseSpec.prequant_affine`` row is set get one extra probe
    first (diffusers-ui-r5y): a repo that arrives already int8-quantized in the
    MLX-affine format is not a readable diffusers snapshot at all, so it detours
    into ``_load_prequant_affine_pipeline`` instead of failing inside
    ``from_pretrained``.
    """
    from diffusers import DiffusionPipeline

    quant = entry.quantization  # None | 'int8' | 'int4'
    logging.info(
        "Loading %s model %r from %s (quantization=%s)",
        spec.id, entry.name, entry.source, quant or "none",
    )

    try:
        # The probe is gated on the spec so unrelated bases pay no lookup.
        if spec.prequant_affine is not None and _detect_mlx_affine(entry):
            return _load_prequant_affine_pipeline(entry, spec)

        kwargs: dict = {"dtype": _resolve_dtype(spec.dtype)}
        if entry.hf_api_key:
            kwargs["token"] = entry.hf_api_key

        if spec.custom_pipeline:
            kwargs["custom_pipeline"] = _resolve_custom_pipeline_arg(
                entry, spec.custom_pipeline
            )
            kwargs["trust_remote_code"] = True
            logging.info(
                "%s: executing remote pipeline code from %s (trust_remote_code)",
                spec.id, entry.source,
            )

        quantized = quant in ("int8", "int4", "fp8_int8")
        # int4 places during load via accelerate hooks (bnb weights cannot be
        # .to()-moved afterwards); unquantized and int8/fp8_int8 land via
        # post-load pipeline.to() unless offload_strategy == "staged_cpu"
        # (which keeps components offloaded to CPU for 16 GB VRAM budgets).
        placed_during_load = False
        if quantized:
            prequant = _detect_prequantized_components(
                entry, spec.quantizable_components
            )
            remaining = tuple(
                c for c in spec.quantizable_components if c not in prequant
            )
            if prequant and not remaining:
                logging.info(
                    "%s: %s already declares quantization_config on %s — "
                    "skipping duplicate %r quantization_config",
                    spec.id, entry.source, sorted(prequant), quant,
                )
            else:
                if prequant:
                    logging.info(
                        "%s: %s already declares quantization_config on %s — "
                        "applying %r only to %s",
                        spec.id, entry.source, sorted(prequant), quant, list(remaining),
                    )
                qcfg, use_balanced, allow_low_ram = _build_modern_quant_config(
                    quant,
                    spec,
                    entry,
                    components_override=remaining if prequant else None,
                )
                kwargs["quantization_config"] = qcfg
                if use_balanced:
                    kwargs["device_map"] = "balanced"
                    placed_during_load = True
                elif (
                    allow_low_ram
                    and spec.offload_strategy != "staged_cpu"
                    and _use_low_ram_int8_device_map()
                ):
                    kwargs["device_map"] = "cuda"
                    logging.info(
                        "%s %s: low-host-RAM mode — dispatching components "
                        "directly to CUDA via device_map='cuda'",
                        spec.id, quant,
                    )

        if spec.capabilities.media_type == "video":
            expand_ts = _read_model_index_expand_timesteps(entry)
            if expand_ts is not None:
                kwargs["expand_timesteps"] = expand_ts

        pipeline = DiffusionPipeline.from_pretrained(entry.source, **kwargs)

        # Model cards with serialized scheduler state (openmoss) mandate a
        # re-instantiation from the config to strip precomputed shift state.
        # Do NOT "optimize" this away; it must run after BOTH load branches.
        if spec.reinit_scheduler:
            pipeline.scheduler = type(pipeline.scheduler).from_config(
                pipeline.scheduler.config
            )

        if spec.offload_strategy == "staged_cpu":
            # 16 GB VRAM budget (diffusers-ui-dok.4): never bulk-move the whole
            # pipeline onto GPU at load time so text_encoder, transformer, and
            # fp32 vae are never resident on CUDA simultaneously.
            logging.info(
                "%s: offload_strategy='staged_cpu' — keeping components on CPU at load time",
                spec.id,
            )
        elif not placed_during_load:
            pipeline.to(device=settings.device)
        return pipeline
    except PipelineLoadError:
        raise
    except Exception as exc:
        # Gated/access/version errors land here. Keep the upstream error text
        # and surface the base's extra guidance (license/token checks, …).
        hint = f" {spec.load_error_hint}" if spec.load_error_hint else ""
        if _looks_like_affine_repo(exc):
            hint += f" {_AFFINE_WEIGHT_HINT}"
        raise PipelineLoadError(
            f"Failed to load {spec.id} model {entry.name!r} from "
            f"{entry.source!r} on {settings.device!r}.{hint} "
            f"Upstream error: {exc}"
        ) from exc


# Diffusers reports an unreadable component subfolder as a missing
# ``diffusion_pytorch_model.bin`` (it falls back to that name when neither the
# safetensors file nor its index exists) — which is exactly what a pre-quantized
# MLX-affine repo looks like to it. Naming the real cause turns a cryptic dead
# end into an actionable message for bases without a prequant_affine row.
_AFFINE_WEIGHT_HINT = (
    "This repo may be a pre-quantized MLX-affine checkpoint: those ship their "
    "weights as model-0000N-of-0000M.safetensors with no "
    "diffusion_pytorch_model.safetensors[.index.json], which diffusers cannot "
    "read. Only bases declaring a prequant_affine row (currently Z-Image) load "
    "them — otherwise install the canonical dense repo and quantize on load."
)


def _looks_like_affine_repo(exc: Exception) -> bool:
    text = str(exc).lower()
    return "diffusion_pytorch_model.bin" in text and "no file named" in text


# ---------------------------------------------------------------------------
# Pre-quantized MLX-affine repos (diffusers-ui-r5y)
#
# ``mzbac/Z-Image-Turbo-8bit`` and the rest of that family are NOT loadable by
# ``from_pretrained``, for two independent reasons (both verified against the
# live repo, and documented in EveryDream2trainer's doc/PREQUANT_MLX_AFFINE.md):
#
#   1. the transformer subfolder ships ``model-0000N-of-0000M.safetensors`` with
#      no ``diffusion_pytorch_model.safetensors`` and no index file, so diffusers
#      gives up and reports the .bin name missing — a hand-written index would
#      not help, because
#   2. every quantized Linear is a U32-packed int8 triple
#      (``.weight`` + ``.scales`` + ``.biases``) that no diffusers or
#      transformers ingest path understands, and
#   3. the snapshot's own ``model_index.json`` lies (mzbac declares
#      ``QwenImagePipeline`` while ``transformer/config.json`` declares
#      ``ZImageTransformer2DModel``), so the pipeline class comes from the spec.
#
# So each component is built standalone and the pipeline is constructed by hand.
# What this buys is the DOWNLOAD (7.7 GB of transformer weights instead of ~33 GB
# of bf16 plus the quantize-on-load pass) — not VRAM: the dequantized dense
# module is materialized on CPU in the spec dtype (~12 GiB resident for the 6.15B
# Z-Image DiT) before torchao int8 is applied. Direct int8 ingest without the
# bf16 spike is upstream's v2 and is out of scope here.
# ---------------------------------------------------------------------------

_AFFINE_MANIFEST = "quantization.json"   # repo-root fingerprint of the format

# Host peak of the whole pre-quantized load, measured on the GPU box
# (diffusers 0.43.0 / torchao 0.18.0, mzbac/Z-Image-Turbo-8bit, int8):
# **20.5 GiB RSS** — ~12.3 GiB for the dequantized 6.15B DiT, then the dense
# bf16 Qwen3-4B fallback encoder (~8 GiB) before torchao shrinks both. Below
# this floor the load leans on swap or gets OOM-killed by the kernel, and no
# device_map trick avoids it: the dense module has to exist before torchao can
# see it (direct int8 ingest is upstream's v2, EveryDream2trainer-72x).
_PREQUANT_HOST_RAM_GIB = 20.5


def _detect_mlx_affine(entry: ModelEntry) -> bool:
    """True when the model source ships an MLX-affine ``quantization.json``.

    Reads the small root manifest either from the local pipeline dir or, for a
    Hub repo id, as a single-file download. ANY failure (file absent, unparsable,
    offline, gated) means "not this format" and the caller falls through to the
    standard load, which then produces the usual upstream error.
    """
    data = _read_affine_manifest(entry)
    if not isinstance(data, dict):
        return False
    if data.get("mode") == "affine":
        return True
    layers = data.get("layers")
    return isinstance(layers, list) and any(
        isinstance(layer, dict) and layer.get("mode") == "affine" for layer in layers
    )


def _read_affine_manifest(entry: ModelEntry) -> dict | None:
    """Parse the repo's root ``quantization.json``, or None when there is none."""
    import json

    source = Path(entry.source)
    if entry.source_type == "local_path" or source.is_dir():
        path = source / _AFFINE_MANIFEST
        if not path.is_file():
            return None
    else:
        try:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(
                repo_id=entry.source, filename=_AFFINE_MANIFEST,
                token=entry.hf_api_key))
        except Exception:
            return None

    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _load_prequant_affine_pipeline(entry: ModelEntry, spec: BaseSpec):
    """Assemble a pipeline from an MLX-affine repo, component by component.

    Sequenced to keep peak host RAM bounded: the transformer is dequantized and
    (for ``int8``) torchao-quantized FIRST, freeing the dense bf16 state dict
    before anything else is loaded. The repo's own subfolder names are the
    pipeline init kwargs — the diffusers snapshot convention holds for vae /
    scheduler / tokenizer, which ARE plain diffusers components.
    """
    recipe = spec.prequant_affine
    quant = entry.quantization

    # Affine int8 + bitsandbytes is a contradiction: bnb cannot consume the
    # dequantized dense module in this flow (upstream refuses it by name too),
    # and torchao is what the UI already uses for int8. Say so instead of
    # half-applying a second quantizer on top of the first.
    if quant == "int4":
        raise PipelineLoadError(
            f"{entry.source} is pre-quantized (MLX affine int8); int4 via "
            "bitsandbytes cannot be applied to it. Choose 'int8' (TorchAO "
            "int8wo, applied after dequantization) or 'none'."
        )
    if quant == "int8":
        _reject_quant_on_non_cuda()

    repo_dir = _prequant_snapshot_dir(entry)
    default_dtype, vae_dtype = _prequant_dtypes(spec.dtype)

    transformer = _prequant_transformer(repo_dir, default_dtype, quantize=quant == "int8")
    vae = _prequant_diffusers_component(repo_dir, "vae", vae_dtype, entry)
    scheduler = _prequant_scheduler(repo_dir)
    tokenizer = _prequant_tokenizer(repo_dir, entry)
    text_encoder = _prequant_text_encoder(entry, recipe, default_dtype, quantize=quant == "int8")

    pipeline = _resolve_diffusers_class(recipe.pipeline_class)(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
    )
    if spec.reinit_scheduler:
        pipeline.scheduler = type(pipeline.scheduler).from_config(pipeline.scheduler.config)
    pipeline.to(device=settings.device)
    logging.info(
        "Loaded pre-quantized (mlx_affine) %s model %r from %s: transformer "
        "dequantized to %s%s, text encoder from %s, placed on %s",
        spec.id, entry.name, entry.source, default_dtype,
        " then torchao int8wo" if quant == "int8" else "",
        recipe.te_fallback, settings.device,
    )
    return pipeline


def _prequant_snapshot_dir(entry: ModelEntry) -> Path:
    """Local directory of the affine repo, downloading it with its unusable
    ``text_encoder/`` subfolder skipped (it comes from the fallback repo)."""
    source = Path(entry.source)
    if entry.source_type == "local_path" or source.is_dir():
        return source

    from huggingface_hub import snapshot_download

    logging.info("Pre-quantized repo %r: downloading (text_encoder/ skipped)", entry.source)
    return Path(snapshot_download(
        entry.source, ignore_patterns=["text_encoder/*"], token=entry.hf_api_key))


def _prequant_dtypes(spec_dtype: str | dict) -> tuple[object, object]:
    """(default, vae) torch dtypes for a spec whose dtype may be per-module."""
    resolved = _resolve_dtype(spec_dtype)
    if isinstance(resolved, dict):
        return resolved["default"], resolved.get("vae", resolved["default"])
    return resolved, resolved


def _resolve_diffusers_class(class_name: str):
    """Look a diffusers class up by the name a config declares."""
    import diffusers

    cls = getattr(diffusers, class_name, None)
    if cls is None:
        raise PipelineLoadError(
            f"this diffusers release has no class {class_name!r} — update diffusers "
            "(these repos are only supported by recent releases)"
        )
    return cls


def _diffusers_class_in_config(config_path: Path):
    """The diffusers class a component's own ``config.json`` declares.

    Used for the transformer and the VAE: unlike ``model_index.json``, these
    subfolder configs carry the real class of the weights inside them (mzbac's
    ``transformer/config.json`` correctly says ``ZImageTransformer2DModel``).
    """
    import json

    try:
        with open(config_path, encoding="utf-8") as fh:
            class_name = json.load(fh).get("_class_name")
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineLoadError(f"unreadable component config {config_path}: {exc}") from exc
    if not class_name:
        raise PipelineLoadError(f"{config_path} declares no _class_name")
    return _resolve_diffusers_class(class_name)


def _prequant_transformer(repo_dir: Path, dtype, quantize: bool):
    """Meta-build the DiT from its config, then assign dequantized weights."""
    transformer_dir = repo_dir / "transformer"
    cls = _diffusers_class_in_config(transformer_dir / "config.json")

    config = cls.load_config(transformer_dir)
    with torch.device("meta"):
        transformer = cls.from_config(config)

    peak = _mem_available_gib()
    if peak is not None and peak < _PREQUANT_HOST_RAM_GIB:
        logging.warning(
            "MLX-affine load needs ~%.0f GiB of host RAM to hold the dequantized "
            "%s transformer (%.1f GiB available) — expect swap thrash or an OOM "
            "kill. Load a dense repo with int8 instead on a host this small.",
            _PREQUANT_HOST_RAM_GIB, cls.__name__, peak,
        )
    state_dict = load_prequant_safetensors_dir(transformer_dir, out_dtype=dtype)
    # The unquantized tensors in these shards (norms, biases, small linears) are
    # stored as F32 and pass through untouched, so align them here BEFORE the
    # assign: casting the assembled module with ``transformer.to(dtype=...)``
    # instead makes diffusers emit its "modules that should be kept in float32:
    # []" warning for a list that is empty, and walks 6B parameters a second time
    # to convert nothing.
    state_dict = {
        key: (value.to(dtype) if value.dtype != dtype and value.dtype.is_floating_point else value)
        for key, value in state_dict.items()
    }
    transformer.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict
    gc.collect()

    if quantize:
        from torchao.quantization import Int8WeightOnlyConfig, quantize_

        quantize_(transformer, Int8WeightOnlyConfig())
        gc.collect()
    return transformer


def _prequant_diffusers_component(repo_dir: Path, subfolder: str, dtype, entry: ModelEntry):
    """Load a plain diffusers component subfolder (vae) of an affine repo."""
    cls = _diffusers_class_in_config(repo_dir / subfolder / "config.json")
    kwargs: dict = {"subfolder": subfolder, "dtype": dtype}
    if entry.hf_api_key:
        kwargs["token"] = entry.hf_api_key
    return cls.from_pretrained(repo_dir, **kwargs)


def _prequant_scheduler(repo_dir: Path):
    """Scheduler from the repo's ``scheduler/`` config, by its declared class."""
    import json

    config_path = repo_dir / "scheduler" / "scheduler_config.json"
    cls_name = None
    try:
        with open(config_path, encoding="utf-8") as fh:
            cls_name = json.load(fh).get("_class_name")
    except (OSError, json.JSONDecodeError):
        pass
    if cls_name:
        return _resolve_diffusers_class(cls_name).from_pretrained(
            repo_dir, subfolder="scheduler")
    from diffusers import FlowMatchEulerDiscreteScheduler

    return FlowMatchEulerDiscreteScheduler.from_pretrained(repo_dir, subfolder="scheduler")


def _prequant_tokenizer(repo_dir: Path, entry: ModelEntry):
    from transformers import AutoTokenizer

    kwargs: dict = {"subfolder": "tokenizer"}
    if entry.hf_api_key:
        kwargs["token"] = entry.hf_api_key
    return AutoTokenizer.from_pretrained(repo_dir, **kwargs)


def _prequant_text_encoder(entry: ModelEntry, recipe, dtype, quantize: bool):
    """Dense text encoder from the fallback repo (its affine shards are
    unreadable to transformers, so the repo's own copy is not used)."""
    from transformers import AutoModel

    kwargs: dict = {"subfolder": "text_encoder", "dtype": dtype}
    if entry.hf_api_key:
        kwargs["token"] = entry.hf_api_key
    if quantize:
        # Same recipe the standard int8 modern path hands transformers' loader
        # (library-native TorchAoConfig — see _torchao_component_config).
        kwargs["quantization_config"] = _torchao_component_config("text_encoder")
    logging.info(
        "Pre-quantized repo %r ships an unreadable quantized text encoder; "
        "loading it from %r instead", entry.source, recipe.te_fallback)
    return AutoModel.from_pretrained(recipe.te_fallback, **kwargs)


# ---------------------------------------------------------------------------
# img2img monkey-patches for SanaPipeline
# ---------------------------------------------------------------------------

def _apply_sana_img2img_patches(pipe):
    """Monkey-patch a SanaPipeline instance to support img2img.

    Only ``prepare_latents`` is patched (a regular method — instance
    resolution works).  The worker is responsible for setting
    ``_img2img_image`` on the pipe and patching ``scheduler.set_timesteps``
    to truncate the denoising schedule.
    """
    _orig_prepare_latents = pipe.prepare_latents

    def patched_prepare_latents(self, batch_size, num_channels_latents, height, width, dtype, device, generator, latents=None):
        image = getattr(self, "_img2img_image", None)
        if image is None or latents is not None:
            return _orig_prepare_latents(batch_size, num_channels_latents, height, width, dtype, device, generator, latents)

        image_t = self.image_processor.preprocess(image, height=height, width=width).to(device=device, dtype=self.vae.dtype)
        with torch.no_grad():
            image_latents = self.vae.encode(image_t).latent
        image_latents = image_latents * self.vae.config.scaling_factor
        if image_latents.shape[0] != batch_size:
            image_latents = image_latents.repeat(batch_size // image_latents.shape[0], 1, 1, 1)

        noise = randn_tensor(image_latents.shape, generator=generator, device=device, dtype=dtype)

        # 1. Use scale_noise, not add_noise
        # 2. After _patched_st fires, self.scheduler.timesteps[0] IS the start timestep
        self.scheduler.set_begin_index(0)
        return self.scheduler.scale_noise(
            sample=image_latents.to(dtype),
            timestep=self.scheduler.timesteps[:1].expand(batch_size),
            noise=noise,
        )
        #start_t = self._img2img_start_timestep.to(device).repeat(batch_size)
        #return self.scheduler.add_noise(image_latents.to(dtype), noise, start_t)

    pipe.prepare_latents = types.MethodType(patched_prepare_latents, pipe)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _reject_quant_on_non_cuda() -> None:
    """Shared non-CUDA device policy for quantized modern-base loading.

    Defined here by diffusers-ui-2e7.8; the sana branch was aligned to it in
    the same change and diffusers-ui-004.8 reuses this exact helper. Since
    diffusers-ui-mxv.1 the modern-base int8 path is TorchAO int8wo (int4
    remains bitsandbytes NF4), but neither is verified on MPS/CPU — torchao-
    based MPS/CPU quantization is tracked separately (diffusers-ui-mro), so
    both int8 and int4 still require CUDA here.
    """
    if not settings.device.startswith("cuda"):
        raise PipelineLoadError(
            "Quantized loading requires a CUDA device (int8 via TorchAO, "
            "int4 via bitsandbytes). On MPS/CPU, load unquantized — enable "
            "VAE tiling to reduce memory. MPS/CPU quantization via torchao is "
            "tracked separately (diffusers-ui-mro)."
        )


def _dtype_for_device(device: str):
    """Return the appropriate torch dtype for the given device."""
    import torch
    if device == "cpu":
        return torch.float32
    return torch.float16


def _maybe_enable_vae_tiling(pipeline, entry: ModelEntry, spec: BaseSpec | None = None) -> None:
    """Enable VAE tiling on a freshly loaded pipeline when the model or base asks.

    VAE tiling splits a large latent spatially into tiles, decodes each tile
    separately and stitches them back, cutting peak VRAM for big images (the
    SANA VAE decode OOMs on ~11GB GPUs without it). Calls the VAE directly
    rather than the (deprecated for SanaPipeline) pipeline-level method so no
    deprecation warning is emitted. No-op when the pipeline's VAE doesn't
    support tiling (defensive — a custom/quantized VAE may not).

    A base may additionally set ``BaseSpec.default_vae_tiling`` (openmoss: the
    fp32 FLUX.2-decoder VAE is memory-hungry) — the attempt then happens best
    -effort even when ``entry.vae_tiling`` is False.
    """
    if not entry.vae_tiling and not (spec is not None and spec.default_vae_tiling):
        return
    vae = getattr(pipeline, "vae", None)
    enable = getattr(vae, "enable_tiling", None)
    if enable is None:
        logging.info("VAE tiling requested for %r but its VAE does not support it.", entry.name)
        return
    enable()
    logging.info("VAE tiling enabled for model %r.", entry.name)


def _maybe_enable_vae_slicing(pipeline, model_name: str, requested: bool) -> None:
    """Enable VAE slicing on the pipeline's VAE when requested.

    VAE slicing splits the decode across the batch dimension (one image at a
    time), which reduces peak VRAM when generating a batch of images. It is the
    memory fallback the worker force-enables after an OOM at batch size >1.
    No-op when the pipeline's VAE doesn't support slicing (defensive).
    """
    if not requested:
        return
    vae = getattr(pipeline, "vae", None)
    enable = getattr(vae, "enable_slicing", None)
    if enable is None:
        logging.info("VAE slicing requested for %r but its VAE does not support it.", model_name)
        return
    enable()
    logging.info("VAE slicing enabled for model %r.", model_name)


def _enable_fast_attention(pipeline) -> None:
    """
    Attempt to enable the fastest available attention implementation.

    Priority order:
    1. xformers memory-efficient attention (explicit install, fastest on Ampere)
    2. PyTorch 2.0+ native SDPA / Flash Attention (automatic when using torch >= 2.0)
    3. Fall back to standard attention silently.
    """
    # xformers — fastest for float16 on Ampere (RTX 3090 etc.)
    try:
        import xformers  # noqa: F401
        pipeline.enable_xformers_memory_efficient_attention()
        logging.info("xformers memory-efficient attention enabled.")
        return
    except Exception as exc:
        logging.info("xformers not available (%s); trying PyTorch SDPA.", exc)

    # PyTorch 2.x+ SDPA — automatically uses Flash Attention 2 when available.
    # Just enabling the flag here; diffusers uses it via the attention_processor.
    try:
        import torch
        if hasattr(torch.backends, "cuda") and int(torch.__version__.split(".")[0]) >= 2:
            # attempt_enable_mem_efficient_sdp / enable_flash_sdp are best-effort
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            logging.info("PyTorch SDPA (Flash Attention) enabled.")
    except Exception as exc:
        logging.info("Could not configure PyTorch SDPA: %s", exc)


# ---------------------------------------------------------------------------
# Model merge helpers
# ---------------------------------------------------------------------------

def _resolve_transformer_sd_paths(entry: ModelEntry) -> list:
    """Return the path(s) of a component's transformer weights.

    - local_path: read straight from the model dir.
    - hf_repo_id: snapshot_download restricted to the transformer subfolder
      (downloads only if not cached; token supports private repos).
    Handles both a single safetensors file and the sharded
    ``diffusion_pytorch_model-00001-of-00002.safetensors`` layout.
    """
    from pathlib import Path
    if entry.source_type == "local_path":
        root = Path(entry.source)
    else:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(
            repo_id=entry.source,
            allow_patterns=["transformer/*"],
            token=entry.hf_api_key,
        ))
    transformer_dir = root / "transformer"
    single = transformer_dir / "diffusion_pytorch_model.safetensors"
    if single.exists():
        return [single]
    shards = sorted(transformer_dir.glob("diffusion_pytorch_model-*.safetensors"))
    if shards:
        return shards
    raise PipelineLoadError(
        f"No transformer weights found under {transformer_dir!s} "
        f"(expected diffusion_pytorch_model.safetensors or shards)."
    )


def _close_safetensors_handles(handles) -> None:
    """Close safe_open handles if supported; newer safetensors versions
    free the underlying mmap when the handle is garbage collected."""
    for h in handles:
        close = getattr(h, "close", None)
        if close is not None:
            close()


def _transformer_key_set(entry: ModelEntry) -> set:
    """Union of a model's transformer weight keys across safetensors shards.

    Shared by the merge architecture check and the composed-model override
    validation (diffusers-ui-dox) so the safetensors key-set pattern lives in
    exactly one place. May touch HF snapshots — call from a thread.
    """
    from safetensors import safe_open

    handles = [
        safe_open(str(p), framework="pt", device="cpu")
        for p in _resolve_transformer_sd_paths(entry)
    ]
    try:
        return set().union(*(set(h.keys()) for h in handles))
    finally:
        _close_safetensors_handles(handles)


def validate_merge_components(components: list[ModelEntry]) -> None:
    """Architecture pre-check: all components must expose the SAME key set.

    Compares every component's transformer key set against the first (base)
    component. Raises ModelMergeError with `incompatible` = {component_key: reason}
    for each mismatching component. Must run in a thread (may download HF
    weights on first use).
    """
    from backend.model_registry.registry import ModelMergeError

    base = components[0]
    base_keys = _transformer_key_set(base)
    incompatible: dict[str, str] = {}
    for comp in components[1:]:
        keys = _transformer_key_set(comp)
        if keys != base_keys:
            incompatible[comp.key] = (
                f"'{comp.name}' has a different architecture to the base model "
                f"'{base.name}' ({len(keys)} transformer weight keys vs "
                f"{len(base_keys)}). Mixing architectures (e.g. 600M + 1600M) "
                f"is not supported."
            )
    if incompatible:
        raise ModelMergeError("Merge architecture mismatch", incompatible=incompatible)


def _load_component_state_dict(entry: ModelEntry) -> dict:
    """Load a component's transformer tensors into a plain CPU dict.

    Opens the component's safetensors shards, reads every tensor at its native
    dtype, and closes the handles (mmaps) in a ``finally`` so only the returned
    tensors stay in RAM.
    """
    from safetensors import safe_open

    handles = [
        safe_open(str(p), framework="pt", device="cpu")
        for p in _resolve_transformer_sd_paths(entry)
    ]
    try:
        state_dict: dict[str, torch.Tensor] = {}
        for h in handles:
            for key in h.keys():
                state_dict[key] = h.get_tensor(key)
        return state_dict
    finally:
        _close_safetensors_handles(handles)


def _merge_transformer_state_dicts(
    components: list[ModelEntry], weights: list[float]
) -> dict:
    """Progressive weighted blend of transformer state dicts in CPU RAM.

    Loads component 0 into ``merged``, then folds each remaining component in
    one at a time at the running alpha ``a_i = w_i / sum(w_1..w_i)``, which
    yields exactly the weighted mean of all components. Each key is updated in
    place via ``mul_`` / ``add_``, casting the incoming tensor to the
    accumulated dtype. Only one extra component's tensors are in RAM at a time
    (one tensor per key) and only one component's safetensors handles are open
    at a time.
    """
    merged = _load_component_state_dict(components[0])
    if len(components) == 1:
        return merged

    from safetensors import safe_open

    prefix = weights[0]
    for i in tqdm(range(1, len(components))):
        prefix += weights[i]
        alpha = weights[i] / prefix

        handles = [
            safe_open(str(p), framework="pt", device="cpu")
            for p in _resolve_transformer_sd_paths(components[i])
        ]
        try:
            key_to_handle = {}
            for h in handles:
                for key in h.keys():
                    key_to_handle[key] = h
            for key, acc in tqdm(merged.items()):
                t = key_to_handle[key].get_tensor(key)
                if t.dtype != acc.dtype:
                    t = t.to(acc.dtype)
                acc.mul_(1 - alpha).add_(t, alpha=alpha)
        finally:
            _close_safetensors_handles(handles)

    return merged


def _load_merge_pipeline(entry: ModelEntry, registry) -> object:
    """Load a merge spec: blend transformer SDs, load base pipeline, swap weights."""
    if registry is None:
        raise PipelineLoadError("PipelineLoader was created without a registry; cannot resolve merge.")
    components = []
    for spec in entry.merge:
        comp = registry.get(spec.key)
        if comp is None:
            raise PipelineLoadError(
                f"Merge {entry.name!r} references model {spec.key!r} which is no longer in the registry."
            )
        components.append(comp)

    weights = [spec.weight for spec in entry.merge]
    merged_sd = _merge_transformer_state_dicts(components, weights)

    pipeline = _load_sana_pipeline(entry)          # base pipeline == first component
    try:
        pipeline.transformer.load_state_dict(merged_sd)   # strict=True (default)
    finally:
        del merged_sd                                 # free the CPU RAM merge buffer

    return pipeline


# ---------------------------------------------------------------------------
# Composed models: base SANA pipeline + trained transformer override
# (diffusers-ui-dox)
# ---------------------------------------------------------------------------

# Pipeline-style checkpoints save the transformer tensors under this prefix;
# bare checkpoints (transformer/diffusion_pytorch_model.safetensors content)
# have no prefix. One constant for both validate and apply.
_PIPELINE_KEY_PREFIX = "transformer."


def _strip_pipeline_prefix(keys: set) -> set:
    """Normalize a state-dict key set: drop ``transformer.`` if ALL keys carry it."""
    if keys and all(k.startswith(_PIPELINE_KEY_PREFIX) for k in keys):
        return {k[len(_PIPELINE_KEY_PREFIX):] for k in keys}
    return keys


def validate_transformer_override(base_entry: ModelEntry, transformer_path: str) -> None:
    """Creation-time architecture check for a composed model (diffusers-ui-dox).

    The override file must be an existing .safetensors whose (prefix-normalized)
    key set equals the base pipeline's transformer key set (union across shards)
    — the same comparison validate_merge_components runs between components, so
    an incompatible fine-tune fails at registration, not at generation time.
    May read HF snapshots; call it from a thread. Raises ModelMergeError (a
    ValueError) with a human-readable message; the API maps it to HTTP 400.
    """
    from safetensors import safe_open
    from backend.model_registry.registry import ModelMergeError

    path = Path(transformer_path)
    if not path.is_file():
        raise ModelMergeError(f"Trained transformer file not found: {transformer_path!r}")
    if path.suffix.lower() != ".safetensors":
        raise ModelMergeError(
            f"Trained transformer file must be a .safetensors state dict "
            f"(got {path.suffix or 'no extension'!r}): {transformer_path!r}"
        )

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        override_keys = _strip_pipeline_prefix(set(handle.keys()))
    base_keys = _transformer_key_set(base_entry)
    if override_keys != base_keys:
        raise ModelMergeError(
            f"'{path.name}' does not match the transformer architecture of "
            f"{base_entry.name!r} ({len(override_keys)} weight keys vs "
            f"{len(base_keys)} in the base). The file must hold the full "
            f"SanaTransformer2DModel state dict — LoRA and partial "
            f"checkpoints are not supported here."
        )


def _apply_transformer_override(pipeline, entry: ModelEntry) -> None:
    """Swap a loaded SANA pipeline's transformer weights for the override file.

    The trained file supplies the WEIGHTS; the base pipeline directory supplies
    the architecture (transformer/config.json), text encoder, VAE and scheduler
    — the in-memory equivalent of the manual cp -al + hardlink workflow.
    ``load_state_dict`` copies via ``param.copy_``, which casts (an fp32
    checkpoint lands in the bf16 module) into already-device-placed params, so
    no dtype/device handling is needed here.
    """
    from safetensors.torch import load_file

    path = Path(entry.transformer_override)
    state_dict = load_file(str(path))
    if all(k.startswith(_PIPELINE_KEY_PREFIX) for k in state_dict):
        state_dict = {k[len(_PIPELINE_KEY_PREFIX):]: v for k, v in state_dict.items()}
    try:
        pipeline.transformer.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise PipelineLoadError(
            _override_mismatch_message(entry, path, pipeline.transformer, state_dict, exc)
        ) from exc
    logging.info("Composed model %r: transformer weights replaced from %s",
                 entry.name, path)


def _override_mismatch_message(entry: ModelEntry, path: Path, transformer,
                               state_dict: dict, exc: RuntimeError) -> str:
    """Actionable PipelineLoadError text for a failed override swap.

    Names the model and file and quantifies the key-set delta, previewing only
    the first few keys each way (a real transformer has thousands of keys).
    """
    model_keys = set(transformer.state_dict().keys())
    sd_keys = set(state_dict.keys())
    missing = sorted(model_keys - sd_keys)        # expected, absent from file
    unexpected = sorted(sd_keys - model_keys)     # in file, not in the module

    def preview(keys: list[str]) -> str:
        head = ", ".join(keys[:10])
        return head + (", …" if len(keys) > 10 else "")

    parts = []
    if missing:
        parts.append(f"{len(missing)} missing key(s) [{preview(missing)}]")
    if unexpected:
        parts.append(f"{len(unexpected)} unexpected key(s) [{preview(unexpected)}]")
    if not parts:
        # Same key set but e.g. a shape mismatch — surface the loader's own words.
        return (
            f"Transformer override of model {entry.name!r} failed to load from "
            f"{path}: {str(exc)[:500]}"
        )
    return (
        f"Transformer override of model {entry.name!r} does not match the base "
        f"architecture ({', '.join(parts)}). File: {path}"
    )


