"""Single declarative registry of model bases (``BaseSpec``).

One entry per base owns everything that used to be duplicated across the
codebase:

- worker capabilities (re-exported through ``backend/pipeline/capabilities.py``)
- scanner detection rules (``class_names`` / ``file_signatures`` / ``name_patterns``)
- UI metadata for the frontend (labels, install hints, sampling defaults),
  served as JSON by ``GET /api/v2/models/bases``
- loader configuration (``loader_kind``, ``dtype``, quantization/remote-code
  knobs) consumed by the generic modern loader in ``loader.py``

Adding a new modern diffusers base should then mean adding ONE entry here
(plus a test fixture) — no other production file changes.

Ordering matters: ``BASE_SPECS`` is deliberately ordered **newest /
most-specific first** so the scanner and frontend name-pattern fallbacks check
specific bases before generic ones (a hypothetical ``sdxl-2`` must not be
swallowed by the ``sd-2`` or ``sdxl`` patterns, custom transformer pipelines
not by the sana ``"transformer"`` heuristic).

No ``torch`` import at module load: dtypes are plain strings so this module
stays fast and pure-Python for unit tests and API serialization;
``loader._resolve_dtype()`` maps them to torch dtypes at load time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BaseCapabilities:
    resolution_step: int             # dims must snap to a multiple of this
    preview_variant: str | None      # TAESD variant key, or None => no live preview frames
    scheduler_swap: bool             # may _apply_scheduler replace the serialized scheduler?
                                     # (False => prediction_type is ignored too)
    step_callback: bool              # does the pipeline accept callback_on_step_end?
                                     # (the cancel + preview path)
    compel: bool                     # is prompt encoding via Compel supported at all?
    cfg_rescale: bool                # does __call__ accept `guidance_rescale`?
    fp16_autocast: bool              # wrap CUDA runs in a float16 autocast? (False for bf16-native bases)
    img2img: bool
    loras: bool
    merges: bool
    quantization: bool               # does the loader honor int8/int4?


@dataclass(frozen=True)
class VariantDefault:
    """Sampling default applied when the model NAME contains ``substring``
    (checked against model.name.lower()), e.g. turbo variants."""
    substring: str
    steps: int
    cfg: float


@dataclass(frozen=True)
class BaseSpec:
    # ── identity & UI ─────────────────────────────────────────────────
    id: str
    label: str                                   # HF-install dropdown label
    badge_label: str                             # short chip label on model cards
    capabilities: BaseCapabilities
    install_hint: str | None = None              # license / remote-code notice in the install card

    # ── scanner detection rules (specificity: file > class > name) ────
    class_names: tuple[str, ...] = ()            # model_index.json["_class_name"] matches
    file_signatures: tuple[str, ...] = ()        # file that must exist in the pipeline dir
    name_patterns: tuple[str, ...] = ()          # lowercased-substring fallback

    # ── sampling defaults (applied on model switch; None = keep user values) ──
    default_steps: int | None = None
    default_cfg: float | None = None
    variant_defaults: tuple[VariantDefault, ...] = ()

    # ── loader configuration (consumed by loader._load_modern_pipeline /
    #    PipelineLoader.load dispatch) ────────────────────────────────
    loader_kind: Literal["legacy_sd", "sana", "modern"] = "legacy_sd"
    dtype: str | dict[str, str] = "bfloat16"     # str, or per-module dict with a "default" key
    quantizable_components: tuple[str, ...] = () # e.g. ("transformer", "text_encoder"); VAE never listed
    custom_pipeline: str | None = None           # remote-code pipeline module, e.g. "pipeline_moss_image"
    lora_target: Literal["pipeline", "transformer"] = "pipeline"
    # Where the worker injects LoRAs (diffusers-ui-pg6): "pipeline" = the native
    # LoraPipeline mixin (pipeline.load_lora_weights — includes the community
    # format converters for krea2/zimage); "transformer" = remote-code pipelines
    # without a pipeline-level LoRA API (openmoss) get PEFT adapters injected
    # directly on the ModelMixin transformer (transformer.load_lora_adapter).
    reinit_scheduler: bool = False               # rebuild scheduler from its config after load
    default_vae_tiling: bool = False             # best-effort VAE tiling even when entry.vae_tiling is False
    load_error_hint: str | None = None           # extra guidance appended to load failures


# Ordered newest / most-specific first — see module docstring.
BASE_SPECS: dict[str, BaseSpec] = {
    # krea2 — loads through the generic modern loader (diffusers-ui-hrp.2):
    # int8/int4 quantization of transformer + text_encoder is supported on day
    # one, so the capability row matches openmoss's (Gated license access aside).
    "krea2": BaseSpec(
        id="krea2",
        label="Krea 2",
        badge_label="Krea 2",
        install_hint=(
            "Krea 2 repos are gated by the Krea Community License: accept it on "
            "the model page and paste an HF token."
        ),
        capabilities=BaseCapabilities(
            resolution_step=16, preview_variant=None, scheduler_swap=False, step_callback=True,
            compel=False, cfg_rescale=False, fp16_autocast=False, img2img=False, loras=True,
            merges=False, quantization=True,
        ),
        class_names=("Krea2Pipeline",),
        name_patterns=("krea",),
        default_steps=28,
        default_cfg=4.5,
        variant_defaults=(VariantDefault("turbo", 8, 0.0),),
        loader_kind="modern",
        dtype="bfloat16",
        quantizable_components=("transformer", "text_encoder"),
        load_error_hint=(
            "Krea 2 repos are gated by the Krea Community License: accept it on "
            "the model page and paste an HF token (hf_api_key)."
        ),
    ),
    "openmoss": BaseSpec(
        id="openmoss",
        label="MOSS-Image (OpenMOSS)",
        badge_label="MOSS-Image",
        install_hint=(
            "MOSS-Image ships custom Python that this app executes locally; only "
            "install from OpenMOSS official sources."
        ),
        capabilities=BaseCapabilities(
            resolution_step=16, preview_variant=None, scheduler_swap=False, step_callback=False,
            compel=False, cfg_rescale=False, fp16_autocast=False, img2img=False, loras=True,
            merges=False, quantization=True,
        ),
        class_names=("MOSSImagePipeline",),
        file_signatures=("pipeline_moss_image.py",),
        name_patterns=("moss",),
        default_steps=50,
        default_cfg=3.0,
        loader_kind="modern",
        # Per-module dtypes from the model card: bf16 DiT + LLM encoder, fp32
        # FLUX.2 VAE. The mixed dtype must stay exactly as shipped.
        dtype={"default": "bfloat16", "vae": "float32"},
        quantizable_components=("transformer", "text_encoder"),
        custom_pipeline="pipeline_moss_image",
        # pipeline_moss_image.py (verified Dec 2026 against OpenMOSS-Team/
        # MOSS-Image-Base source) has no pipeline-level LoRA API, but its
        # MOSSImageTransformer is a plain diffusers ModelMixin — so the worker
        # injects PEFT adapters at transformer level (diffusers-ui-pg6).
        lora_target="transformer",
        reinit_scheduler=True,
        default_vae_tiling=True,
        load_error_hint=(
            "openmoss requires CUDA — check (1) diffusers/transformers/torch "
            "versions against the model card, (2) repo accessibility / "
            "hf_api_key."
        ),
    ),
    # zimage — added as the epic's proof that ONE declarative entry is enough
    # (diffusers-ui-hrp.4): detection, install/validation, UI defaults, worker
    # capabilities, and int8/int4 quantization all fall out of this row alone.
    "zimage": BaseSpec(
        id="zimage",
        label="Z-Image",
        badge_label="Z-Image",
        # Apache 2.0, ungated — no install hint needed.
        capabilities=BaseCapabilities(
            resolution_step=16, preview_variant=None, scheduler_swap=False, step_callback=True,
            compel=False, cfg_rescale=False, fp16_autocast=False, img2img=False, loras=True,
            merges=False, quantization=True,
        ),
        class_names=("ZImagePipeline",),
        name_patterns=("z-image", "zimage", "z_image"),
        default_steps=28,
        default_cfg=4.0,
        # Official Tongyi-MAI/Z-Image-Turbo model card: 9 steps, guidance 0.0.
        variant_defaults=(VariantDefault("turbo", 9, 0.0),),
        loader_kind="modern",
        dtype="bfloat16",
        quantizable_components=("transformer", "text_encoder"),
    ),
    "sana": BaseSpec(
        id="sana",
        label="SANA",
        badge_label="sana",
        capabilities=BaseCapabilities(
            resolution_step=32, preview_variant="sana", scheduler_swap=True, step_callback=True,
            compel=True, cfg_rescale=False, fp16_autocast=False, img2img=True, loras=True,
            merges=True, quantization=True,
        ),
        name_patterns=("sana",),
        loader_kind="sana",
        dtype="bfloat16",
    ),
    "sdxl": BaseSpec(
        id="sdxl",
        label="SDXL",
        badge_label="sdxl",
        capabilities=BaseCapabilities(
            resolution_step=8, preview_variant="sdxl", scheduler_swap=True, step_callback=True,
            compel=True, cfg_rescale=True, fp16_autocast=True, img2img=True, loras=True,
            merges=False, quantization=False,
        ),
        name_patterns=("xl", "sdxl"),
        loader_kind="legacy_sd",
    ),
    "sd-2": BaseSpec(
        id="sd-2",
        label="SD 2.x",
        badge_label="sd-2",
        capabilities=BaseCapabilities(
            resolution_step=8, preview_variant="sd1", scheduler_swap=True, step_callback=True,
            compel=True, cfg_rescale=True, fp16_autocast=True, img2img=True, loras=True,
            merges=False, quantization=False,
        ),
        name_patterns=("2.0", "2-", "sd2"),
        loader_kind="legacy_sd",
    ),
    "sd-1": BaseSpec(
        id="sd-1",
        label="SD 1.x",
        badge_label="sd-1",
        capabilities=BaseCapabilities(
            resolution_step=8, preview_variant="sd1", scheduler_swap=True, step_callback=True,
            compel=True, cfg_rescale=True, fp16_autocast=True, img2img=True, loras=True,
            merges=False, quantization=False,
        ),
        # No name patterns: sd-1 is the scanner's fallback for unknown names.
        loader_kind="legacy_sd",
    ),
}


def spec_for(base: str) -> BaseSpec:
    """Return the spec for ``base``. Unknown bases raise KeyError."""
    try:
        return BASE_SPECS[base]
    except KeyError:
        raise KeyError(
            f"Unknown model base {base!r}: no BaseSpec entry "
            f"(known: {', '.join(BASE_SPECS)})"
        ) from None


def all_base_specs() -> list[BaseSpec]:
    """All specs in specificity order (also the frontend dropdown order)."""
    return list(BASE_SPECS.values())


def spec_to_public_dict(spec: BaseSpec) -> dict:
    """JSON-safe projection of a spec for ``GET /api/v2/models/bases``.

    Deliberately omits loader internals (loader_kind, dtype,
    quantizable_components, custom_pipeline, …) — the frontend only needs
    identity, detection patterns, sampling defaults, and capabilities.
    Capability keys are camelCase to match ``frontend/bases.js``.
    """
    caps = spec.capabilities
    return {
        "id": spec.id,
        "label": spec.label,
        "badge_label": spec.badge_label,
        "install_hint": spec.install_hint,
        "name_patterns": list(spec.name_patterns),
        "default_steps": spec.default_steps,
        "default_cfg": spec.default_cfg,
        "variant_defaults": [
            {"substring": v.substring, "steps": v.steps, "cfg": v.cfg}
            for v in spec.variant_defaults
        ],
        "capabilities": {
            "resolutionStep": caps.resolution_step,
            "preview": caps.preview_variant,
            "schedulerSwap": caps.scheduler_swap,
            "stepCallback": caps.step_callback,
            "compel": caps.compel,
            "cfgRescale": caps.cfg_rescale,
            "img2img": caps.img2img,
            "loras": caps.loras,
            "merges": caps.merges,
            "quantization": caps.quantization,
        },
    }
