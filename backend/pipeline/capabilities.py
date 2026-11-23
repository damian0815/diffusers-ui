"""Declarative per-model-base capability table.

Replaces the ``is_sana`` / ``is_sdxl``-style booleans that ``PipelineWorker._run_batch``
used to encode in scattered branches. Adding a new model base should mean adding one
row here (plus a loader function), not hunting for boolean flags in the worker.

The four rows for the existing bases reproduce *exactly* the behavior those scattered
booleans encoded — that equivalence is the regression bar
(see tests/unit/test_capabilities.py):

    | base  | res_step | preview | swap | step_cb | compel | cfg_rescale | fp16  | img2img | loras | merges | quant |
    |-------|----------|---------|------|---------|--------|-------------|-------|---------|-------|--------|-------|
    | sd-1  | 8        | sd1     | yes  | yes     | yes    | yes         | yes   | yes     | yes   | no     | no    |
    | sd-2  | 8        | sd1     | yes  | yes     | yes    | yes         | yes   | yes     | yes   | no     | no    |
    | sdxl  | 8        | sdxl    | yes  | yes     | yes    | yes         | yes   | yes     | yes   | no     | no    |
    | sana  | 32       | sana    | yes  | yes     | yes    | no          | no    | yes     | yes   | yes    | yes   |

The base-specific *implementations* that cannot be expressed as a boolean (which
prompt encoder to run, how to run img2img, which extra ``__call__`` kwargs to pass)
live in the lookup tables at the bottom of this module, so the worker can stay
boolean-free.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaseCapabilities:
    resolution_step: int             # dims must snap to a multiple of this
    preview_variant: str | None      # TAESD variant key, or None => no live preview frames
    scheduler_swap: bool             # may _apply_scheduler replace the serialized scheduler?
                                     # (False => prediction_type is ignored too)
    step_callback: bool              # does the pipeline accept callback_on_step_end?
                                   # (the cancel + preview path)
    compel: bool                     # is prompt encoding via Compel supported at all?
    cfg_rescale: bool               # does __call__ accept `guidance_rescale`?
    fp16_autocast: bool             # wrap CUDA runs in a float16 autocast? (False for bf16-native bases)
    img2img: bool
    loras: bool
    merges: bool
    quantization: bool               # does the loader honor int8/int4?


CAPABILITIES: dict[str, BaseCapabilities] = {
    "sd-1": BaseCapabilities(
        resolution_step=8, preview_variant="sd1", scheduler_swap=True, step_callback=True,
        compel=True, cfg_rescale=True, fp16_autocast=True, img2img=True, loras=True,
        merges=False, quantization=False,
    ),
    "sd-2": BaseCapabilities(
        resolution_step=8, preview_variant="sd1", scheduler_swap=True, step_callback=True,
        compel=True, cfg_rescale=True, fp16_autocast=True, img2img=True, loras=True,
        merges=False, quantization=False,
    ),
    "sdxl": BaseCapabilities(
        resolution_step=8, preview_variant="sdxl", scheduler_swap=True, step_callback=True,
        compel=True, cfg_rescale=True, fp16_autocast=True, img2img=True, loras=True,
        merges=False, quantization=False,
    ),
    "sana": BaseCapabilities(
        resolution_step=32, preview_variant="sana", scheduler_swap=True, step_callback=True,
        compel=True, cfg_rescale=False, fp16_autocast=False, img2img=True, loras=True,
        merges=True, quantization=True,
    ),
    # krea2 — values per the Krea 2 worker bead. quantization stays False until
    # diffusers-ui-004.8 lands int8/int4 loading (and flips this row + JS mirror).
    "krea2": BaseCapabilities(
        resolution_step=16, preview_variant=None, scheduler_swap=False, step_callback=True,
        compel=False, cfg_rescale=False, fp16_autocast=False, img2img=False, loras=False,
        merges=False, quantization=False,
    ),
    # openmoss — values per the MOSS-Image worker bead. quantization flipped
    # True by diffusers-ui-2e7.8 (int8/int4 load via pipeline-level
    # bitsandbytes PipelineQuantizationConfig; CUDA-only).
    "openmoss": BaseCapabilities(
        resolution_step=16, preview_variant=None, scheduler_swap=False, step_callback=False,
        compel=False, cfg_rescale=False, fp16_autocast=False, img2img=False, loras=False,
        merges=False, quantization=True,
    ),
}

# Which prompt-encoder path the worker should run for a base. Kept in a table (rather
# than leaving an ``if base == ...`` branch in the worker): "sana" runs the Gemma
# builder, "sdxl"/"sd" share the Compel builder.
_PROMPT_ENCODERS: dict[str, str] = {
    "sd-1": "sd",
    "sd-2": "sd",
    "sdxl": "sdxl",
    "sana": "sana",
}

# How a base runs img2img: "native" passes image + strength to __call__,
# "precomputed_timesteps" truncates the schedule ahead of time and patches the scheduler
# (SANA's __call__ cannot take a pre-noised latent).
_IMG2IMG_IMPLS: dict[str, str] = {
    "sd-1": "native",
    "sd-2": "native",
    "sdxl": "native",
    "sana": "precomputed_timesteps",
}

# Extra __call__ kwargs some bases accept / need (base-keyed; empty if none).
# These replace the old ``if is_sana: call_kwargs[...]`` branch in the worker.
# ``None`` values are only passed when the request leaves the field at its
# "unset"/default sentinel (see ``worker._build_call_kwargs``): sana's
# ``complex_human_instruction=None`` means "use the pipeline's default", not
# "always pass None".
_CALL_EXTRAS: dict[str, dict] = {
    "sana": {"use_resolution_binning": False, "complex_human_instruction": None},
}


def capabilities_for(base: str) -> BaseCapabilities:
    """Return the capability row for ``base``.

    Unknown bases raise rather than silently inheriting the SD-family behavior —
    that is what makes future bases safe.
    """
    try:
        return CAPABILITIES[base]
    except KeyError:
        raise KeyError(
            f"Unknown model base {base!r}: no capability row "
            f"(known: {', '.join(sorted(CAPABILITIES))})"
        ) from None


def prompt_encoder_for(base: str) -> str:
    """Which Compel-side prompt encoder the worker should run for this base."""
    capabilities_for(base)  # reject unknown bases
    return _PROMPT_ENCODERS[base]


def img2img_impl_for(base: str) -> str:
    """How this base runs img2img ("native" | "precomputed_timesteps")."""
    capabilities_for(base)
    return _IMG2IMG_IMPLS[base]


def pipeline_call_extras(base: str) -> dict:
    """Extra ``__call__`` kwargs this base needs (a copy, empty if none)."""
    capabilities_for(base)
    return dict(_CALL_EXTRAS.get(base, {}))


def unsupported_feature_error(base: str, feature: str) -> str:
    """Human message for requests using a feature this base does not support."""
    return (
        f"{feature} is not supported for models with base {base!r} — "
        f"remove it from the request and retry."
    )
