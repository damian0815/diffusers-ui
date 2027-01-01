"""Declarative per-model-base capability table.

Replaces the ``is_sana`` / ``is_sdxl``-style booleans that ``PipelineWorker._run_batch``
used to encode in scattered branches. Adding a new model base should mean adding one
``BaseSpec`` entry in ``backend/model_registry/bases.py``, not hunting for boolean
flags in the worker.

``BaseCapabilities`` lives in ``bases.py`` (the single source of truth); it is
re-exported here so existing imports keep working, and ``CAPABILITIES`` is
derived directly from ``BASE_SPECS`` so there is only ONE table. The regression
bar for the legacy rows lives in tests/unit/test_capabilities.py.

The base-specific *implementations* that cannot be expressed as a boolean (which
prompt encoder to run, how to run img2img, which extra ``__call__`` kwargs to pass)
live in the lookup tables at the bottom of this module, so the worker can stay
boolean-free.
"""

from __future__ import annotations

from backend.model_registry.bases import BASE_SPECS, BaseCapabilities

__all__ = [
    "BaseCapabilities",
    "CAPABILITIES",
    "capabilities_for",
    "prompt_encoder_for",
    "img2img_impl_for",
    "pipeline_call_extras",
    "unsupported_feature_error",
]

# Derived from the single BaseSpec registry — do not add rows here.
CAPABILITIES: dict[str, BaseCapabilities] = {
    base: spec.capabilities for base, spec in BASE_SPECS.items()
}

# Which prompt-encoder path the worker should run for a base. Kept in a table (rather
# than leaving an ``if base == ...`` branch in the worker): "sana" runs the Gemma
# builder, "sdxl"/"sd" share the Compel builder, "zimage" the Qwen3 chat-template
# builder (diffusers-ui-xt4).
_PROMPT_ENCODERS: dict[str, str] = {
    "sd-1": "sd",
    "sd-2": "sd",
    "sdxl": "sdxl",
    "sana": "sana",
    "zimage": "zimage",
}

# How a base runs img2img: "native" passes image + strength to __call__,
# "precomputed_timesteps" truncates the schedule ahead of time and patches the scheduler
# (SANA's __call__ cannot take a pre-noised latent), "reference_edit" passes
# image only — FLUX.2 Klein's __call__ has no strength, the image is a
# conditioning reference (diffusers-ui-2xi.2). Derived from the BaseSpec
# ``img2img_impl`` rows — do not add entries here.
_IMG2IMG_IMPLS: dict[str, str] = {
    base: spec.img2img_impl
    for base, spec in BASE_SPECS.items()
    if spec.img2img_impl is not None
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
    """How this base runs img2img
    ("native" | "precomputed_timesteps" | "reference_edit" | "first_frame")."""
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
