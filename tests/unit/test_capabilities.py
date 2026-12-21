"""Regression bar for the per-base capability table: the four existing bases must
match exactly what the old ``is_sana`` / ``is_sdxl`` booleans encoded in the worker."""

import pytest

from backend.pipeline.capabilities import (
    BaseCapabilities,
    CAPABILITIES,
    capabilities_for,
    img2img_impl_for,
    pipeline_call_extras,
    prompt_encoder_for,
    unsupported_feature_error,
)

# (resolution_step, preview_variant, scheduler_swap, step_callback, compel,
#  cfg_rescale, fp16_autocast, img2img, loras, merges, quantization, trained_null)
EXPECTED_ROWS = {
    "sd-1": BaseCapabilities(8, "sd1", True, True, True, True, True, True, True, False, False),
    "sd-2": BaseCapabilities(8, "sd1", True, True, True, True, True, True, True, False, False),
    "sdxl": BaseCapabilities(8, "sdxl", True, True, True, True, True, True, True, False, False),
    # trained_null=True is what makes the Generate panel offer the CFG-null switch
    # for SANA only (diffusers-ui-gs7).
    "sana": BaseCapabilities(32, "sana", True, True, True, False, False, True, True, True, True, True),
}


@pytest.mark.parametrize("base", sorted(EXPECTED_ROWS))
def test_row_reproduces_legacy_flags(base):
    assert capabilities_for(base) == EXPECTED_ROWS[base]


def test_table_covers_every_domain_base():
    from backend.model_registry.bases import BASE_SPECS
    assert set(BASE_SPECS) == set(CAPABILITIES)
    for base, spec in BASE_SPECS.items():
        assert spec.id == base
        assert CAPABILITIES[base] is spec.capabilities


def test_trained_null_is_sana_only():
    """The per-generation CFG-null switch (diffusers-ui-gs7) is offered only for
    bases that actually have a trained null — SANA's y_embedding."""
    assert capabilities_for("sana").trained_null is True
    for base in ("sd-1", "sd-2", "sdxl", "krea2", "openmoss", "zimage"):
        assert capabilities_for(base).trained_null is False, base


def test_bogus_base_raises():
    with pytest.raises(KeyError) as excinfo:
        capabilities_for("bogus")
    assert "bogus" in str(excinfo.value)


@pytest.mark.parametrize("helper", [prompt_encoder_for, img2img_impl_for])
def test_helpers_reject_unknown_base(helper):
    with pytest.raises(KeyError):
        helper("bogus")


def test_prompt_encoders():
    assert prompt_encoder_for("sd-1") == "sd"
    assert prompt_encoder_for("sd-2") == "sd"
    assert prompt_encoder_for("sdxl") == "sdxl"
    assert prompt_encoder_for("sana") == "sana"
    # diffusers-ui-xt4: CompelForZImage (compel>=2.7) — the caps flip must come
    # with this route, or the worker KeyErrors the moment a zimage batch runs.
    assert prompt_encoder_for("zimage") == "zimage"


def test_compel_rows():
    """Which bases may route prompts through Compel at all. Z-Image joined with
    compel 2.7 (diffusers-ui-xt4); krea2/openmoss still have no Compel wrapper,
    so their Generate controls stay hidden and batches take raw strings."""
    for base in ("sd-1", "sd-2", "sdxl", "sana", "zimage"):
        assert capabilities_for(base).compel is True, base
    for base in ("krea2", "openmoss"):
        assert capabilities_for(base).compel is False, base


def test_img2img_impls():
    assert img2img_impl_for("sd-1") == "native"
    assert img2img_impl_for("sdxl") == "native"
    assert img2img_impl_for("sana") == "precomputed_timesteps"
    # FLUX.2 Klein: __call__ takes image= but NO strength (diffusers-ui-2xi.2)
    assert img2img_impl_for("flux2_klein") == "reference_edit"
    # img2img-unsupported bases have no row — the worker guards on caps first
    with pytest.raises(KeyError):
        img2img_impl_for("zimage")


def test_img2img_impls_derived_from_specs():
    """_IMG2IMG_IMPLS is projected from BaseSpec.img2img_impl — one declaration
    per base (no capability-table row to forget when a base is added)."""
    from backend.pipeline.capabilities import _IMG2IMG_IMPLS
    from backend.model_registry.bases import BASE_SPECS
    assert _IMG2IMG_IMPLS == {
        b: s.img2img_impl for b, s in BASE_SPECS.items() if s.img2img_impl
    }


def test_call_extras_only_sana_has_any():
    assert pipeline_call_extras("sana") == {
        "use_resolution_binning": False,
        "complex_human_instruction": None,
    }
    for base in ("sd-1", "sd-2", "sdxl"):
        assert pipeline_call_extras(base) == {}
    # callers must never mutate the table itself
    pipeline_call_extras("sana")["extra"] = 1
    assert "extra" not in pipeline_call_extras("sana")


def test_unsupported_feature_error_mentions_both():
    msg = unsupported_feature_error("sana", "img2img")
    assert "img2img" in msg and "sana" in msg
