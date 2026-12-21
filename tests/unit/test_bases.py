"""Unit tests for the single BaseSpec registry (backend/model_registry/bases.py).

These prove the declarative registry is internally consistent, JSON-serializable
for the API, and that the domain/scanner/capabilities all read from it.
"""
import json

import pytest

from backend.model_registry.bases import (
    BASE_SPECS,
    EPSILON_SAMPLERS,
    FLOW_MATCH_SAMPLERS,
    BaseSpec,
    all_base_specs,
    cfg_conflict_error,
    cfg_constraint_for,
    default_sampler_for_base,
    samplers_for_base,
    sampler_conflict_error,
    spec_for,
    spec_to_public_dict,
)
from backend.pipeline.capabilities import CAPABILITIES, capabilities_for

EXISTING_BASES = ["sd-1", "sd-2", "sdxl", "sana", "krea2", "openmoss", "flux2_klein"]


# ── spec_for ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("base", EXISTING_BASES)
def test_spec_for_existing_bases(base):
    spec = spec_for(base)
    assert isinstance(spec, BaseSpec)
    assert spec.id == base


def test_spec_for_unknown_raises_keyerror():
    with pytest.raises(KeyError) as excinfo:
        spec_for("bogus-base")
    assert "bogus-base" in str(excinfo.value)


def test_all_base_specs_matches_dict():
    specs = all_base_specs()
    assert [s.id for s in specs] == list(BASE_SPECS.keys())


# ── table consistency ─────────────────────────────────────────────────────

def test_base_ids_match_dict_keys():
    for base, spec in BASE_SPECS.items():
        assert spec.id == base


def test_capabilities_derived_from_specs():
    # capabilities.py's CAPABILITIES is exactly the BaseSpec.capabilities rows.
    assert CAPABILITIES == {b: s.capabilities for b, s in BASE_SPECS.items()}
    for base in BASE_SPECS:
        assert capabilities_for(base) is BASE_SPECS[base].capabilities


def test_specificity_order():
    # krea2 / openmoss ahead of sana so their transformer-bearing pipelines are
    # not swallowed by the sana heuristic; sd-1 (the no-pattern fallback) last.
    order = list(BASE_SPECS)
    assert order.index("krea2") < order.index("sana")
    assert order.index("openmoss") < order.index("sana")
    assert order[-1] == "sd-1"


# ── spec_to_public_dict ───────────────────────────────────────────────────

@pytest.mark.parametrize("base", EXISTING_BASES)
def test_public_dict_is_json_safe(base):
    d = spec_to_public_dict(spec_for(base))
    # Round-trips through JSON with no dataclass/tuple errors.
    assert json.loads(json.dumps(d)) == d


def test_public_dict_shape():
    d = spec_to_public_dict(spec_for("openmoss"))
    for key in ("id", "label", "badge_label", "install_hint", "name_patterns",
                "default_steps", "default_cfg", "variant_defaults", "capabilities"):
        assert key in d
    caps = d["capabilities"]
    # camelCase keys matching frontend/bases.js
    for key in ("resolutionStep", "preview", "schedulerSwap", "stepCallback",
                "compel", "cfgRescale", "img2img", "img2imgImpl", "loras",
                "merges", "quantization", "trainedNull", "negativePrompt"):
        assert key in caps
    assert caps["quantization"] is True
    assert caps["resolutionStep"] == 16


def test_public_dict_trained_null_flag():
    """frontend/bases.js shows the per-generation CFG-null switch from exactly
    this key (diffusers-ui-gs7) — SANA yes, everything else no."""
    assert spec_to_public_dict(spec_for("sana"))["capabilities"]["trainedNull"] is True
    for base in ("krea2", "openmoss", "zimage", "sdxl", "sd-2", "sd-1"):
        assert spec_to_public_dict(spec_for(base))["capabilities"]["trainedNull"] is False, base


def test_public_dict_variant_defaults_shape():
    d = spec_to_public_dict(spec_for("krea2"))
    assert d["variant_defaults"] == [
        {"substring": "turbo", "steps": 8, "cfg": 0.0, "cfg_locked": True}]


def test_modern_rows_declare_tae_preview_variants():
    """diffusers-ui-j2a acceptance: GET /api/v2/models/bases must report the
    tiny-decoder variants for the three 16/32-ch flow-match rows."""
    assert spec_for("zimage").capabilities.preview_variant == "taef1"
    assert spec_for("openmoss").capabilities.preview_variant == "taef2"
    assert spec_for("krea2").capabilities.preview_variant == "taew21"
    # "vae" stays as the generic sentinel key (still served, still dispatched)
    assert "vae" not in {spec_for(b).capabilities.preview_variant
                         for b in ("zimage", "openmoss", "krea2")}


def test_public_dict_omits_loader_internals():
    d = spec_to_public_dict(spec_for("openmoss"))
    for hidden in ("loader_kind", "dtype", "quantizable_components",
                   "custom_pipeline", "reinit_scheduler", "lora_target"):
        assert hidden not in d


def test_modern_bases_support_loras_via_declared_routes():
    """diffusers-ui-pg6: LoRAs are enabled on every modern base, injected via
    the pipeline mixin where diffusers implements it and via transformer-level
    PEFT for the remote-code openmoss pipeline."""
    for base in ("krea2", "openmoss", "zimage"):
        assert spec_for(base).capabilities.loras is True, base
    assert spec_for("krea2").lora_target == "pipeline"
    assert spec_for("zimage").lora_target == "pipeline"
    assert spec_for("openmoss").lora_target == "transformer"
    # img2img remains unsupported on the other modern bases (flux2_klein is
    # the first exception — "reference_edit", diffusers-ui-2xi.2)
    for base in ("krea2", "openmoss", "zimage"):
        assert spec_for(base).capabilities.img2img is False, base


# ── sampler policy (diffusers-ui-43e) ─────────────────────────────────────

def test_families_are_disjoint_and_complete():
    """The declared names must be exactly the ones SAMPLER_MAP can build. The
    pairing lives in worker.py (which owns the name → class mapping and imports
    torch, so it cannot be checked from bases.py); it also runs at worker import."""
    from backend.pipeline.worker import SAMPLER_MAP
    assert not (set(EPSILON_SAMPLERS) & set(FLOW_MATCH_SAMPLERS))
    assert set(EPSILON_SAMPLERS) | set(FLOW_MATCH_SAMPLERS) == set(SAMPLER_MAP)


def test_flow_bases_declare_the_flow_family():
    """SANA denoises in flow space (its serialized scheduler config says
    prediction_type="flow_prediction"), and so do the modern flow bases."""
    for base in ("sana", "krea2", "openmoss", "zimage"):
        assert spec_for(base).sampler_family == "flow", base
    for base in ("sd-1", "sd-2", "sdxl"):
        assert spec_for(base).sampler_family == "epsilon", base


def test_samplers_for_base_is_preference_ordered_with_default_first():
    assert samplers_for_base("sana") == FLOW_MATCH_SAMPLERS
    assert default_sampler_for_base("sana") == "euler_flowmatch_dynshift"
    assert default_sampler_for_base("sd-1") == EPSILON_SAMPLERS[0]


def test_samplers_for_unknown_base_raises():
    with pytest.raises(KeyError):
        samplers_for_base("bogus-base")


def test_conflict_error_names_the_mismatching_sampler():
    """The exact request that used to die mid-denoise: SANA with euler_a."""
    msg = sampler_conflict_error("sana", "euler_a")
    assert msg is not None
    assert "euler_a" in msg and "sana" in msg and "euler_flowmatch_dynshift" in msg
    assert sampler_conflict_error("sana", "euler_flowmatch_shift8") is None
    assert sampler_conflict_error("sdxl", "euler_a") is None


def test_conflict_error_for_sd_base_given_a_flow_sampler():
    msg = sampler_conflict_error("sd-1", "euler_flowmatch_dynshift")
    assert msg is not None and "euler_flowmatch_dynshift" in msg


def test_conflict_error_distinguishes_unknown_names():
    msg = sampler_conflict_error("sana", "not_a_sampler")
    assert msg is not None and "Unknown sampler" in msg


def test_public_dict_exposes_allowed_samplers():
    """frontend/bases.js drives the sampler select from this key; index 0 is the
    default the panel selects."""
    assert spec_to_public_dict(spec_for("sana"))["allowed_samplers"] == list(
        FLOW_MATCH_SAMPLERS
    )
    for base in BASE_SPECS:
        allowed = spec_to_public_dict(spec_for(base))["allowed_samplers"]
        assert allowed[0] == default_sampler_for_base(base)


# ── CFG lock for distilled variants (diffusers-ui-zqz) ─────────────────────

def test_turbo_rows_are_cfg_locked():
    """Distillation bakes guidance into the weights: the row's cfg is the ONLY
    legal value, matched case-insensitively against the model name."""
    assert cfg_constraint_for("zimage", "Z-Image-Turbo") == 0.0
    assert cfg_constraint_for("zimage", "z-image-turbo-8bit") == 0.0  # substring
    assert cfg_constraint_for("krea2", "Krea-2-Turbo") == 0.0


def test_cfg_free_without_a_locking_row():
    """Non-distilled checkpoints on the same base, models without a name, and
    bases without any variant row keep the user's CFG."""
    for base, name in [
        ("zimage", "Z-Image-Base"),
        ("zimage", None),
        ("krea2", "Krea-2-Raw"),
        ("sana", "SANA-1.5-turbo"),   # sana has no cfg_locked row
        ("sd-1", "turbo-anime"),
    ]:
        assert cfg_constraint_for(base, name) is None, (base, name)


def test_cfg_constraint_unknown_base_raises():
    with pytest.raises(KeyError):
        cfg_constraint_for("bogus-base", "Z-Image-Turbo")


def test_cfg_conflict_error_names_the_model_and_locked_value():
    msg = cfg_conflict_error("zimage", "Z-Image-Turbo", 4.0)
    assert msg is not None
    assert "Z-Image-Turbo" in msg and "zimage" in msg and "CFG 0" in msg
    assert cfg_conflict_error("zimage", "Z-Image-Turbo", 0.0) is None
    assert cfg_conflict_error("zimage", "Z-Image", 4.0) is None


def test_explicit_cfg_locked_overrides_name_heuristic():
    """Explicit per-model cfg_locked is authoritative over substring matching."""
    # Explicitly locked even when name has no "turbo" and base has no variant row
    assert cfg_constraint_for("sdxl", "My Distilled Model", cfg_locked=True) == 0.0
    assert cfg_conflict_error("sdxl", "My Distilled Model", 7.5, cfg_locked=True) is not None
    assert cfg_conflict_error("sdxl", "My Distilled Model", 0.0, cfg_locked=True) is None
    # Explicitly unlocked even when name contains "turbo" on a locked base
    assert cfg_constraint_for("zimage", "Z-Image-Turbo", cfg_locked=False) is None
    assert cfg_conflict_error("zimage", "Z-Image-Turbo", 4.0, cfg_locked=False) is None


def test_public_dict_exposes_cfg_locked_flag():
    """frontend/bases.js cfgLockForModel keys the input lock off this member;
    bases without rows (sana) are served an empty list."""
    zv = spec_to_public_dict(spec_for("zimage"))["variant_defaults"]
    assert all(v["cfg_locked"] for v in zv)
    for v in spec_to_public_dict(spec_for("sana"))["variant_defaults"]:
        assert v["cfg_locked"] is False


# ── FLUX.2 Klein row (diffusers-ui-2xi.1) ─────────────────────────────────

def test_flux2_klein_is_a_pure_decl_entry():
    """Another zimage-style proof: ONE row drives detection, defaults, caps."""
    spec = spec_for("flux2_klein")
    assert spec.loader_kind == "modern"
    assert spec.class_names == ("Flux2KleinPipeline",)
    assert spec.quantizable_components == ("transformer", "text_encoder")
    caps = spec.capabilities
    assert (caps.resolution_step, caps.preview_variant) == (16, "taef2")
    assert caps.scheduler_swap is False
    assert caps.step_callback is True
    assert caps.compel is False
    assert caps.cfg_rescale is False
    assert caps.loras is True
    assert caps.quantization is True
    assert caps.loras is True
    assert caps.quantization is True
    # reference_edit: image= only, no strength, no squash-resize (2xi.2)
    assert caps.img2img is True
    assert spec.img2img_impl == "reference_edit"
    assert spec_to_public_dict(spec)["capabilities"]["img2imgImpl"] == "reference_edit"
    # flow sampler family, default first, served through the public projection
    assert spec.sampler_family == "flow"
    assert default_sampler_for_base("flux2_klein") == "euler_flowmatch_dynshift"
    assert spec_to_public_dict(spec)["capabilities"]["preview"] == "taef2"


def test_flux2_klein_orders_before_generic_bases():
    # specificity order (module docstring): must precede the sana heuristic
    order = list(BASE_SPECS)
    assert order.index("flux2_klein") < order.index("sana")


def test_flux2_klein_distilled_sizes_lock_cfg_to_one():
    """The official -4b/-9b students are distilled at guidance 1.0 — locked,
    not just defaulted. The *-base-* teacher line stays CFG-free."""
    assert cfg_constraint_for("flux2_klein", "FLUX.2-klein-4B") == 1.0
    assert cfg_constraint_for("flux2_klein", "flux2-klein-9b-fp8") == 1.0
    assert cfg_constraint_for("flux2_klein", "FLUX.2-klein-base-4B") is None
    assert cfg_constraint_for("flux2_klein", "Some Klein Fine-Tune") is None
    msg = cfg_conflict_error("flux2_klein", "FLUX.2-klein-4B", 4.0)
    assert msg is not None and "CFG 1" in msg
    assert cfg_conflict_error("flux2_klein", "FLUX.2-klein-4B", 1.0) is None


def test_flux2_klein_variant_defaults_shape():
    """First match wins, so the unlocked "base" row must precede the locked
    size tokens (an official *-base-4b name contains BOTH)."""
    assert spec_to_public_dict(spec_for("flux2_klein"))["variant_defaults"] == [
        {"substring": "base", "steps": 50, "cfg": 4.0, "cfg_locked": False},
        {"substring": "4b", "steps": 4, "cfg": 1.0, "cfg_locked": True},
        {"substring": "9b", "steps": 4, "cfg": 1.0, "cfg_locked": True},
    ]


# ── img2img mode declaration (diffusers-ui-2xi.2) ─────────────────────────

def test_img2img_impl_agrees_with_capability_flag():
    """One declaration decides both: a base has img2img iff it has an impl row,
    so capabilities._IMG2IMG_IMPLS can be DERIVED from the specs without the
    tables drifting."""
    for base, spec in BASE_SPECS.items():
        assert spec.capabilities.img2img is (spec.img2img_impl is not None), base


def test_img2img_impl_public_projection():
    assert spec_to_public_dict(spec_for("sd-1"))["capabilities"]["img2imgImpl"] == "native"
    assert spec_to_public_dict(spec_for("sana"))["capabilities"]["img2imgImpl"] == "precomputed_timesteps"
    assert spec_to_public_dict(spec_for("flux2_klein"))["capabilities"]["img2imgImpl"] == "reference_edit"
    # no mode => null alongside the False flag
    d = spec_to_public_dict(spec_for("zimage"))["capabilities"]
    assert d["img2img"] is False and d["img2imgImpl"] is None


# ── negative_prompt kwarg legality (diffusers-ui-2xi.3) ───────────────────

def test_negative_prompt_flag_is_klein_only():
    """Flux2KleinPipeline.__call__ has no negative_prompt kwarg — everything
    else accepts it (default True, so older rows never needed edits)."""
    assert spec_for("flux2_klein").capabilities.negative_prompt is False
    for base in BASE_SPECS:
        if base != "flux2_klein":
            assert spec_for(base).capabilities.negative_prompt is True, base


def test_public_dict_exposes_negative_prompt():
    assert spec_to_public_dict(
        spec_for("flux2_klein"))["capabilities"]["negativePrompt"] is False
    assert spec_to_public_dict(
        spec_for("zimage"))["capabilities"]["negativePrompt"] is True


# ── registry rejects unknown bases (HTTP 400 at the API) ──────────────────

def test_registry_rejects_unknown_base(tmp_path):
    from backend.model_registry.registry import ModelRegistry
    reg = ModelRegistry(tmp_path / "models.json")
    with pytest.raises(ValueError, match="bogus"):
        reg.register_new(name="M", base="bogus", source="a/b",
                         source_type="hf_repo_id")


async def test_install_unknown_base_returns_400(client):
    resp = await client.post(
        "/api/v2/models/install?source=a/b",
        json={"name": "M", "base": "bogus-base", "source_type": "hf_repo_id"},
    )
    assert resp.status_code == 400
    assert "bogus-base" in resp.json()["detail"]
