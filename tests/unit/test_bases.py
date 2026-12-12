"""Unit tests for the single BaseSpec registry (backend/model_registry/bases.py).

These prove the declarative registry is internally consistent, JSON-serializable
for the API, and that the domain/scanner/capabilities all read from it.
"""
import json

import pytest

from backend.model_registry.bases import (
    BASE_SPECS,
    BaseSpec,
    all_base_specs,
    spec_for,
    spec_to_public_dict,
)
from backend.pipeline.capabilities import CAPABILITIES, capabilities_for

EXISTING_BASES = ["sd-1", "sd-2", "sdxl", "sana", "krea2", "openmoss"]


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
                "compel", "cfgRescale", "img2img", "loras", "merges", "quantization",
                "trainedNull"):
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
    assert d["variant_defaults"] == [{"substring": "turbo", "steps": 8, "cfg": 0.0}]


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
    # img2img remains unsupported on all modern bases
    for base in ("krea2", "openmoss", "zimage"):
        assert spec_for(base).capabilities.img2img is False, base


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
