"""Wiring of the krea2/openmoss bases (beads diffusers-ui-004.1 / -2e7.1,
generic loader from diffusers-ui-hrp.2): the bases are legal registry values,
quantization values are validated against the shared set plus the BaseSpec
capability row, both bases accept int8/int4 and load through the ONE generic
modern loader."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from backend.domain import ModelEntry, QueueItem, VALID_QUANTIZATIONS, make_params
from backend.model_registry import loader as loader_module
from backend.model_registry.loader import PipelineLoader, PipelineLoadError
from backend.model_registry.registry import (
    ModelRegistry,
    ModelMergeError,
    QuantizationNotSupportedError,
)
from backend.pipeline.capabilities import CAPABILITIES
from backend.pipeline.worker import PipelineWorker

NEW_BASES = ["krea2", "openmoss"]
NON_QUANTIZABLE_BASES = ["sd-1", "sd-2", "sdxl"]


@pytest.fixture
def registry(tmp_path):
    return ModelRegistry(tmp_path / "models.json")


def make_base_entry(key: str, base: str) -> ModelEntry:
    return ModelEntry(key=key, name=f"{base} model", base=base,
                      source="org/repo", source_type="hf_repo_id")


# ── registry round-trip ────────────────────────────────────────────────────

@pytest.mark.parametrize("base", NEW_BASES)
def test_registry_round_trip(registry, base, tmp_path):
    entry = registry.register_new(name="M", base=base, source="a/b",
                                  source_type="hf_repo_id")
    reloaded = ModelRegistry(tmp_path / "models.json")
    got = reloaded.get(entry.key)
    assert got is not None
    assert got.base == base
    assert got.quantization is None


# ── merges reject the new bases (sana-only), naming the offending base ─────

@pytest.mark.parametrize("base", NEW_BASES)
def test_merge_rejects_new_bases(registry, base):
    registry.add(make_base_entry("k1", "sana"))
    registry.add(make_base_entry("k2", base))
    with pytest.raises(ModelMergeError, match=base):
        registry.add_merge("Blend", [("k1", 1.0), ("k2", 1.0)])


# ── quantization validation: shared value set + capability row ─────────────
# (2e7.8 landed the openmoss loader branch and the shared VALID_QUANTIZATIONS
# check; diffusers-ui-hrp.2 replaced the temporary krea2 pending-bead guard with
# a permanent BaseSpec capability.quantization check.)

@pytest.mark.parametrize("base", NEW_BASES)
@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_register_accepts_quantization_for_modern_bases(registry, tmp_path, base, quant):
    entry = registry.register_new(name="M", base=base, source="a/b",
                                  source_type="hf_repo_id", quantization=quant)
    reloaded = ModelRegistry(tmp_path / "models.json")
    assert reloaded.get(entry.key).quantization == quant


@pytest.mark.parametrize("base", NEW_BASES)
@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_update_quantization_accepts_modern_bases(registry, base, quant):
    entry = registry.register_new(name="M", base=base, source="a/b",
                                  source_type="hf_repo_id")
    got = registry.update_quantization(entry.key, quant)
    assert got.quantization == quant


@pytest.mark.parametrize("base", NON_QUANTIZABLE_BASES)
@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_register_rejects_quantization_when_capability_false(registry, base, quant):
    """sd-1/sd-2/sdxl have capabilities.quantization=False → int8/int4 rejected."""
    assert CAPABILITIES[base].quantization is False
    with pytest.raises(QuantizationNotSupportedError):
        registry.register_new(name="M", base=base, source="a/b",
                              source_type="hf_repo_id", quantization=quant)


@pytest.mark.parametrize("base", NON_QUANTIZABLE_BASES)
def test_update_quantization_rejects_when_capability_false(registry, base):
    entry = registry.register_new(name="M", base=base, source="a/b",
                                  source_type="hf_repo_id")
    with pytest.raises(QuantizationNotSupportedError):
        registry.update_quantization(entry.key, "int4")
    assert registry.get(entry.key).quantization is None


@pytest.mark.parametrize("base", sorted(CAPABILITIES))
def test_bogus_quantization_rejected_for_every_base(registry, base):
    """The shared VALID_QUANTIZATIONS gate (owned by 2e7.8, reused by 004.8):
    a typo like 'fp8' must never register — it would silently load unquantized."""
    assert "fp8" not in VALID_QUANTIZATIONS
    with pytest.raises(QuantizationNotSupportedError, match="fp8"):
        registry.register_new(name="M", base=base, source="a/b",
                              source_type="hf_repo_id", quantization="fp8")


@pytest.mark.parametrize("base", sorted(CAPABILITIES))
def test_bogus_quantization_rejected_on_update(registry, base):
    entry = registry.register_new(name="M", base=base, source="a/b",
                                  source_type="hf_repo_id")
    with pytest.raises(QuantizationNotSupportedError, match="fp8"):
        registry.update_quantization(entry.key, "fp8")
    assert registry.get(entry.key).quantization is None


@pytest.mark.parametrize("base", NEW_BASES)
def test_update_quantization_nonexistent_raises(registry, base):
    from backend.model_registry.registry import ModelNotFoundError
    with pytest.raises(ModelNotFoundError):
        registry.update_quantization("missing", "int8")


# ── loader dispatch: both modern bases route to the generic loader ─────────

@pytest.mark.parametrize("base", NEW_BASES)
def test_loader_dispatches_modern_bases(base, monkeypatch):
    """krea2 and openmoss both go through _load_modern_pipeline (no per-base
    function, no placeholder error)."""
    seen = {}

    def fake(entry, spec):
        seen["base"] = entry.base
        seen["spec_id"] = spec.id
        return MagicMock()

    monkeypatch.setattr(loader_module, "_load_modern_pipeline", fake)
    entry = make_base_entry("x", base)
    pipe = PipelineLoader().load(entry)
    assert pipe is not None
    assert seen == {"base": base, "spec_id": base}


# ── worker capability guard fails img2img/LoRA requests BEFORE loading ─────

def _bare_worker():
    worker = PipelineWorker(
        queue=MagicMock(),
        registry=MagicMock(),
        loader=MagicMock(),
        broadcaster=MagicMock(),
        session_factory=None,
        default_board_id=None,
    )
    worker._queue.mark_failed = AsyncMock()
    worker._broadcaster.broadcast_event = AsyncMock()
    return worker


@pytest.mark.parametrize("base", NEW_BASES)
async def test_worker_fails_img2img_before_load(base):
    worker = _bare_worker()
    entry = make_base_entry("mk", base)
    worker._registry.get.return_value = entry
    item = QueueItem(params=make_params(model_key="mk", init_image="src.png"))
    oom = await worker._run_batch([item])
    assert oom is False
    worker._loader.load.assert_not_called()
    error = worker._queue.mark_failed.await_args.args[1]
    assert "img2img" in error and base in error


@pytest.mark.parametrize("base", NEW_BASES)
async def test_worker_accepts_loras_after_the_gate(base):
    """diffusers-ui-pg6 flipped loras=True on the modern bases: a LoRA request
    must PASS the capability gate (pipeline load proceeds). The injection
    route itself is contract-tested in tests/integration/test_modern_bases.py.
    If a future caps regression re-enables the fail-fast, this fails."""
    worker = _bare_worker()
    worker._queue.mark_processing = AsyncMock()
    entry = make_base_entry("mk", base)
    worker._registry.get.return_value = entry
    item = QueueItem(params=make_params(
        model_key="mk", lora_keys=["a.safetensors"], lora_strengths=[1.0]))
    await worker._run_batch([item])
    worker._loader.load.assert_called_once()
    fail_errors = [c.args[1] for c in worker._queue.mark_failed.await_args_list]
    assert not any("LoRA" in e for e in fail_errors), fail_errors
