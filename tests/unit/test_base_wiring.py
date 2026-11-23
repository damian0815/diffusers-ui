"""Wiring of the krea2/openmoss bases (beads diffusers-ui-004.1 / -2e7.1):
the bases are legal registry values, quantization values are validated against
the shared set (diffusers-ui-2e7.8), openmoss accepts int8/int4 while krea2's
temporary guard stays until 004.8 lands, and the loader raises a placeholder
error only for the still-unwired base."""
import pytest
from unittest.mock import AsyncMock, MagicMock

from backend.domain import ModelEntry, QueueItem, VALID_QUANTIZATIONS, make_params
from backend.model_registry.loader import PipelineLoader, PipelineLoadError
from backend.model_registry.registry import (
    ModelRegistry,
    ModelMergeError,
    QuantizationNotSupportedError,
)
from backend.pipeline.capabilities import CAPABILITIES
from backend.pipeline.worker import PipelineWorker

NEW_BASES = ["krea2", "openmoss"]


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


# ── quantization validation: shared value set + remaining krea2 guard ──────
# (2e7.8 landed the openmoss loader branch and replaced its guard entry with
# the shared VALID_QUANTIZATIONS check; krea2's guard stays until 004.8.)

@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_register_accepts_quantization_for_openmoss(registry, tmp_path, quant):
    entry = registry.register_new(name="M", base="openmoss", source="a/b",
                                  source_type="hf_repo_id", quantization=quant)
    reloaded = ModelRegistry(tmp_path / "models.json")
    assert reloaded.get(entry.key).quantization == quant


@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_update_quantization_accepts_openmoss(registry, quant):
    entry = registry.register_new(name="M", base="openmoss", source="a/b",
                                  source_type="hf_repo_id")
    got = registry.update_quantization(entry.key, quant)
    assert got.quantization == quant


def test_register_rejects_pending_quantization_krea2(registry):
    with pytest.raises(QuantizationNotSupportedError) as excinfo:
        registry.register_new(name="M", base="krea2", source="a/b",
                              source_type="hf_repo_id", quantization="int8")
    assert "004.8" in str(excinfo.value)


def test_update_quantization_rejects_pending_krea2(registry):
    entry = registry.register_new(name="M", base="krea2", source="a/b",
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


# ── loader placeholder guards (before the loader beads land) ───────────────

def test_loader_placeholder_raises_krea2():
    entry = make_base_entry("x", "krea2")
    with pytest.raises(PipelineLoadError, match="krea2"):
        PipelineLoader().load(entry)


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
async def test_worker_fails_loras_before_load(base):
    worker = _bare_worker()
    entry = make_base_entry("mk", base)
    worker._registry.get.return_value = entry
    item = QueueItem(params=make_params(model_key="mk", lora_keys=["a.safetensors"]))
    oom = await worker._run_batch([item])
    assert oom is False
    worker._loader.load.assert_not_called()
    error = worker._queue.mark_failed.await_args.args[1]
    assert "LoRA" in error and base in error
