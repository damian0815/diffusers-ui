"""Unit tests for composed models (diffusers-ui-dox): transformer-override
validation at creation time + the in-memory weight swap at load time.

Follows tests/unit/test_model_merge.py: tiny fake transformer module on CPU +
real safetensors fixtures, no GPU and no real diffusers pipelines.
"""
import pytest
import torch
from pathlib import Path
from types import SimpleNamespace

from backend.domain import ModelEntry
from backend.model_registry.loader import (
    PipelineLoader,
    PipelineLoadError,
    _apply_transformer_override,
    validate_transformer_override,
)
from backend.model_registry.registry import ModelMergeError, ModelRegistry
from tests.conftest import make_fake_sana_dir


def make_local_entry(key: str, name: str, path: Path, **extra) -> ModelEntry:
    return ModelEntry(key=key, name=name, base="sana",
                      source=str(path), source_type="local_path", **extra)


def make_override_file(path: Path, keys: list[str], dtype=torch.float32,
                       prefix: str = "", shape=(2, 4)) -> Path:
    """Write a standalone .safetensors mimicking a training output."""
    from safetensors.torch import save_file
    save_file({f"{prefix}{k}": torch.randn(*shape, dtype=dtype) for k in keys},
              str(path))
    return path


class TinyTransformer(torch.nn.Module):
    """Real module whose state dict matches make_fake_sana_dir tensors (2×4,
    keys without dots so they can be plain attributes)."""

    def __init__(self, keys=("a", "b"), dtype=torch.bfloat16):
        super().__init__()
        for k in keys:
            setattr(self, k, torch.nn.Parameter(torch.zeros(2, 4, dtype=dtype)))


# ---------------------------------------------------------------------------
# validate_transformer_override (creation-time architecture check)
# ---------------------------------------------------------------------------

def test_validate_transformer_override_accepts_bare_keys(tmp_path):
    base = make_local_entry("k1", "Base", make_fake_sana_dir(tmp_path, "base", ["a", "b"]))
    sd = make_override_file(tmp_path / "trained.safetensors", ["a", "b"])
    validate_transformer_override(base, str(sd))  # must not raise


def test_validate_transformer_override_accepts_pipeline_prefixed_keys(tmp_path):
    base = make_local_entry("k1", "Base", make_fake_sana_dir(tmp_path, "base", ["a", "b"]))
    sd = make_override_file(tmp_path / "full.safetensors", ["a", "b"], prefix="transformer.")
    validate_transformer_override(base, str(sd))


def test_validate_transformer_override_rejects_missing_file(tmp_path):
    base = make_local_entry("k1", "Base", make_fake_sana_dir(tmp_path, "base", ["a"]))
    with pytest.raises(ModelMergeError, match="not found"):
        validate_transformer_override(base, str(tmp_path / "ghost.safetensors"))


def test_validate_transformer_override_rejects_wrong_extension(tmp_path):
    base = make_local_entry("k1", "Base", make_fake_sana_dir(tmp_path, "base", ["a"]))
    ckpt = tmp_path / "trained.pt"
    ckpt.write_bytes(b"not a safetensors file")
    with pytest.raises(ModelMergeError, match=r"\.safetensors"):
        validate_transformer_override(base, str(ckpt))


def test_validate_transformer_override_rejects_key_mismatch(tmp_path):
    base = make_local_entry("k1", "Base", make_fake_sana_dir(tmp_path, "base", ["a", "b"]))
    sd = make_override_file(tmp_path / "wrong.safetensors", ["a", "b", "c"])
    with pytest.raises(ModelMergeError, match="does not match"):
        validate_transformer_override(base, str(sd))


def test_validate_transformer_override_accepts_sharded_base(tmp_path):
    """Key set is the UNION across the base's transformer shards."""
    from safetensors.torch import save_file
    tdir = tmp_path / "base" / "transformer"
    tdir.mkdir(parents=True)
    save_file({"a": torch.randn(2, 4)}, str(tdir / "diffusion_pytorch_model-00001-of-00002.safetensors"))
    save_file({"b": torch.randn(2, 4)}, str(tdir / "diffusion_pytorch_model-00002-of-00002.safetensors"))
    base = make_local_entry("k1", "Base", tmp_path / "base")
    sd = make_override_file(tmp_path / "trained.safetensors", ["a", "b"])
    validate_transformer_override(base, str(sd))


# ---------------------------------------------------------------------------
# _apply_transformer_override (load-time weight swap)
# ---------------------------------------------------------------------------

def test_apply_transformer_override_happy_path(tmp_path):
    entry = make_local_entry("c1", "Composed", tmp_path / "base",
                             transformer_override=str(
                                 make_override_file(tmp_path / "trained.safetensors", ["a", "b"])))
    model = TinyTransformer()
    _apply_transformer_override(SimpleNamespace(transformer=model), entry)

    from safetensors.torch import load_file
    sd = load_file(entry.transformer_override)
    # copy_ casts the fp32 file into the bf16 module — compare in module dtype.
    assert torch.allclose(model.a, sd["a"].to(model.a.dtype))
    assert torch.allclose(model.b, sd["b"].to(model.a.dtype))
    assert model.a.dtype == torch.bfloat16


def test_apply_transformer_override_strips_pipeline_prefix(tmp_path):
    entry = make_local_entry("c1", "Composed", tmp_path / "base",
                             transformer_override=str(
                                 make_override_file(tmp_path / "full.safetensors", ["a", "b"],
                                                    prefix="transformer.")))
    model = TinyTransformer()
    _apply_transformer_override(SimpleNamespace(transformer=model), entry)

    from safetensors.torch import load_file
    sd = load_file(entry.transformer_override)
    assert torch.allclose(model.a, sd["transformer.a"].to(model.a.dtype))


def test_apply_transformer_override_key_mismatch_message(tmp_path):
    entry = make_local_entry("c1", "Composed", tmp_path / "base",
                             transformer_override=str(
                                 make_override_file(tmp_path / "wrong.safetensors", ["a", "b", "extra"])))
    model = TinyTransformer()
    with pytest.raises(PipelineLoadError) as excinfo:
        _apply_transformer_override(SimpleNamespace(transformer=model), entry)
    msg = str(excinfo.value)
    # Names the model, the file, and the key-set delta (counts + preview).
    assert "Composed" in msg
    assert "wrong.safetensors" in msg
    assert "1 unexpected key(s) [extra]" in msg
    assert "missing key" not in msg


def test_apply_transformer_override_missing_key_message(tmp_path):
    entry = make_local_entry("c1", "Composed", tmp_path / "base",
                             transformer_override=str(
                                 make_override_file(tmp_path / "partial.safetensors", ["a"])))
    with pytest.raises(PipelineLoadError, match="1 missing key\\(s\\)"):
        _apply_transformer_override(SimpleNamespace(transformer=TinyTransformer()), entry)


def test_apply_transformer_override_shape_mismatch_message(tmp_path):
    """Same keys, wrong shapes: the loader's own error text is surfaced."""
    entry = make_local_entry("c1", "Composed", tmp_path / "base",
                             transformer_override=str(
                                 make_override_file(tmp_path / "shaped.safetensors", ["a", "b"],
                                                    shape=(4, 2))))
    with pytest.raises(PipelineLoadError, match="failed to load from") as excinfo:
        _apply_transformer_override(SimpleNamespace(transformer=TinyTransformer()), entry)
    assert "shaped.safetensors" in str(excinfo.value)


# ---------------------------------------------------------------------------
# PipelineLoader.load() wiring
# ---------------------------------------------------------------------------

def test_loader_load_applies_override_for_sana_base(tmp_path, monkeypatch):
    trained = make_override_file(tmp_path / "trained.safetensors", ["a", "b"])
    entry = ModelEntry(key="c1", name="Composed", base="sana",
                       source="org/sana", source_type="hf_repo_id",
                       transformer_override=str(trained))
    fake_pipeline = SimpleNamespace(transformer=TinyTransformer())
    monkeypatch.setattr(
        "backend.model_registry.loader._load_sana_pipeline",
        lambda e: fake_pipeline,
    )

    loader = PipelineLoader(ModelRegistry(tmp_path / "models.json"))
    pipeline = loader.load(entry)

    assert pipeline is fake_pipeline
    assert loader.loaded_key == "c1"
    from safetensors.torch import load_file
    assert torch.allclose(pipeline.transformer.a,
                          load_file(str(trained))["a"].to(pipeline.transformer.a.dtype))


def test_loader_load_without_override_leaves_weights_untouched(tmp_path, monkeypatch):
    entry = ModelEntry(key="k1", name="Plain", base="sana",
                       source="org/sana", source_type="hf_repo_id")
    model = TinyTransformer()
    before = model.a.detach().clone()
    monkeypatch.setattr(
        "backend.model_registry.loader._load_sana_pipeline",
        lambda e: SimpleNamespace(transformer=model),
    )
    loader = PipelineLoader(ModelRegistry(tmp_path / "models.json"))
    loader.load(entry)
    assert torch.equal(model.a.detach(), before)
