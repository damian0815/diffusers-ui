"""Unit tests for the MLX-affine pre-quantized load path (diffusers-ui-r5y).

No GPU, no downloads: a fake repo directory holds real safetensors shards (one
U32-packed affine triple + plain tensors) while every diffusers/transformers
class lookup is stubbed, so these tests cover what this app owns — *when* the
loader detours around ``from_pretrained`` and *what it does* with each
component. The format arithmetic itself is covered in test_mlx_affine.py.

The fixture repo reproduces mzbac/Z-Image-Turbo-8bit's three pathologies:
transformers-style shard names with no diffusers index, an affine root
``quantization.json``, and a ``model_index.json`` whose ``_class_name`` lies.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from safetensors.torch import save_file
import torch
import transformers
from diffusers import DiffusionPipeline

from backend.config import settings
from backend.domain import ModelEntry
from backend.model_registry import loader as loader_module
from backend.model_registry.bases import spec_for
from backend.model_registry.mlx_affine import dequant_affine, unpack_u32_to_uint8

TE_SOURCE = spec_for("zimage").prequant_affine.te_fallback


# ── fakes for the components the real loader would build ───────────────────

class _FakeDiT(torch.nn.Module):
    """``to_k`` is the affine-quantized Linear (out=8, in=64); ``norm``/``bias`` are plain."""

    def __init__(self):
        super().__init__()
        self.to_k = torch.nn.Linear(64, 8)
        self.norm = torch.nn.Parameter(torch.empty(64))

    @classmethod
    def load_config(cls, directory):
        return {"_class_name": "ZImageTransformer2DModel", "dir": str(directory)}

    @classmethod
    def from_config(cls, config):
        return cls()


class _FakePipeline:
    """Accepts the component kwargs the way a Pipeline subclass does."""

    def __init__(self, **components):
        self.__dict__.update(components)
        self.to = MagicMock(return_value=None)


def _fake_component(kind):
    cls = type(f"_Fake_{kind}", (), {"kind": kind})

    @classmethod
    def from_pretrained(inner_cls, directory, **kwargs):
        return SimpleNamespace(kind=kind, args=(str(directory),), kwargs=kwargs,
                               config={"class_name": kind}, to=MagicMock())

    cls.from_pretrained = from_pretrained
    return cls


_CLASSES = {
    "ZImageTransformer2DModel": _FakeDiT,
    "ZImagePipeline": _FakePipeline,
    "AutoencoderKL": _fake_component("vae"),
    "FlowMatchEulerDiscreteScheduler": _fake_component("scheduler"),
}


@pytest.fixture
def stubs(monkeypatch):
    """Stub class/component resolution and record every call it receives."""
    calls = {"from_pretrained": 0, "classes": [], "auto_model": {}, "quantize": []}

    def fake_pipeline_from_pretrained(source, **kwargs):
        calls["from_pretrained"] += 1
        return SimpleNamespace(scheduler=None, vae=SimpleNamespace(),
                               to=MagicMock(return_value=None))

    def fake_resolve_class(class_name):
        calls["classes"].append(class_name)
        if class_name not in _CLASSES:
            raise AssertionError(f"unexpected class lookup: {class_name!r}")
        return _CLASSES[class_name]

    def record_auto_model(source, **kwargs):
        calls["auto_model"] = {"source": source, **kwargs}
        return SimpleNamespace(kind="text_encoder", config={}, to=MagicMock())

    def record_quantize(module, config, **kwargs):
        calls["quantize"].append((module, config))

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained",
                        staticmethod(fake_pipeline_from_pretrained))
    monkeypatch.setattr(loader_module, "_resolve_diffusers_class", fake_resolve_class)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained",
                        staticmethod(record_auto_model))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        staticmethod(lambda source, **kw: SimpleNamespace(kind="tokenizer")))
    monkeypatch.setattr("torchao.quantization.quantize_", record_quantize)
    monkeypatch.setattr(settings, "device", "cuda")
    return calls


# ── the fake pre-quantized repo ────────────────────────────────────────────

@pytest.fixture
def affine_repo(tmp_path):
    """Write a local snapshot in the mzbac layout; return ``(path, expected
    dense to_k)`` so a test can assert the values that reached the module."""
    root = tmp_path / "Z-Image-Turbo-8bit"
    for sub in ("transformer", "vae", "scheduler", "tokenizer"):
        (root / sub).mkdir(parents=True)

    torch.manual_seed(7)
    q = (torch.rand(8, 64) * 255).to(torch.uint8)
    scales = torch.rand(8, 2) + 0.5
    biases = torch.randn(8, 2) * 0.1 - 0.5
    words = q.reshape(8, 16, 4).to(torch.int64)
    packed = (words[..., 0] | (words[..., 1] << 8)
              | (words[..., 2] << 16) | (words[..., 3] << 24)).to(torch.int32)
    # transformers-style shard names, deliberately NO diffusion_pytorch_model.*
    save_file({"to_k.weight": packed,
               "to_k.scales": scales,
               "to_k.biases": biases,
               "to_k.bias": torch.zeros(8),
               "norm": torch.ones(64)},
              str(root / "transformer" / "model-00001-of-00002.safetensors"))

    (root / "transformer" / "config.json").write_text(
        json.dumps({"_class_name": "ZImageTransformer2DModel", "dim": 64}))
    (root / "vae" / "config.json").write_text(json.dumps({"_class_name": "AutoencoderKL"}))
    (root / "scheduler" / "scheduler_config.json").write_text(
        json.dumps({"_class_name": "FlowMatchEulerDiscreteScheduler"}))
    (root / "quantization.json").write_text(json.dumps(
        {"bits": 8, "group_size": 32,
         "layers": [{"name": "to_k", "mode": "affine", "bits": 8}]}))
    # the lie that makes DiffusionPipeline dispatch unusable for this family
    (root / "model_index.json").write_text(json.dumps(
        {"_class_name": "QwenImagePipeline", "_diffusers_version": "0.36.0.dev0"}))

    expected = dequant_affine(
        unpack_u32_to_uint8(packed), scales, biases, out_dtype=torch.bfloat16)
    return root, expected


def local_entry(**overrides) -> ModelEntry:
    defaults = dict(key="prequant-1", name="Z-Image-Turbo-8bit", base="zimage",
                    source="unused", source_type="local_path")
    return ModelEntry(**{**defaults, **overrides})


# ── routing ────────────────────────────────────────────────────────────────

def test_affine_repo_bypasses_from_pretrained(stubs, affine_repo):
    root, expected = affine_repo
    pipe = loader_module.PipelineLoader().load(local_entry(source=str(root)))

    assert stubs["from_pretrained"] == 0
    assert isinstance(pipe.transformer, _FakeDiT)
    assert torch.equal(pipe.transformer.to_k.weight, expected)
    # the plain F32 tensors in the shard are cast to the spec dtype as well
    assert pipe.transformer.norm.dtype == torch.bfloat16
    # the lying model_index.json is never consulted — the class comes from the spec
    assert stubs["classes"] == ["ZImageTransformer2DModel", "AutoencoderKL",
                                "FlowMatchEulerDiscreteScheduler", "ZImagePipeline"]
    assert pipe.vae.kwargs["subfolder"] == "vae"
    assert pipe.vae.kwargs["dtype"] is torch.bfloat16
    pipe.to.assert_called_once_with(device="cuda")


def test_text_encoder_comes_from_the_fallback_repo(stubs, affine_repo):
    root, _ = affine_repo
    loader_module.PipelineLoader().load(local_entry(source=str(root)))

    assert stubs["auto_model"]["source"] == TE_SOURCE
    assert stubs["auto_model"]["subfolder"] == "text_encoder"
    assert stubs["auto_model"]["dtype"] is torch.bfloat16
    assert "quantization_config" not in stubs["auto_model"]   # unquantized request


def test_int4_is_refused_before_any_download(stubs, affine_repo):
    root, _ = affine_repo
    with pytest.raises(loader_module.PipelineLoadError, match="int4 via"):
        loader_module._load_modern_pipeline(
            local_entry(source=str(root), quantization="int4"), spec_for("zimage"))
    assert stubs["auto_model"] == {}
    assert stubs["classes"] == []


def test_other_bases_are_never_probed(stubs, monkeypatch):
    """No quantization.json lookup for krea2/openmoss/sana: the probe is gated on
    the spec row, so an HF load pays no extra round trip."""
    def explode(entry):
        raise AssertionError("probe must not run for a base with no prequant_affine row")

    monkeypatch.setattr(loader_module, "_detect_mlx_affine", explode)
    loader_module._load_modern_pipeline(
        ModelEntry(key="k", name="k", base="krea2", source="org/repo",
                   source_type="hf_repo_id"),
        spec_for("krea2"))
    assert stubs["from_pretrained"] == 1


# ── the affine dead end on a base without a recipe ─────────────────────────

def test_missing_diffusers_weights_names_the_format(stubs, monkeypatch):
    """The exact failure this all started from: diffusers falls back to
    ``diffusion_pytorch_model.bin`` and the user sees a meaningless filename."""
    def boom(source, **kwargs):
        raise OSError(
            "Error no file named diffusion_pytorch_model.bin found in directory "
            "/root/.cache/huggingface/hub/…/transformer.")

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained", staticmethod(boom))
    with pytest.raises(loader_module.PipelineLoadError) as excinfo:
        loader_module._load_modern_pipeline(
            ModelEntry(key="k", name="8bit", base="krea2", source="org/repo-8bit",
                       source_type="hf_repo_id"),
            spec_for("krea2"))
    assert "MLX-affine" in str(excinfo.value)


def test_unrelated_load_failure_stays_plain(stubs, monkeypatch):
    def boom(source, **kwargs):
        raise OSError("401 Client Error. Cannot access gated repo.")

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained", staticmethod(boom))
    with pytest.raises(loader_module.PipelineLoadError) as excinfo:
        loader_module._load_modern_pipeline(
            ModelEntry(key="k", name="gated", base="krea2", source="org/repo",
                       source_type="hf_repo_id"),
            spec_for("krea2"))
    assert "MLX-affine" not in str(excinfo.value)
    # the base's own license hint still lands
    assert "Krea Community License" in str(excinfo.value)


# ── quantization of the dequantized module ────────────────────────────────

def test_int8_quantizes_the_transformer_after_dequant(stubs, affine_repo):
    from torchao.quantization import Int8WeightOnlyConfig

    root, _ = affine_repo
    loader_module.PipelineLoader().load(
        local_entry(source=str(root), quantization="int8"))

    assert len(stubs["quantize"]) == 1
    module, config = stubs["quantize"][0]
    assert isinstance(module, _FakeDiT)
    assert isinstance(config, Int8WeightOnlyConfig)
    # and the fallback text encoder gets the transformers-native torchao config
    te_cfg = stubs["auto_model"]["quantization_config"]
    assert isinstance(te_cfg, transformers.utils.quantization_config.TorchAoConfig)
    assert isinstance(te_cfg.quant_type, Int8WeightOnlyConfig)


def test_int8_still_requires_cuda(stubs, affine_repo, monkeypatch):
    root, _ = affine_repo
    monkeypatch.setattr(settings, "device", "mps")
    with pytest.raises(loader_module.PipelineLoadError, match="requires a CUDA"):
        loader_module._load_modern_pipeline(
            local_entry(source=str(root), quantization="int8"), spec_for("zimage"))
    assert stubs["quantize"] == []


# ── detection ──────────────────────────────────────────────────────────────

def test_detect_per_layer_mode(affine_repo):
    root, _ = affine_repo
    assert loader_module._detect_mlx_affine(local_entry(source=str(root))) is True


def test_detect_top_level_mode(tmp_path):
    root = tmp_path / "repo"
    (root / "transformer").mkdir(parents=True)
    (root / "quantization.json").write_text(json.dumps({"mode": "affine", "bits": 8}))
    assert loader_module._detect_mlx_affine(local_entry(source=str(root))) is True


def test_detect_other_mode_is_not_affine(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "quantization.json").write_text(json.dumps(
        {"bits": 8, "layers": [{"name": "to_k", "mode": "float8_e4m3fn"}]}))
    assert loader_module._detect_mlx_affine(local_entry(source=str(root))) is False


def test_detect_without_manifest(tmp_path):
    (tmp_path / "transformer").mkdir()
    assert loader_module._detect_mlx_affine(local_entry(source=str(tmp_path))) is False


def test_detect_broken_manifest(tmp_path):
    (tmp_path / "quantization.json").write_text("{not json")
    assert loader_module._detect_mlx_affine(local_entry(source=str(tmp_path))) is False


def test_detect_hub_manifest(monkeypatch, tmp_path):
    """A Hub repo id is probed by downloading only the small root manifest; any
    hub failure means "not this format", so the normal path still runs."""
    manifest = tmp_path / "quantization.json"
    manifest.write_text(json.dumps({"mode": "affine"}))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kw: str(manifest))
    assert loader_module._detect_mlx_affine(
        local_entry(source="someone/8bit", source_type="hf_repo_id")) is True

    def boom(**kw):
        raise OSError("gated repo")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", boom)
    assert loader_module._detect_mlx_affine(
        local_entry(source="someone/8bit", source_type="hf_repo_id")) is False


def test_hub_snapshot_skips_the_unusable_text_encoder(stubs, affine_repo, monkeypatch):
    """Only the ``hf_repo_id`` branch hits the network; the repo's own
    text_encoder/ is affine and gets loaded from the fallback repo instead."""
    root, _ = affine_repo
    seen = {}

    def fake_snapshot(repo_id, **kwargs):
        seen["repo"] = repo_id
        seen.update(kwargs)
        return str(root)

    monkeypatch.setattr("huggingface_hub.hf_hub_download",
                        lambda **kw: str(root / "quantization.json"))
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)

    loader_module._load_modern_pipeline(
        ModelEntry(key="hub", name="8bit", base="zimage",
                   source="mzbac/Z-Image-Turbo-8bit", source_type="hf_repo_id",
                   hf_api_key="hf_secret"),
        spec_for("zimage"))

    assert seen["repo"] == "mzbac/Z-Image-Turbo-8bit"
    assert seen["ignore_patterns"] == ["text_encoder/*"]
    assert seen["token"] == "hf_secret"
    assert stubs["from_pretrained"] == 0


def test_strict_load_rejects_mismatched_shards(stubs, affine_repo):
    """An affine repo whose keys do not match its own config must fail loudly —
    silently loading half a transformer renders garbage."""
    root, _ = affine_repo
    other = root.parent / "other"
    (other / "transformer").mkdir(parents=True)
    (other / "quantization.json").write_text(json.dumps({"mode": "affine"}))
    (other / "transformer" / "config.json").write_text(
        json.dumps({"_class_name": "ZImageTransformer2DModel"}))
    save_file({"not_in_config": torch.ones(2)},
              str(other / "transformer" / "model-00001-of-00002.safetensors"))

    with pytest.raises(loader_module.PipelineLoadError, match="Failed to load model"):
        loader_module.PipelineLoader().load(local_entry(key="other", source=str(other)))
