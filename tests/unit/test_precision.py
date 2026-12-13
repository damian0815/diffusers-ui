"""Unit tests for backend/model_registry/precision.py (diffusers-ui-qt8).

Fake snapshot directories on tmp_path — no downloads, no GPU. The important
cases are the two the loader needs to get right: a repo that arrives already
quantized (control locked, contradicting request refused) and a repo whose
precision cannot be read (nothing asserted, select stays editable).
"""
import json
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from backend.domain import ModelEntry
from backend.model_registry.loader import PipelineLoader, PipelineLoadError
from backend.model_registry.precision import (
    Precision,
    detect_precision,
    quant_request_conflict,
)


def make_repo(tmp_path, transformer_cfg=None, text_encoder_cfg=None,
              transformer_dtype=torch.bfloat16, text_encoder_dtype=torch.bfloat16):
    """A minimal pipeline dir: component subfolders with config.json + one
    dense safetensors each (what _storage_label reads)."""
    root = tmp_path / "repo"
    for sub, cfg, dtype in (("transformer", transformer_cfg, transformer_dtype),
                            ("text_encoder", text_encoder_cfg, text_encoder_dtype)):
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(
            cfg if cfg is not None else {"_class_name": "Whatever"}))
        save_file({"proj.weight": torch.zeros(4, 8, dtype=dtype)},
                  str(d / "diffusion_pytorch_model.safetensors"))
    (root / "model_index.json").write_text(json.dumps({"_class_name": "X"}))
    return root


def torchao_cfg(bits="Int8"):
    return {"_class_name": "Whatever", "quantization_config": {
        "quant_method": "torchao",
        "modules_to_not_convert": None,
        "quant_type": {"default": {"_type": f"{bits}WeightOnlyConfig",
                                   "_version": 2, "_data": {"granularity": None}}},
    }}


def bnb_cfg():
    return {"_class_name": "Whatever", "quantization_config": {
        "quant_method": "bitsandbytes", "load_in_4bit": True,
        "quant_kwargs": {"bnb_4bit_quant_type": "nf4"},
    }}


# ── detection ──────────────────────────────────────────────────────────────

def test_dense_bf16_is_reported_but_not_locked(tmp_path):
    root = make_repo(tmp_path)
    p = detect_precision(str(root), "local_path")
    assert p is not None and p.quantized is False
    assert p.label == "BF16"                      # both components agree
    assert p.method is None
    assert p.components == {"transformer": "BF16", "text_encoder": "BF16"}


def test_fp16_and_fp32_storage(tmp_path):
    root = make_repo(tmp_path, transformer_dtype=torch.float16, text_encoder_dtype=torch.float16)
    assert detect_precision(str(root), "local_path").label == "FP16"

    root2 = tmp_path / "r2"
    (root2 / "unet").mkdir(parents=True)
    (root2 / "unet" / "config.json").write_text("{}")
    save_file({"conv.weight": torch.zeros(2, 2)}, str(root2 / "unet" / "diffusion_pytorch_model.safetensors"))
    assert detect_precision(str(root2), "local_path").label == "FP32"


def test_torchao_int8_locks(tmp_path):
    root = make_repo(tmp_path, transformer_cfg=torchao_cfg(), text_encoder_cfg=torchao_cfg())
    p = detect_precision(str(root), "local_path")
    assert p.quantized is True
    assert p.label == "INT8 (torchao)"
    assert p.method == "torchao"
    assert p.to_dict() == {"precision": "INT8 (torchao)", "precision_locked": True,
                           "precision_components": {"transformer": "INT8 (torchao)",
                                                    "text_encoder": "INT8 (torchao)"}}


def test_torchao_int4_label(tmp_path):
    root = make_repo(tmp_path, transformer_cfg=torchao_cfg("Int4"))
    p = detect_precision(str(root), "local_path")
    assert p.label == "transformer INT4 (torchao) · text_encoder BF16"
    assert p.bits == ("INT4",)


def test_bnb_int4_label(tmp_path):
    root = make_repo(tmp_path, transformer_cfg=bnb_cfg(), text_encoder_cfg=bnb_cfg())
    p = detect_precision(str(root), "local_path")
    assert (p.quantized, p.label, p.method) == (True, "INT4 (bitsandbytes)", "bitsandbytes")


def test_mixed_precision_keeps_both_names(tmp_path):
    root = make_repo(tmp_path, transformer_cfg=torchao_cfg())
    p = detect_precision(str(root), "local_path")
    assert p.quantized is True
    assert p.label == "transformer INT8 (torchao) · text_encoder BF16"
    assert p.components == {"transformer": "INT8 (torchao)", "text_encoder": "BF16"}
    assert p.bits == ("INT8",)


def test_unknown_quantizer_is_still_locked(tmp_path):
    root = make_repo(tmp_path, transformer_cfg={"quantization_config": {"quant_method": "gguf"}})
    p = detect_precision(str(root), "local_path")
    assert p.quantized is True and "gguf" in p.label


def test_vae_is_never_probed(tmp_path):
    root = make_repo(tmp_path, transformer_cfg=torchao_cfg())
    vae = root / "vae"
    vae.mkdir()
    (vae / "config.json").write_text(json.dumps(bnb_cfg()))
    save_file({"conv.weight": torch.zeros(2, 2)}, str(vae / "diffusion_pytorch_model.safetensors"))
    assert "vae" not in detect_precision(str(root), "local_path").components


def test_mlx_affine_is_informative_not_locked(tmp_path):
    """The mzbac layout: U32-packed .weight + .scales/.biases. Reported as
    INT8 (MLX-affine) so the chip is truthful, but NOT locked — this app's
    loader dequantizes those and can still deliver bf16 or torchao int8."""
    root = tmp_path / "affine"
    (root / "transformer").mkdir(parents=True)
    q = (torch.rand(8, 64) * 255).to(torch.uint8)
    words = q.reshape(8, 16, 4).to(torch.int64)
    packed = (words[..., 0] | (words[..., 1] << 8)
              | (words[..., 2] << 16) | (words[..., 3] << 24)).to(torch.int32)
    save_file({"layers.0.attention.to_k.weight": packed,
               "layers.0.attention.to_k.scales": torch.rand(8, 2),
               "layers.0.attention.to_k.biases": torch.rand(8, 2)},
              str(root / "transformer" / "model-00001-of-00002.safetensors"))
    (root / "transformer" / "config.json").write_text(json.dumps({"_class_name": "X"}))

    p = detect_precision(str(root), "local_path")
    assert p.label == "INT8 (MLX-affine)" and p.quantized is False and p.bits == ()
    assert quant_request_conflict("int8", p) is None
    assert quant_request_conflict("int4", p) is None


def test_nothing_on_disk_reports_nothing(tmp_path):
    missing = tmp_path / "nowhere"
    assert detect_precision(str(missing), "local_path") is None

    empty = tmp_path / "empty"
    empty.mkdir()
    assert detect_precision(str(empty), "local_path") is None


def test_broken_config_falls_back_to_weight_dtype(tmp_path):
    root = tmp_path / "broken"
    (root / "transformer").mkdir(parents=True)
    (root / "transformer" / "config.json").write_text("{not json")
    save_file({"proj.weight": torch.zeros(4, 8, dtype=torch.float16)},
              str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    p = detect_precision(str(root), "local_path")
    assert (p.label, p.quantized) == ("FP16", False)


def test_hf_repo_id_never_hits_the_network(monkeypatch):
    """An id that is not in the cache reports nothing rather than downloading."""
    import huggingface_hub

    def boom(*a, **kw):
        raise AssertionError("precision detection must be disk-only")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    assert detect_precision("org/not-cached", "hf_repo_id") is None


# ── the loader/API guard ───────────────────────────────────────────────────

INT8 = Precision(label="INT8 (torchao)", quantized=True,
                 components={"transformer": "INT8 (torchao)"}, method="torchao",
                 bits=("INT8",))
DENSE = Precision(label="BF16", quantized=False, components={"transformer": "BF16"})


def test_conflict_matrix():
    assert quant_request_conflict(None, INT8) is None
    assert quant_request_conflict("int8", INT8) is None      # matches disk: no-op
    assert quant_request_conflict("int4", INT8) is not None
    assert "already INT8 (torchao)" in quant_request_conflict("int4", INT8)
    assert "Set Quantization to none" in quant_request_conflict("int4", INT8)
    assert quant_request_conflict("int8", DENSE) is None     # dense: free choice
    assert quant_request_conflict("int8", None) is None      # unknown: say nothing
    # an unknown quantizer width blocks every request: there is nothing to match
    gguf = Precision(label="quantized (gguf)", quantized=True,
                     components={"transformer": "quantized (gguf)"}, method="gguf")
    assert quant_request_conflict("int8", gguf) is not None


def test_loader_refuses_before_from_pretrained(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from diffusers import DiffusionPipeline

    def never(source, **kwargs):
        raise AssertionError("a refused load must not reach from_pretrained")

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained", staticmethod(never))
    root = make_repo(tmp_path, transformer_cfg=torchao_cfg())
    entry = ModelEntry(key="k", name="pre-quantized", base="zimage", source=str(root),
                       source_type="local_path", quantization="int4")
    with pytest.raises(PipelineLoadError, match="cannot be applied"):
        PipelineLoader().load(entry)


def test_loader_allows_the_matching_request(tmp_path, monkeypatch):
    """int8 on an int8 repo is a no-op diffusers ignores — allowed through, so
    entries created before detection existed still load."""
    from unittest.mock import MagicMock

    from diffusers import DiffusionPipeline

    from backend.config import settings

    seen = {}

    def fake(source, **kwargs):
        seen["kwargs"] = kwargs
        return SimpleNamespace(scheduler=None, vae=SimpleNamespace(enable_tiling=MagicMock()),
                               to=MagicMock(return_value=None))

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained", staticmethod(fake))
    monkeypatch.setattr(settings, "device", "cuda")
    root = make_repo(tmp_path, transformer_cfg=torchao_cfg())
    entry = ModelEntry(key="k2", name="pre-quantized", base="zimage", source=str(root),
                       source_type="local_path", quantization="int8")
    PipelineLoader().load(entry)
    # the request is passed through unchanged: the guard only blocks contradictions
    assert "quantization_config" in seen["kwargs"]
