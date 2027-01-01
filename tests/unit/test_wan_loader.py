"""Unit tests for Wan 2.2 5B & Wan 2.1 BaseSpecs and modern loader enhancements (diffusers-ui-dok.4)."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from backend.config import settings
from backend.domain import ModelEntry
from backend.model_registry.bases import BASE_SPECS, spec_for, spec_to_public_dict
from backend.model_registry.loader import (
    PipelineLoadError,
    PipelineLoader,
    _safe_cast_component_dtype,
)
from backend.model_registry.scanner import _detect_base, _guess_base_from_name


def _wan_entry(
    base: str = "wan22_5b",
    source: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    source_type: str = "hf_repo_id",
    quantization: str | None = None,
) -> ModelEntry:
    return ModelEntry(
        key=f"{base}-test",
        name=f"Test {base}",
        base=base,
        source=source,
        source_type=source_type,  # type: ignore[arg-type]
        quantization=quantization,
    )


def test_wan_specs_registered_and_ordered():
    order = list(BASE_SPECS)
    assert "wan22_5b" in BASE_SPECS
    assert "wan21" in BASE_SPECS
    assert order.index("wan22_5b") < order.index("wan21")

    w22 = spec_for("wan22_5b")
    assert w22.capabilities.media_type == "video"
    assert w22.capabilities.resolution_step == 32
    assert w22.capabilities.preview_variant is None
    assert w22.capabilities.fp16_autocast is False
    assert w22.capabilities.default_frames == 49
    assert w22.capabilities.default_fps == 24
    assert w22.img2img_impl == "first_frame"
    assert w22.dtype == {"default": "bfloat16", "vae": "float32"}
    assert w22.default_vae_tiling is True
    assert w22.offload_strategy == "staged_cpu"
    assert w22.allowed_quantizations == ("int8", "fp8_int8")

    w21 = spec_for("wan21")
    assert w21.capabilities.media_type == "video"
    assert w21.capabilities.resolution_step == 16
    assert w21.capabilities.preview_variant == "taew21"
    assert w21.capabilities.default_frames == 49
    assert w21.capabilities.default_fps == 16
    assert w21.allowed_quantizations == ("int8", "fp8_int8")

    pub = spec_to_public_dict(w22)
    assert pub["allowed_quantizations"] == ["int8", "fp8_int8"]
    assert pub["capabilities"]["mediaType"] == "video"
    assert pub["capabilities"]["img2imgImpl"] == "first_frame"


def test_wan_scanner_detection(tmp_path):
    # Class name detection for Wan 2.2 5B
    d22 = tmp_path / "Wan2.2-TI2V-5B-Diffusers"
    d22.mkdir()
    (d22 / "model_index.json").write_text(json.dumps({
        "_class_name": "WanPipeline",
        "expand_timesteps": True,
    }))
    assert _detect_base(d22) == "wan22_5b"

    # Class name + Wan 2.1 directory name disambiguation
    d21 = tmp_path / "Wan2.1-T2V-1.3B-Diffusers"
    d21.mkdir()
    (d21 / "model_index.json").write_text(json.dumps({
        "_class_name": "WanPipeline",
    }))
    assert _detect_base(d21) == "wan21"

    # Name pattern fallback
    assert _guess_base_from_name("Wan-AI/Wan2.2-TI2V-5B-Diffusers") == "wan22_5b"
    assert _guess_base_from_name("org/wan22-5b-custom") == "wan22_5b"
    assert _guess_base_from_name("Wan-AI/Wan2.1-I2V-14B-480P-Diffusers") == "wan21"


def test_wan_loader_preserves_expand_timesteps_fp32_vae_tiling_and_staged_cpu(tmp_path, monkeypatch):
    import diffusers

    model_dir = tmp_path / "Wan2.2-TI2V-5B-Diffusers"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text(json.dumps({
        "_class_name": "WanPipeline",
        "expand_timesteps": True,
    }))

    captured_kwargs: dict = {}
    fake_pipe = MagicMock()
    fake_pipe.components = {}

    def fake_from_pretrained(source, **kwargs):
        captured_kwargs.update(kwargs)
        return fake_pipe

    monkeypatch.setattr(settings, "device", "cuda")
    monkeypatch.setattr(diffusers.DiffusionPipeline, "from_pretrained", staticmethod(fake_from_pretrained))
    monkeypatch.setattr("backend.model_registry.loader.detect_precision", lambda *a, **k: None)

    loader = PipelineLoader()
    entry = _wan_entry(source=str(model_dir), source_type="local_path")
    pipe = loader.load(entry)

    assert pipe is fake_pipe
    # Native fp32 VAE dtype (no bf16->fp32 upcast)
    assert captured_kwargs["dtype"] == {"default": torch.bfloat16, "vae": torch.float32}
    # expand_timesteps preserved explicitly
    assert captured_kwargs["expand_timesteps"] is True
    # staged_cpu skips bulk pipeline.to(cuda)
    fake_pipe.to.assert_not_called()
    # default_vae_tiling=True enables VAE tiling
    fake_pipe.vae.enable_tiling.assert_called_once()


def test_wan_loader_fp8_int8_quant_mapping(tmp_path, monkeypatch):
    import diffusers
    from diffusers import TorchAoConfig as DiffusersTorchAoConfig
    from transformers.utils.quantization_config import TorchAoConfig as TransformersTorchAoConfig
    from torchao.quantization import Float8WeightOnlyConfig, Int8WeightOnlyConfig

    model_dir = tmp_path / "Wan2.2-TI2V-5B-Diffusers"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text(json.dumps({
        "_class_name": "WanPipeline",
        "expand_timesteps": True,
    }))

    captured_kwargs: dict = {}
    fake_pipe = MagicMock()
    fake_pipe.components = {}

    def fake_from_pretrained(source, **kwargs):
        captured_kwargs.update(kwargs)
        return fake_pipe

    monkeypatch.setattr(settings, "device", "cuda")
    monkeypatch.setattr(diffusers.DiffusionPipeline, "from_pretrained", staticmethod(fake_from_pretrained))
    monkeypatch.setattr("backend.model_registry.loader.detect_precision", lambda *a, **k: None)

    loader = PipelineLoader()
    entry = _wan_entry(source=str(model_dir), source_type="local_path", quantization="fp8_int8")
    loader.load(entry)

    qcfg = captured_kwargs["quantization_config"]
    mapping = qcfg.quant_mapping
    assert set(mapping.keys()) == {"transformer", "text_encoder"}
    assert "vae" not in mapping
    assert isinstance(mapping["transformer"], DiffusersTorchAoConfig)
    assert isinstance(mapping["transformer"].quant_type, Float8WeightOnlyConfig)
    assert isinstance(mapping["text_encoder"], TransformersTorchAoConfig)
    assert isinstance(mapping["text_encoder"].quant_type, Int8WeightOnlyConfig)
    # staged_cpu must not pass device_map="cuda"
    assert "device_map" not in captured_kwargs
    fake_pipe.to.assert_not_called()


def test_wan_loader_rejects_bitsandbytes_int4(monkeypatch):
    monkeypatch.setattr(settings, "device", "cuda")
    monkeypatch.setattr("backend.model_registry.loader.detect_precision", lambda *a, **k: None)

    loader = PipelineLoader()
    entry = _wan_entry(quantization="int4")
    with pytest.raises(PipelineLoadError) as excinfo:
        loader.load(entry)
    msg = str(excinfo.value)
    assert "fp8_int8" in msg
    assert "int8" in msg


def test_safe_cast_component_dtype_skips_quantized_modules():
    quantized_mod = MagicMock()
    quantized_mod.hf_quantizer = object()
    _safe_cast_component_dtype(quantized_mod, torch.bfloat16)
    quantized_mod.to.assert_not_called()

    dense_mod = MagicMock()
    dense_mod.hf_quantizer = None
    _safe_cast_component_dtype(dense_mod, torch.bfloat16)
    dense_mod.to.assert_called_once_with(dtype=torch.bfloat16)


def test_wan_loader_skips_duplicate_quant_config_for_prequantized_repo(tmp_path, monkeypatch):
    import diffusers

    model_dir = tmp_path / "Wan2.2-TI2V-5B-torchao-fp8wo-diffusers"
    (model_dir / "transformer").mkdir(parents=True)
    (model_dir / "text_encoder").mkdir(parents=True)
    (model_dir / "model_index.json").write_text(json.dumps({
        "_class_name": "WanPipeline",
        "expand_timesteps": True,
    }))
    (model_dir / "transformer" / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "torchao"},
    }))
    (model_dir / "text_encoder" / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "torchao"},
    }))

    captured_kwargs: dict = {}
    fake_pipe = MagicMock()
    fake_pipe.components = {}

    def fake_from_pretrained(source, **kwargs):
        captured_kwargs.update(kwargs)
        return fake_pipe

    monkeypatch.setattr(settings, "device", "cuda")
    monkeypatch.setattr(diffusers.DiffusionPipeline, "from_pretrained", staticmethod(fake_from_pretrained))
    monkeypatch.setattr("backend.model_registry.loader.detect_precision", lambda *a, **k: None)

    loader = PipelineLoader()
    entry = _wan_entry(source=str(model_dir), source_type="local_path", quantization="fp8_int8")
    loader.load(entry)

    assert "quantization_config" not in captured_kwargs
    assert captured_kwargs["expand_timesteps"] is True


def test_wan_loader_filters_partially_prequantized_components(tmp_path, monkeypatch):
    import diffusers

    model_dir = tmp_path / "Wan2.2-TI2V-5B-transformer-only-fp8wo"
    (model_dir / "transformer").mkdir(parents=True)
    (model_dir / "text_encoder").mkdir(parents=True)
    (model_dir / "model_index.json").write_text(json.dumps({
        "_class_name": "WanPipeline",
        "expand_timesteps": True,
    }))
    (model_dir / "transformer" / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "torchao"},
    }))
    (model_dir / "text_encoder" / "config.json").write_text(json.dumps({
        "dtype": "bfloat16",
    }))

    captured_kwargs: dict = {}
    fake_pipe = MagicMock()
    fake_pipe.components = {}

    def fake_from_pretrained(source, **kwargs):
        captured_kwargs.update(kwargs)
        return fake_pipe

    monkeypatch.setattr(settings, "device", "cuda")
    monkeypatch.setattr(diffusers.DiffusionPipeline, "from_pretrained", staticmethod(fake_from_pretrained))
    monkeypatch.setattr("backend.model_registry.loader.detect_precision", lambda *a, **k: None)

    loader = PipelineLoader()
    entry = _wan_entry(source=str(model_dir), source_type="local_path", quantization="fp8_int8")
    loader.load(entry)

    qcfg = captured_kwargs["quantization_config"]
    assert set(qcfg.quant_mapping.keys()) == {"text_encoder"}
