"""Unit tests for _load_openmoss_pipeline (bead diffusers-ui-2e7.3).

No GPU / no real MOSS-Image weights: DiffusionPipeline.from_pretrained is
monkeypatched (same pattern as the sana-patch tests in test_model_merge.py)
and we assert the model-card recipe is honored EXACTLY:
custom_pipeline + trust_remote_code + per-module dtypes, the mandatory
scheduler re-instantiation, fp32 VAE untouched, and device/token passthrough.
"""
import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

import diffusers
from diffusers import DiffusionPipeline

from backend.config import settings
from backend.domain import ModelEntry
from backend.model_registry.loader import PipelineLoader, PipelineLoadError


class _FakeScheduler:
    """Mimics type(sched).from_config(sched.config) semantics."""

    instances = 0

    def __init__(self, config):
        self.config = config
        _FakeScheduler.instances += 1

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(config)


def make_entry(**overrides) -> ModelEntry:
    defaults = dict(
        key="moss1", name="MOSS", base="openmoss",
        source="OpenMOSS-Team/MOSS-Image-Base", source_type="hf_repo_id",
    )
    return ModelEntry(**{**defaults, **overrides})


def make_fake_pipeline(vae_has_tiling: bool = True) -> SimpleNamespace:
    vae = SimpleNamespace()
    if vae_has_tiling:
        vae.enable_tiling = MagicMock()
    vae.dtype = torch.float32
    to_mock = MagicMock(return_value=None)
    return SimpleNamespace(
        scheduler=_FakeScheduler({"class_name": "_FakeScheduler", "shift": 5.0}),
        vae=vae,
        to=to_mock,
        transformer=SimpleNamespace(dtype=torch.bfloat16),
    )


@pytest.fixture
def capture(monkeypatch):
    """Patch from_pretrained; expose (calls) dict and (monkeypatch) for fakes."""
    calls: dict = {"count": 0, "args": None, "kwargs": None, "pipeline": None}

    def fake_from_pretrained(source, **kwargs):
        calls["count"] += 1
        calls["args"] = (source,)
        calls["kwargs"] = kwargs
        calls["pipeline"] = make_fake_pipeline()
        return calls["pipeline"]

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained",
                        staticmethod(fake_from_pretrained))
    return calls


def test_load_honors_model_card_kwargs(capture):
    entry = make_entry()
    pipe = PipelineLoader().load(entry)

    assert capture["kwargs"]["custom_pipeline"] == "pipeline_moss_image"
    assert capture["kwargs"]["trust_remote_code"] is True
    # per-module dtypes: default bf16, VAE fp32 — a single-dtype load is WRONG here
    dt = capture["kwargs"]["dtype"]
    assert dt["default"] is torch.bfloat16
    assert dt["vae"] is torch.float32
    assert "token" not in capture["kwargs"]  # no key → no token kwarg
    assert pipe is capture["pipeline"]


def test_token_passthrough(capture):
    PipelineLoader().load(make_entry(hf_api_key="hf_secret"))
    assert capture["kwargs"]["token"] == "hf_secret"


def test_scheduler_reinstantiated_from_config(capture):
    """The model card mandates a fresh scheduler built from its config."""
    before = _FakeScheduler.instances
    pipe = PipelineLoader().load(make_entry())
    after = _FakeScheduler.instances
    assert after == before + 2  # one from the fake load, one from from_config
    # the installed scheduler is a FRESH object, not the deserialized one
    assert isinstance(pipe.scheduler, _FakeScheduler)


def test_device_move_and_fp32_vae_preserved(capture):
    pipe = PipelineLoader().load(make_entry())
    pipe.to.assert_called_once_with(device=settings.device)
    # we must never cast the VAE off fp32
    assert pipe.vae.dtype is torch.float32
    # tiling attempted when available
    pipe.vae.enable_tiling.assert_called_once()


def test_missing_enable_tiling_is_nonfatal(capture, monkeypatch):
    def fake_from_pretrained(source, **kwargs):
        calls_pipe = make_fake_pipeline(vae_has_tiling=False)
        capture["pipeline"] = calls_pipe
        return calls_pipe

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained",
                        staticmethod(fake_from_pretrained))
    pipe = PipelineLoader().load(make_entry())
    assert pipe.vae.dtype is torch.float32


def test_local_source_missing_pipeline_py_raises(tmp_path):
    entry = make_entry(source=str(tmp_path), source_type="local_path")
    with pytest.raises(PipelineLoadError, match="pipeline_moss_image.py"):
        PipelineLoader().load(entry)


def test_local_source_uses_absolute_custom_pipeline_path(tmp_path, capture):
    (tmp_path / "pipeline_moss_image.py").write_text("# shipped remote code\n")
    entry = make_entry(source=str(tmp_path), source_type="local_path")
    PipelineLoader().load(entry)
    assert capture["kwargs"]["custom_pipeline"] == str(
        tmp_path / "pipeline_moss_image.py")


def test_load_failure_wrapped_with_checklist(capture, monkeypatch):
    def boom(source, **kwargs):
        raise RuntimeError("GatedRepoError: you need access")

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained",
                        staticmethod(boom))
    with pytest.raises(PipelineLoadError) as excinfo:
        PipelineLoader().load(make_entry())
    msg = str(excinfo.value)
    assert "MOSS-Image" in msg or "openmoss" in msg
    assert "GatedRepoError" in msg  # upstream text preserved


# ── quantized loading (bead diffusers-ui-2e7.8, Path A via gate 1b) ────────
# Design gate recorded on the bead: the repo's remote code declares
# MOSSImageTransformer as a ModelMixin subclass, and diffusers 0.43's
# load_sub_model forwards a pipeline-level PipelineQuantizationConfig to each
# component's own from_pretrained — so ONE from_pretrained call quantizes
# transformer + text_encoder while the VAE stays unquantized fp32.


@pytest.fixture
def capture_cuda(capture, monkeypatch):
    """CUDA device (the bitsandbytes policy gate) + a fake load that also
    remembers the scheduler object as it was right after from_pretrained."""
    monkeypatch.setattr(settings, "device", "cuda")

    def fake_from_pretrained(source, **kwargs):
        pipe = make_fake_pipeline()
        capture["count"] += 1
        capture["args"] = (source,)
        capture["kwargs"] = kwargs
        capture["pipeline"] = pipe
        capture["scheduler_at_load"] = pipe.scheduler
        return pipe

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained",
                        staticmethod(fake_from_pretrained))
    return capture


@pytest.mark.parametrize("quant,backend,flag", [
    ("int4", "bitsandbytes_4bit", "load_in_4bit"),
])
def test_quantized_load_passes_pipeline_level_bnb_config(capture_cuda, quant, backend, flag):
    from diffusers.quantizers import PipelineQuantizationConfig

    pipe = PipelineLoader().load(make_entry(quantization=quant))

    pqc = capture_cuda["kwargs"]["quantization_config"]
    assert isinstance(pqc, PipelineQuantizationConfig)
    assert pqc.quant_backend == backend
    # int4 is NF4 with bf16 compute (generic modern loader, diffusers-ui-hrp.2)
    expected = {flag: True}
    if quant == "int4":
        expected |= {"bnb_4bit_quant_type": "nf4",
                     "bnb_4bit_compute_dtype": torch.bfloat16}
    assert pqc.quant_kwargs == expected
    # exactly the two big components; the VAE must never be quantized
    assert pqc.components_to_quantize == ["transformer", "text_encoder"]
    # the per-module dtype recipe survives the quantized load unchanged
    dt = capture_cuda["kwargs"]["dtype"]
    assert dt["default"] is torch.bfloat16
    assert dt["vae"] is torch.float32
    # custom-pipeline mechanism untouched
    assert capture_cuda["kwargs"]["custom_pipeline"] == "pipeline_moss_image"
    assert capture_cuda["kwargs"]["trust_remote_code"] is True
    # placement happens during load; bnb weights cannot be .to()-moved after
    assert capture_cuda["kwargs"]["device_map"] == "balanced"
    capture_cuda["pipeline"].to.assert_not_called()
    # quantization configs must be the per-library bnb classes
    d = pqc._resolve_quant_config(is_diffusers=True, module_name="transformer")
    t = pqc._resolve_quant_config(is_diffusers=False, module_name="text_encoder")
    assert type(d) is diffusers.BitsAndBytesConfig and getattr(d, flag)
    assert type(t) is not diffusers.BitsAndBytesConfig and getattr(t, flag)
    assert pqc._resolve_quant_config(is_diffusers=True, module_name="vae") is None
    # sacred scheduler reset still runs AFTER the quantized load
    assert pipe.scheduler is not capture_cuda["scheduler_at_load"]
    assert isinstance(pipe.scheduler, _FakeScheduler)


def test_int8_quantized_load_uses_granular_torchao_mapping(capture_cuda, monkeypatch):
    """diffusers-ui-mxv.1: int8 switched from bitsandbytes to TorchAO int8wo.
    The granular quant_mapping must resolve by IDENTITY (the values ARE what
    each component's from_pretrained receives — F3/F4), the VAE stays
    unmapped, and the openmoss model-card recipe (per-module dtypes, sacred
    scheduler re-init, custom pipeline) survives the quantized load."""
    from diffusers.quantizers import PipelineQuantizationConfig
    from torchao.quantization import Int8WeightOnlyConfig

    # mxv.1 contract = the high-RAM path; jnh's low-RAM mode is tested in
    # test_modern_loader.py (the decision helper is host-dependent).
    monkeypatch.setattr(settings, "low_ram_int8_load", "off")
    pipe = PipelineLoader().load(make_entry(quantization="int8"))
    kw = capture_cuda["kwargs"]

    pqc = kw["quantization_config"]
    assert isinstance(pqc, PipelineQuantizationConfig)
    assert pqc.is_granular
    assert set(pqc.quant_mapping) == {"transformer", "text_encoder"}
    d = pqc._resolve_quant_config(is_diffusers=True, module_name="transformer")
    t = pqc._resolve_quant_config(is_diffusers=False, module_name="text_encoder")
    assert d is pqc.quant_mapping["transformer"]
    assert t is pqc.quant_mapping["text_encoder"]
    assert type(d) is diffusers.TorchAoConfig
    assert type(t) is not diffusers.TorchAoConfig  # transformers-native class
    assert isinstance(d.quant_type, Int8WeightOnlyConfig)
    assert isinstance(t.quant_type, Int8WeightOnlyConfig)
    # the VAE must never be quantized
    assert pqc._resolve_quant_config(is_diffusers=True, module_name="vae") is None
    # the per-module dtype recipe survives the quantized load unchanged
    dt = kw["dtype"]
    assert dt["default"] is torch.bfloat16
    assert dt["vae"] is torch.float32
    # int8 places post-load (Int8Tensor is .to()-movable, unlike bnb)
    assert "device_map" not in kw
    capture_cuda["pipeline"].to.assert_called_once_with(device=settings.device)
    # sacred scheduler reset still runs AFTER the quantized load
    assert pipe.scheduler is not capture_cuda["scheduler_at_load"]
    assert isinstance(pipe.scheduler, _FakeScheduler)


def test_quantized_load_token_passthrough(capture_cuda):
    PipelineLoader().load(make_entry(quantization="int8", hf_api_key="hf_secret"))
    assert capture_cuda["kwargs"]["token"] == "hf_secret"


@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_quantized_load_requires_cuda(capture, monkeypatch, quant):
    """Shared non-CUDA policy defined by 2e7.8 (sana aligned in the same
    change; 004.8 reuses the wording)."""
    monkeypatch.setattr(settings, "device", "mps")
    with pytest.raises(PipelineLoadError) as excinfo:
        PipelineLoader().load(make_entry(quantization=quant))
    msg = str(excinfo.value)
    assert "requires a CUDA device" in msg
    assert "load unquantized" in msg
    assert "diffusers-ui-mro" in msg
    assert capture["count"] == 0  # the load is not even attempted


@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_quantized_local_path_still_uses_file_custom_pipeline(tmp_path, capture_cuda, quant):
    """local_path sources take the identical quantized code path (the whole
    point of the pipeline-level mechanism: no manual remote-code import)."""
    (tmp_path / "pipeline_moss_image.py").write_text("# shipped remote code\n")
    PipelineLoader().load(make_entry(source=str(tmp_path),
                                     source_type="local_path",
                                     quantization=quant))
    assert capture_cuda["kwargs"]["custom_pipeline"] == str(
        tmp_path / "pipeline_moss_image.py")
    assert capture_cuda["kwargs"]["quantization_config"] is not None
