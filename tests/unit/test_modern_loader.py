"""Unit tests for the generic modern loader (diffusers-ui-hrp.2).

No GPU / no real weights: DiffusionPipeline.from_pretrained is monkeypatched
(same pattern as test_openmoss_loader.py, which stays as the MOSS-Image
model-card regression bar through this same code path). Coverage:

- unquantized load: bf16 dtype (and the per-module dict), token passthrough,
  .to(device), scheduler untouched unless spec.reinit_scheduler
- int4 (NF4) quantization: bitsandbytes PipelineQuantizationConfig +
  device_map="balanced", .to() skipped
- int8 quantization: TorchAO int8wo via granular per-library quant_mapping,
  no device_map, post-load .to() (diffusers-ui-mxv.1); low-host-RAM mode
  passes device_map="cuda" instead (diffusers-ui-jnh)
- reinit_scheduler still runs after both quantized branches
- quantization + non-CUDA → PipelineLoadError (shared CUDA-only policy)
- custom_pipeline local-dir resolution vs HF repo id
- load_error_hint surfaced on failure
- unload() strips accelerate hooks cleanly on a quantized modern pipeline
"""
import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

import diffusers
import transformers
from diffusers import DiffusionPipeline

from backend.config import settings
from backend.domain import ModelEntry
from backend.model_registry import loader as loader_module
from backend.model_registry.bases import BaseSpec, BaseCapabilities, spec_for
from backend.model_registry.loader import (
    PipelineLoader,
    PipelineLoadError,
    _resolve_custom_pipeline_arg,
    _resolve_dtype,
    _torchao_component_config,
)


class _FakeScheduler:
    """Mimics type(sched).from_config(sched.config) semantics."""

    instances = 0

    def __init__(self, config):
        self.config = config
        _FakeScheduler.instances += 1

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(config)


def make_entry(base: str = "krea2", **overrides) -> ModelEntry:
    defaults = dict(
        key=f"{base}-1", name=f"{base} model", base=base,
        source="org/repo", source_type="hf_repo_id",
    )
    return ModelEntry(**{**defaults, **overrides})


def make_fake_pipeline() -> SimpleNamespace:
    return SimpleNamespace(
        scheduler=_FakeScheduler({"class_name": "_FakeScheduler"}),
        vae=SimpleNamespace(enable_tiling=MagicMock(), dtype=torch.float32),
        to=MagicMock(return_value=None),
    )


@pytest.fixture
def capture(monkeypatch):
    """Patch from_pretrained; record kwargs + remember the scheduler object
    right after the load (so re-init can be detected by identity)."""
    calls: dict = {"count": 0, "kwargs": None, "pipeline": None,
                   "scheduler_at_load": None}

    def fake_from_pretrained(source, **kwargs):
        calls["count"] += 1
        calls["kwargs"] = kwargs
        calls["pipeline"] = make_fake_pipeline()
        calls["scheduler_at_load"] = calls["pipeline"].scheduler
        return calls["pipeline"]

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained",
                        staticmethod(fake_from_pretrained))
    return calls


@pytest.fixture
def capture_cuda(capture, monkeypatch):
    monkeypatch.setattr(settings, "device", "cuda")
    return capture


# ── dtype resolution ───────────────────────────────────────────────────────

def test_resolve_dtype_single():
    assert _resolve_dtype("bfloat16") is torch.bfloat16
    assert _resolve_dtype("float32") is torch.float32
    assert _resolve_dtype("float16") is torch.float16


def test_resolve_dtype_per_module_dict():
    dt = _resolve_dtype({"default": "bfloat16", "vae": "float32"})
    assert dt == {"default": torch.bfloat16, "vae": torch.float32}


def test_resolve_dtype_unknown_raises():
    with pytest.raises(PipelineLoadError, match="float4"):
        _resolve_dtype("float4")


# ── unquantized load ───────────────────────────────────────────────────────

def test_unquantized_krea2_load(capture):
    pipe = PipelineLoader().load(make_entry("krea2"))
    kw = capture["kwargs"]
    assert kw["dtype"] is torch.bfloat16
    assert "token" not in kw
    assert "custom_pipeline" not in kw
    assert "quantization_config" not in kw
    assert "device_map" not in kw
    # krea2 keeps its serialized scheduler — reinit_scheduler is False
    assert pipe.scheduler is capture["scheduler_at_load"]
    pipe.to.assert_called_once_with(device=settings.device)
    assert pipe is capture["pipeline"]


def test_unquantized_openmoss_per_module_dtype_and_reinit(capture):
    """The per-module dict dtype and the mandatory scheduler re-instantiation
    come from the spec, not per-base loader code."""
    pipe = PipelineLoader().load(make_entry("openmoss"))
    kw = capture["kwargs"]
    assert kw["dtype"] == {"default": torch.bfloat16, "vae": torch.float32}
    assert kw["custom_pipeline"] == "pipeline_moss_image"
    assert kw["trust_remote_code"] is True
    assert pipe.scheduler is not capture["scheduler_at_load"]
    assert isinstance(pipe.scheduler, _FakeScheduler)


def test_token_passthrough(capture):
    PipelineLoader().load(make_entry("krea2", hf_api_key="hf_secret"))
    assert capture["kwargs"]["token"] == "hf_secret"


# ── quantized load (int8 TorchAO / int4 bitsandbytes NF4) ─────────────────

def test_int4_quantized_krea2_load(capture_cuda):
    from diffusers.quantizers import PipelineQuantizationConfig

    spec = spec_for("krea2")
    pipe = PipelineLoader().load(make_entry("krea2", quantization="int4"))
    kw = capture_cuda["kwargs"]

    pqc = kw["quantization_config"]
    assert isinstance(pqc, PipelineQuantizationConfig)
    assert pqc.quant_backend == "bitsandbytes_4bit"
    assert pqc.quant_kwargs["load_in_4bit"] is True
    assert pqc.components_to_quantize == list(spec.quantizable_components)
    assert "vae" not in pqc.components_to_quantize
    # placement happens during load; bnb weights cannot be .to()-moved after
    assert kw["device_map"] == "balanced"
    pipe.to.assert_not_called()


def test_int8_quantized_krea2_load_uses_torchao(capture_cuda, monkeypatch):
    """diffusers-ui-mxv.1: int8 switched from bitsandbytes to TorchAO int8wo —
    granular per-library quant_mapping, no device_map, post-load .to()."""
    from diffusers.quantizers import PipelineQuantizationConfig
    from torchao.quantization import Int8WeightOnlyConfig

    # pin the mxv.1 high-RAM path (auto mode is host-dependent)
    monkeypatch.setattr(settings, "low_ram_int8_load", "off")
    spec = spec_for("krea2")
    pipe = PipelineLoader().load(make_entry("krea2", quantization="int8"))
    kw = capture_cuda["kwargs"]

    pqc = kw["quantization_config"]
    assert isinstance(pqc, PipelineQuantizationConfig)
    assert pqc.is_granular
    assert set(pqc.quant_mapping) == set(spec.quantizable_components)
    assert "vae" not in pqc.quant_mapping
    assert isinstance(pqc.quant_mapping["transformer"], diffusers.TorchAoConfig)
    assert isinstance(
        pqc.quant_mapping["text_encoder"],
        transformers.utils.quantization_config.TorchAoConfig,
    )
    for cfg in pqc.quant_mapping.values():
        assert isinstance(cfg.quant_type, Int8WeightOnlyConfig)
    # device_map="balanced" would size components in unquantized bf16; int8
    # components are .to()-movable, so placement happens post-load instead.
    assert "device_map" not in kw
    pipe.to.assert_called_once_with(device=settings.device)


def test_torchao_component_config_uses_library_native_class():
    """F4 regression guard: transformers' torchao quantizer reads
    include_input_output_embeddings, which diffusers' TorchAoConfig lacks —
    the mapping value must match the component's library."""
    tr = _torchao_component_config("transformer")
    te = _torchao_component_config("text_encoder")
    assert type(tr) is diffusers.TorchAoConfig
    assert type(te) is transformers.utils.quantization_config.TorchAoConfig


# ── low-host-RAM int8 mode (diffusers-ui-jnh) ──────────────────────────────

def test_int8_low_ram_mode_forces_explicit_cuda_map(capture_cuda, monkeypatch):
    """jnh: forced low-RAM mode passes the device-type map "cuda" alongside
    the granular torchao mapping — shard-by-shard GPU materialization, no
    full-bf16 host peak — and keeps the post-load .to() as a no-op net."""
    from diffusers.quantizers import PipelineQuantizationConfig

    monkeypatch.setattr(settings, "low_ram_int8_load", "on")
    pipe = PipelineLoader().load(make_entry("krea2", quantization="int8"))
    kw = capture_cuda["kwargs"]

    assert kw["device_map"] == "cuda"
    # the mxv.1 quantization recipe survives unchanged next to the map
    pqc = kw["quantization_config"]
    assert isinstance(pqc, PipelineQuantizationConfig) and pqc.is_granular
    # post-load .to() still runs (device-type maps keep it legal)
    pipe.to.assert_called_once_with(device=settings.device)


def test_int8_auto_mode_follows_mem_available(capture_cuda, monkeypatch):
    monkeypatch.setattr(settings, "low_ram_int8_load", "auto")

    monkeypatch.setattr(loader_module, "_mem_available_gib", lambda *a: 15.0)
    PipelineLoader().load(make_entry("krea2", quantization="int8"))
    assert capture_cuda["kwargs"]["device_map"] == "cuda"

    monkeypatch.setattr(loader_module, "_mem_available_gib", lambda *a: 40.0)
    PipelineLoader().load(make_entry("zimage", quantization="int8"))
    assert "device_map" not in capture_cuda["kwargs"]

    # non-Linux dev hosts (/proc absent → None) stay on the mxv.1 path
    monkeypatch.setattr(loader_module, "_mem_available_gib", lambda *a: None)
    PipelineLoader().load(make_entry("openmoss", quantization="int8"))
    assert "device_map" not in capture_cuda["kwargs"]

    # "off" wins over a tight MemAvailable
    monkeypatch.setattr(settings, "low_ram_int8_load", "off")
    monkeypatch.setattr(loader_module, "_mem_available_gib", lambda *a: 15.0)
    PipelineLoader().load(make_entry("krea2", quantization="int8", key="krea2-2"))
    assert "device_map" not in capture_cuda["kwargs"]


def test_mem_available_gib_parses_proc_meminfo(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:       16384000 kB\nMemAvailable:   14680064 kB\n")
    assert loader_module._mem_available_gib(str(f)) == pytest.approx(14.0)
    f.write_text("MemTotal:       16384000 kB\n")
    assert loader_module._mem_available_gib(str(f)) is None
    assert loader_module._mem_available_gib(str(tmp_path / "missing")) is None


def test_int4_is_nf4_with_bf16_compute(capture_cuda):
    PipelineLoader().load(make_entry("krea2", quantization="int4"))
    pqc = capture_cuda["kwargs"]["quantization_config"]
    assert pqc.quant_kwargs == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.bfloat16,
    }


def test_quantized_openmoss_still_reinits_scheduler(capture_cuda):
    """reinit_scheduler must run after the QUANTIZED load branch too."""
    pipe = PipelineLoader().load(make_entry("openmoss", quantization="int8"))
    assert pipe.scheduler is not capture_cuda["scheduler_at_load"]
    assert isinstance(pipe.scheduler, _FakeScheduler)


@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_quantized_load_requires_cuda(capture, monkeypatch, quant):
    monkeypatch.setattr(settings, "device", "mps")
    with pytest.raises(PipelineLoadError, match="requires a CUDA device"):
        PipelineLoader().load(make_entry("krea2", quantization=quant))
    assert capture["count"] == 0  # the load is not even attempted


def test_modern_spec_without_quantizable_components_rejects_quant(capture_cuda):
    """Defensive gate for an inconsistent spec (capabilities.quantization=True
    but no components listed): fail loudly, never silently load unquantized."""
    synthetic = BaseSpec(
        id="acme", label="Acme", badge_label="acme",
        capabilities=BaseCapabilities(
            resolution_step=16, preview_variant=None, scheduler_swap=False,
            step_callback=True, compel=False, cfg_rescale=False,
            fp16_autocast=False, img2img=False, loras=False, merges=False,
            quantization=True,
        ),
        loader_kind="modern",
        dtype="bfloat16",
        quantizable_components=(),   # ← nothing to quantize
    )
    with pytest.raises(PipelineLoadError, match="not supported for base 'acme'"):
        loader_module._load_modern_pipeline(
            make_entry("acme", quantization="int8"), synthetic
        )


# ── custom_pipeline resolution ─────────────────────────────────────────────

def test_custom_pipeline_hf_repo_id_returns_module_name():
    entry = make_entry("openmoss")
    assert _resolve_custom_pipeline_arg(entry, "pipeline_moss_image") == "pipeline_moss_image"


def test_custom_pipeline_local_dir_absolute_path(tmp_path):
    (tmp_path / "pipeline_moss_image.py").write_text("# remote code\n")
    entry = make_entry("openmoss", source=str(tmp_path), source_type="local_path")
    got = _resolve_custom_pipeline_arg(entry, "pipeline_moss_image")
    assert got == str(tmp_path / "pipeline_moss_image.py")


def test_custom_pipeline_local_dir_missing_file_raises(tmp_path):
    entry = make_entry("openmoss", source=str(tmp_path), source_type="local_path")
    with pytest.raises(PipelineLoadError, match="pipeline_moss_image.py"):
        _resolve_custom_pipeline_arg(entry, "pipeline_moss_image")


# ── load_error_hint ────────────────────────────────────────────────────────

def test_load_error_hint_surfaced_on_failure(capture, monkeypatch):
    def boom(source, **kwargs):
        raise RuntimeError("GatedRepoError: you need access")

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained", staticmethod(boom))
    hint = spec_for("krea2").load_error_hint
    with pytest.raises(PipelineLoadError) as excinfo:
        PipelineLoader().load(make_entry("krea2"))
    msg = str(excinfo.value)
    assert "GatedRepoError" in msg          # upstream text preserved
    assert hint and hint[:24] in msg        # base guidance surfaced
    assert "Krea Community License" in msg


def test_missing_hint_does_not_break_message(capture, monkeypatch):
    """A modern spec without load_error_hint still keeps the upstream text."""
    def boom(source, **kwargs):
        raise RuntimeError("no more downloads")

    monkeypatch.setattr(DiffusionPipeline, "from_pretrained", staticmethod(boom))
    synthetic = BaseSpec(id="acme", label="Acme", badge_label="acme",
                         capabilities=spec_for("krea2").capabilities,
                         loader_kind="modern", dtype="bfloat16")
    with pytest.raises(PipelineLoadError, match="no more downloads"):
        loader_module._load_modern_pipeline(make_entry("acme"), synthetic)


# ── unload on a quantized modern pipeline ──────────────────────────────────

def test_unload_strips_accelerate_hooks_on_modern_pipeline(capture_cuda, monkeypatch):
    """The 4-step unload must survive a device-mapped quantized pipeline:
    hook stripping first, .to("cpu") skipped for still-hooked modules, then
    GC/CUDA cache release — no exception escapes.

    Note: since diffusers-ui-mxv.1 the int8 path loads hook-free by design
    (TorchAO, no device_map); this test mocks the components directly, so it
    stays placement-agnostic and guards the int4/device_map path unchanged."""
    import accelerate.hooks as ahooks

    hook_mod = SimpleNamespace(_hf_hook=object(), to=MagicMock())
    clean_mod = SimpleNamespace(_hf_hook=None, to=MagicMock())
    stripped = []
    monkeypatch.setattr(ahooks, "remove_hook_from_module",
                        lambda mod, recurse=False: stripped.append(mod))

    loader = PipelineLoader()
    loader.load(make_entry("krea2", quantization="int8"))
    pipeline = capture_cuda["pipeline"]
    pipeline.components = {"transformer": hook_mod, "text_encoder": clean_mod}
    assert loader.loaded_key == "krea2-1"

    loader.unload()
    assert loader.loaded_key is None
    assert stripped == [hook_mod, clean_mod]        # step 1: every component
    hook_mod.to.assert_not_called()                 # step 2: hooked module skipped
    clean_mod.to.assert_called_once_with("cpu")     # step 2: unhooked module moved


# ── dispatch (spec-driven) ─────────────────────────────────────────────────

def test_legacy_bases_not_routed_to_modern_loader(capture, monkeypatch):
    monkeypatch.setattr(loader_module, "_load_modern_pipeline",
                        MagicMock(side_effect=AssertionError("modern loader called")))
    entry = make_entry("sd-1")
    # sd-1 → legacy branch. Its from_pretrained result needs .to(...).vae etc;
    # the capture fixture returns a SimpleNamespace whose .to gives None, so
    # load() wraps the AttributeError into PipelineLoadError — the assertion
    # that matters is that _load_modern_pipeline was never called.
    with pytest.raises(PipelineLoadError):
        PipelineLoader().load(entry)
    loader_module._load_modern_pipeline.assert_not_called()


def test_sana_base_not_routed_to_modern_loader(monkeypatch):
    monkeypatch.setattr(loader_module, "_load_modern_pipeline",
                        MagicMock(side_effect=AssertionError("modern loader called")))
    monkeypatch.setattr(loader_module, "_load_sana_pipeline",
                        lambda entry: SimpleNamespace(
                            vae=SimpleNamespace(), components={}))
    entry = make_entry("sana")
    PipelineLoader().load(entry)   # must not touch the modern loader
    loader_module._load_modern_pipeline.assert_not_called()


def test_merge_base_routes_to_merge_loader(monkeypatch):
    """Merge entries on a sana-base entry must still go to the merge loader
    even though spec_for('sana').loader_kind says 'sana'."""
    from backend.domain import MergeComponent
    sentinel = MagicMock()
    monkeypatch.setattr(loader_module, "_load_merge_pipeline",
                        lambda entry, registry: sentinel)
    entry = make_entry("sana", merge=[MergeComponent(key="a", weight=1.0),
                                      MergeComponent(key="b", weight=1.0)])
    pipe = PipelineLoader(registry=MagicMock()).load(entry)
    assert pipe is sentinel


def test_all_modern_specs_have_required_loader_fields():
    from backend.model_registry.bases import all_base_specs
    for spec in all_base_specs():
        if spec.loader_kind == "modern":
            assert spec.dtype, f"{spec.id}: modern loader needs a dtype"
