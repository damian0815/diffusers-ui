"""Shared quantization plumbing tests (bead diffusers-ui-2e7.8).

Two cross-base contracts live here:

1. The CUDA-only device policy (int8 = TorchAO for modern bases /
   bitsandbytes for SANA, int4 = bitsandbytes) — the exact wording diffusers-
   ui-004.8 reuses for krea2. Sana's quantized branch previously crashed inside
   bitsandbytes on MPS/CPU with a raw error; it was aligned to this shared
   check in the same change (see the discovered-from bug bead).

2. The shared VALID_QUANTIZATIONS value set every base's registry writes are
   checked against, so a bogus string can never register and then silently
   load unquantized. (The per-base value *acceptance* wiring tests live in
   test_base_wiring.py; the loader-side paths in test_openmoss_loader.py.)
"""
import pytest

from backend.config import settings
from backend.domain import ModelEntry, VALID_QUANTIZATIONS
from backend.model_registry.loader import PipelineLoader, PipelineLoadError

POLICY_MARKERS = (
    "requires a CUDA device",
    "load unquantized",
    "diffusers-ui-mro",
)


def _entry(base: str, quant: str) -> ModelEntry:
    return ModelEntry(key=f"{base}-{quant}", name=f"{base} {quant}", base=base,
                      source="org/repo", source_type="hf_repo_id",
                      quantization=quant)


# ── 1. shared CUDA-only device policy ───────────────────────────────────────

@pytest.mark.parametrize("base", ["sana", "openmoss"])
@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_quantized_load_rejected_off_cuda(base, quant, monkeypatch):
    monkeypatch.setattr(settings, "device", "mps")
    with pytest.raises(PipelineLoadError) as excinfo:
        PipelineLoader().load(_entry(base, quant))
    msg = str(excinfo.value)
    for marker in POLICY_MARKERS:
        assert marker in msg, f"missing {marker!r} in: {msg}"


# The error must be raised BEFORE any load attempt — i.e. we never reach a
# raw bitsandbytes import/crash on MPS. openmoss proves it via its load-side
# kwargs (test_openmoss_loader); sana via a pre-load patch spy:

@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_sana_policy_error_precedes_component_load(monkeypatch, quant):
    import diffusers
    import transformers

    monkeypatch.setattr(settings, "device", "mps")

    def boom(*a, **k):  # pragma: no cover - must not be reached
        raise AssertionError("component load must not be attempted on MPS")

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained",
                        staticmethod(boom))
    monkeypatch.setattr(diffusers.SanaTransformer2DModel, "from_pretrained",
                        staticmethod(boom))
    with pytest.raises(PipelineLoadError) as excinfo:
        PipelineLoader().load(_entry("sana", quant))
    assert "requires a CUDA device" in str(excinfo.value)


# ── 2. the shared value set ─────────────────────────────────────────────────

def test_valid_quantizations_membership():
    assert VALID_QUANTIZATIONS == {None, "int8", "int4", "fp8_int8"}


# ── 3. SANA int8 stays bitsandbytes (diffusers-ui-mxv.1) ────────────────────
# mxv.1 switched the MODERN bases' int8 backend to TorchAO int8wo. SANA has
# its own loader branch (_load_sana_pipeline) and must keep loading int8 via
# per-component bitsandbytes configs — this guards against the switch leaking.

def test_sana_int8_still_bitsandbytes(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import diffusers
    import transformers
    from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
    from transformers import BitsAndBytesConfig as TransformersBnBConfig

    monkeypatch.setattr(settings, "device", "cuda")
    captured: dict = {}

    def fake_te(source, **kw):
        captured["te"] = kw.get("quantization_config")
        return SimpleNamespace()

    def fake_tr(source, **kw):
        captured["tr"] = kw.get("quantization_config")
        return SimpleNamespace()

    def fake_pipe(source, **kw):
        captured["pipe_kwargs"] = kw
        return SimpleNamespace(
            components={},
            vae=SimpleNamespace(),
            scheduler=SimpleNamespace(),
            prepare_latents=lambda *a, **k: None,
            to=MagicMock(return_value=None),
        )

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained",
                        staticmethod(fake_te))
    monkeypatch.setattr(diffusers.SanaTransformer2DModel, "from_pretrained",
                        staticmethod(fake_tr))
    monkeypatch.setattr(diffusers.SanaPipeline, "from_pretrained",
                        staticmethod(fake_pipe))

    PipelineLoader().load(_entry("sana", "int8"))

    # per-component bitsandbytes configs, no torchao / pipeline-level form
    assert isinstance(captured["te"], TransformersBnBConfig)
    assert captured["te"].load_in_8bit is True
    assert isinstance(captured["tr"], DiffusersBnBConfig)
    assert captured["tr"].load_in_8bit is True
    assert "quantization_config" not in captured["pipe_kwargs"]
