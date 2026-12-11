"""Real-library LoRA format proofs with ZERO downloads (diffusers-ui-pg6).

Everything runs against tiny RANDOM-INIT transformers and synthetic
safetensors files — no checkpoints, no Hub fetches. Together these tests pin
the assumptions the LoRA enablement rests on:

* diffusers' community-format converters (`_convert_non_diffusers_krea2/zimage
  _lora_to_diffusers`) produce state dicts that inject cleanly into the REAL
  (tiny) transformer classes — so `pipeline.load_lora_weights` works for
  krea2/zimage community files on day one;
* transformer-level `load_lora_adapter` accepts bare / ``transformer.`` /
  ``diffusion_model.`` key layouts — the openmoss (no pipeline-level LoRA API)
  route;
* ``PipelineWorker._adapter_key_prefix`` resolves exactly those layouts, and
  ``scanner.detect_lora_base`` classifies every synthetic file by the same
  key signatures the converters use.
"""
import pytest
import torch
from safetensors.torch import save_file

from diffusers import Krea2Transformer2DModel, ZImageTransformer2DModel
from diffusers.loaders.lora_conversion_utils import (
    _convert_non_diffusers_krea2_lora_to_diffusers,
    _convert_non_diffusers_z_image_lora_to_diffusers,
)

from backend.model_registry.scanner import detect_lora_base
from backend.pipeline.worker import PipelineWorker

RANK = 2


def tiny_krea2() -> Krea2Transformer2DModel:
    return Krea2Transformer2DModel(
        in_channels=16, num_layers=2, attention_head_dim=8, num_attention_heads=2,
        num_key_value_heads=1, intermediate_size=16, timestep_embed_dim=16,
        text_hidden_dim=16, num_text_layers=1, text_num_attention_heads=2,
        text_num_key_value_heads=2, text_intermediate_size=16,
        axes_dims_rope=(2, 3, 3),
    )


def tiny_zimage() -> ZImageTransformer2DModel:
    return ZImageTransformer2DModel(
        dim=16, n_layers=2, n_refiner_layers=1, n_heads=2, n_kv_heads=2,
        cap_feat_dim=8, qk_norm=False, axes_dims=[2, 3, 3], axes_lens=[8, 8, 8],
    )


def peft_pair(module: str, model, rank: int = RANK) -> dict:
    """Raw diffusers/PEFT-format A/B tensors sized for a real Linear layer."""
    out_f, in_f = model.state_dict()[f"{module}.weight"].shape
    return {
        f"{module}.lora_A.weight": torch.zeros(rank, in_f),
        f"{module}.lora_B.weight": torch.ones(out_f, rank),
    }


def assert_injected(model, adapter: str = "style") -> None:
    assert adapter in model.peft_config, "adapter was not registered"
    from peft.tuners.tuners_utils import BaseTunerLayer
    assert any(isinstance(m, BaseTunerLayer) for m in model.modules()), \
        "no PEFT layers in the model"


# ── pipeline route: community formats reach the real transformers ──────────

def test_krea2_raw_diffusers_format_injects():
    model = tiny_krea2()
    module = "text_fusion.layerwise_blocks.0.attn.to_q"
    model.load_lora_adapter(peft_pair(module, model), adapter_name="style", prefix=None)
    assert_injected(model)


def test_krea2_ai_toolkit_format_converts_then_injects():
    """AI-Toolkit/ComfyUI-style keys: ``base_model.model.``/``diffusion_model.``
    prefix + original krea-ai module names (``txtfusion.*`` blocks, ``wq``
    where diffusers says ``to_q``). The converter maps them onto the real
    transformer and re-emits ``transformer.``-prefixed keys."""
    model = tiny_krea2()
    sd = peft_pair("text_fusion.layerwise_blocks.0.attn.to_q", model)
    community = {
        f"base_model.model.txtfusion.layerwise_blocks.0.attn.wq.lora_{ab}.weight": v
        for ab, v in zip(["A", "B"], [
            sd["text_fusion.layerwise_blocks.0.attn.to_q.lora_A.weight"],
            sd["text_fusion.layerwise_blocks.0.attn.to_q.lora_B.weight"],
        ])
    }
    converted = _convert_non_diffusers_krea2_lora_to_diffusers(community)
    assert set(converted) == {
        "transformer.text_fusion.layerwise_blocks.0.attn.to_q.lora_A.weight",
        "transformer.text_fusion.layerwise_blocks.0.attn.to_q.lora_B.weight",
    }, f"converter output keys unexpected: {list(converted)}"
    model.load_lora_adapter(converted, adapter_name="style", prefix="transformer")
    assert_injected(model)


def test_zimage_kohya_format_converts_then_injects():
    """Kohya/ComfyUI-style keys: `lora_unet_` prefix, `_`-joined module paths,
    `.lora_down/.lora_up` factor names."""
    model = tiny_zimage()
    module = "layers.0.attention.to_q"
    sd = peft_pair(module, model)
    kohya = {}
    for k, v in sd.items():
        base = k.removesuffix(".weight").replace(".lora_A", "").replace(".lora_B", "")
        suffix = ".lora_down.weight" if "lora_A" in k else ".lora_up.weight"
        kohya[f"lora_unet_{base.replace('.', '_')}{suffix}"] = v
    converted = _convert_non_diffusers_z_image_lora_to_diffusers(kohya)
    assert any(k.endswith("layers.0.attention.to_q.lora_A.weight")
               and k.startswith("transformer.") for k in converted), \
        f"converter output keys unexpected: {list(converted)[:4]}"
    model.load_lora_adapter(converted, adapter_name="style", prefix="transformer")
    assert_injected(model)


# ── transformer route (openmoss): prefix layouts resolve + load ────────────

LAYOUTS = {
    "bare": "{module}.lora_{ab}.weight",
    "transformer": "transformer.{module}.lora_{ab}.weight",
    "diffusion_model": "diffusion_model.{module}.lora_{ab}.weight",
}
# MOSSImageTransformer module paths (from OpenMOSS-Team/MOSS-Image-Base
# pipeline_moss_image.py, read Dec 2026 — code only, never weights).
MOSS_MODULE = "layers.0.proj.q"
MOSS_SHAPE = (16, 16)


def _synthetic(path, template):
    out_f, in_f = MOSS_SHAPE
    tensors = {
        template.format(module=MOSS_MODULE, ab="A"): torch.zeros(RANK, in_f),
        template.format(module=MOSS_MODULE, ab="B"): torch.ones(out_f, RANK),
    }
    save_file(tensors, str(path))
    return path


@pytest.mark.parametrize("layout,expected", [
    ("bare", None),
    ("transformer", "transformer"),
    ("diffusion_model", "diffusion_model"),
])
def test_adapter_key_prefix_resolution(tmp_path, layout, expected):
    f = _synthetic(tmp_path / f"{layout}.safetensors", LAYOUTS[layout])
    assert PipelineWorker._adapter_key_prefix(f) == expected


def test_transformer_route_loads_bare_file(tmp_path):
    """The exact call the worker makes for openmoss: file on disk, resolved
    prefix, model-level PEFT injection (against a same-shaped tiny real model).
    MOSSImageTransformer itself is remote code, so a structurally identical
    Z-Image transformer stands in for the load mechanics."""
    model = tiny_zimage()
    sd = peft_pair("layers.0.attention.to_q", model)
    path = tmp_path / "lora.safetensors"
    save_file(sd, str(path))
    prefix = PipelineWorker._adapter_key_prefix(path)
    assert prefix is None
    model.load_lora_adapter(str(path), adapter_name="style", prefix=prefix)
    assert_injected(model)
    model.set_adapters(["style"], weights=[0.5])  # model-level kwarg name


# ── scanner.detect_lora_base on all five synthetic layouts ─────────────────

def _write(tmp_path, name, keys_shape: dict):
    path = tmp_path / name
    save_file({k: torch.zeros(*s) for k, s in keys_shape.items()}, str(path))
    return path


def test_detect_lora_base_modern_signatures(tmp_path):
    f = _write(tmp_path, "sana.safetensors", {
        "lora_transformer_layers_0_attn1_to_q.lora_down.weight": (4, 16)})
    assert detect_lora_base(f) == "sana"

    f = _write(tmp_path, "zimage_kohya.safetensors", {
        "lora_unet_noise_refiner_0_attention_to_q.lora_down.weight": (4, 16)})
    assert detect_lora_base(f) == "zimage"

    f = _write(tmp_path, "moss.safetensors", {
        "layers.0.proj.ffn_up_gate.lora_A.weight": (4, 16)})
    assert detect_lora_base(f) == "openmoss"

    f = _write(tmp_path, "krea2_ai_toolkit.safetensors", {
        "base_model.model.blocks.0.attn.wq.lora_A.weight": (4, 16)})
    assert detect_lora_base(f) == "krea2"

    f = _write(tmp_path, "krea2_raw.safetensors", {
        "text_fusion.layerwise_blocks.0.attn.to_q.lora_A.weight": (4, 16),
        "time_mod_proj.weight": (16, 16)})
    assert detect_lora_base(f) == "krea2"
