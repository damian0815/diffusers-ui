"""Unit tests for backend/model_registry/scanner.py"""
import json
from pathlib import Path
from backend.model_registry.scanner import (
    scan_local_dir,
    find_safetensors_files,
    MAX_SAFETENSORS_RESULTS,
    _looks_like_pipeline,
    _detect_base,
    _guess_base_from_name,
    detect_lora_base,
    LORA_WEIGHTS_FILENAME,
)


def _write_index(pipeline_dir, **components):
    """Write model_index.json with the given component -> [lib, class] entries."""
    (pipeline_dir / "model_index.json").write_text(json.dumps(components))


def _write_unet_config(pipeline_dir, **kwargs):
    d = pipeline_dir / "unet"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(kwargs))


def test_scan_local_dir_finds_pipeline(tmp_path):
    pipeline_dir = tmp_path / "my_model"
    pipeline_dir.mkdir()
    _write_index(pipeline_dir, vae=["diffusers", "AutoencoderKL"])
    results = scan_local_dir(tmp_path)
    assert any(r.source == str(pipeline_dir) for r in results)


def test_scan_local_dir_ignores_non_pipelines(tmp_path):
    (tmp_path / "random_folder").mkdir()
    results = scan_local_dir(tmp_path)
    assert results == []


def test_scan_local_dir_finds_multiple_pipelines(tmp_path):
    for name in ["model_a", "model_b"]:
        d = tmp_path / name
        d.mkdir()
        _write_index(d, vae=["diffusers", "AutoencoderKL"])
    results = scan_local_dir(tmp_path)
    assert len(results) == 2


def test_scan_local_dir_recursive(tmp_path):
    """Pipelines nested several levels deep are discovered."""
    nested = tmp_path / "a" / "b" / "c" / "deep_model"
    nested.mkdir(parents=True)
    _write_index(nested, vae=["diffusers", "AutoencoderKL"])
    results = scan_local_dir(tmp_path)
    assert len(results) == 1
    assert results[0].name == "deep_model"


def test_scan_local_dir_does_not_descend_into_pipeline_submodules(tmp_path):
    """Once a pipeline is found, its subdirs are not scanned again."""
    d = tmp_path / "model"
    d.mkdir()
    _write_index(d, vae=["diffusers", "AutoencoderKL"])
    (d / "unet").mkdir()
    (d / "unet" / "model_index.json").write_text("{}")
    results = scan_local_dir(tmp_path)
    assert len(results) == 1
    assert results[0].name == "model"


def test_scan_local_dir_detects_lora_folder(tmp_path):
    """A folder containing pytorch_lora_weights.safetensors is a LoRA candidate."""
    lora_dir = tmp_path / "my_lora"
    lora_dir.mkdir()
    (lora_dir / LORA_WEIGHTS_FILENAME).write_bytes(b"\x00" * 8)
    results = scan_local_dir(tmp_path)
    assert len(results) == 1
    r = results[0]
    assert r.kind == "lora"
    assert r.name == "my_lora"
    assert r.source_type == "local_path"


def test_scan_local_dir_detects_lora_recursively(tmp_path):
    lora_dir = tmp_path / "x" / "y" / "detail_lora"
    lora_dir.mkdir(parents=True)
    (lora_dir / LORA_WEIGHTS_FILENAME).write_bytes(b"\x00" * 8)
    results = scan_local_dir(tmp_path)
    assert len(results) == 1
    assert results[0].kind == "lora"


def test_scan_local_dir_mixed_models_and_loras(tmp_path):
    pipeline = tmp_path / "model_a"
    pipeline.mkdir()
    _write_index(pipeline, vae=["diffusers", "AutoencoderKL"])
    lora = tmp_path / "loras" / "style"
    lora.mkdir(parents=True)
    (lora / LORA_WEIGHTS_FILENAME).write_bytes(b"\x00" * 8)
    results = scan_local_dir(tmp_path)
    kinds = sorted(r.kind for r in results)
    assert kinds == ["lora", "model"]


def test_detect_lora_base_via_safetensors_keys(tmp_path):
    """SANA LoRA key prefixes map to the sana base."""
    import torch
    from safetensors.torch import save_file
    lora_dir = tmp_path / "sana_lora"
    lora_dir.mkdir()
    f = lora_dir / LORA_WEIGHTS_FILENAME
    save_file({"lora_transformer_blocks.0.attn1.to_q.lora_A.weight": torch.zeros(2, 2)},
              str(f))
    assert detect_lora_base(f) == "sana"


def test_detect_lora_base_falls_back_to_name(tmp_path):
    from backend.model_registry.scanner import detect_lora_base
    lora_dir = tmp_path / "sdxl-lora"
    lora_dir.mkdir()
    f = lora_dir / LORA_WEIGHTS_FILENAME
    f.write_bytes(b"not a safetensors file")
    assert detect_lora_base(f) == "sdxl"


def test_scan_local_dir_detects_bare_lora_and_skips_checkpoints(tmp_path):
    """Bare LoRA .safetensors files are detected while full checkpoints are ignored."""
    import torch
    from safetensors.torch import save_file

    bare_lora = tmp_path / "tpz_v2.safetensors"
    save_file(
        {
            "diffusion_model.layers.0.adaLN_modulation.0.lora_A.weight": torch.zeros(2, 4),
            "diffusion_model.layers.0.adaLN_modulation.0.lora_B.weight": torch.zeros(4, 2),
            "diffusion_model.layers.0.feed_forward.w1.lora_A.weight": torch.zeros(2, 4),
            "diffusion_model.layers.0.feed_forward.w1.lora_B.weight": torch.zeros(4, 2),
        },
        str(bare_lora),
        metadata={"ss_base_model_version": "zimage"},
    )
    # Full transformer checkpoint in the same directory — must NOT be reported as a LoRA
    save_file(
        {
            "caption_norm.weight": torch.zeros(4),
            "transformer_blocks.0.attn1.to_q.weight": torch.zeros(4, 4),
        },
        str(tmp_path / "sana-144-ckpt.safetensors"),
    )
    # Corrupt/unreadable .safetensors — must be skipped quietly
    (tmp_path / "corrupt.safetensors").write_bytes(b"not a safetensors")

    results = scan_local_dir(tmp_path)
    assert len(results) == 1
    cand = results[0]
    assert cand.kind == "lora"
    assert cand.name == "tpz_v2"
    assert cand.base == "zimage"
    assert cand.source == str(bare_lora.resolve())
    assert cand.key == str(bare_lora.resolve())
    assert cand.source_type == "local_path"


def test_detect_lora_base_zimage_main_layers_without_metadata(tmp_path):
    """AI-Toolkit/ComfyUI Z-Image LoRAs targeting only main layers still detect as zimage."""
    import torch
    from safetensors.torch import save_file

    f = tmp_path / "tpz_v2.safetensors"
    save_file(
        {
            "diffusion_model.layers.0.adaLN_modulation.0.lora_A.weight": torch.zeros(2, 4),
            "diffusion_model.layers.0.feed_forward.w1.lora_A.weight": torch.zeros(2, 4),
        },
        str(f),
    )
    assert detect_lora_base(f) == "zimage"


def test_detect_lora_base_uses_metadata_when_keys_generic(tmp_path):
    import torch
    from safetensors.torch import save_file

    f = tmp_path / "mystery.safetensors"
    save_file(
        {"layers.0.linear.lora_A.weight": torch.zeros(2, 4)},
        str(f),
        metadata={"ss_base_model_version": "zimage"},
    )
    assert detect_lora_base(f) == "zimage"


def test_detect_lora_base_bare_file_falls_back_to_stem_before_parent(tmp_path):
    import torch
    from safetensors.torch import save_file

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    f = models_dir / "my_krea_style.safetensors"
    save_file({"layers.0.linear.lora_A.weight": torch.zeros(2, 4)}, str(f))
    assert detect_lora_base(f) == "krea2"


def test_scan_local_dir_sets_correct_source(tmp_path):
    d = tmp_path / "mymodel"
    d.mkdir()
    _write_index(d, vae=["diffusers", "AutoencoderKL"])
    results = scan_local_dir(tmp_path)
    assert results[0].source_type == "local_path"
    assert results[0].source == str(d)


def test_scan_local_dir_nonexistent_dir_returns_empty():
    results = scan_local_dir(Path("/nonexistent/path/xyz"))
    assert results == []


def test_looks_like_pipeline_with_model_index(tmp_path):
    _write_index(tmp_path, vae=["diffusers", "AutoencoderKL"])
    assert _looks_like_pipeline(tmp_path) is True


def test_looks_like_pipeline_without_model_index(tmp_path):
    assert _looks_like_pipeline(tmp_path) is False


# ── _detect_base ─────────────────────────────────────────────────────


def test_detect_base_sana_via_transformer(tmp_path):
    _write_index(tmp_path, transformer=["diffusers", "SanaTransformer2DModel"])
    assert _detect_base(tmp_path) == "sana"


def test_detect_base_sdxl_via_text_encoder_2(tmp_path):
    _write_index(tmp_path, unet=["diffusers", "UNet2DConditionModel"],
                 text_encoder_2=["transformers", "CLIPTextModelWithProjection"])
    assert _detect_base(tmp_path) == "sdxl"


def test_detect_base_sd1_default(tmp_path):
    _write_index(tmp_path, unet=["diffusers", "UNet2DConditionModel"])
    assert _detect_base(tmp_path) == "sd-1"


def test_detect_base_sd2_via_cross_attention_dim(tmp_path):
    _write_index(tmp_path, unet=["diffusers", "UNet2DConditionModel"])
    _write_unet_config(tmp_path, cross_attention_dim=1024)
    assert _detect_base(tmp_path) == "sd-2"


def test_detect_base_sd1_with_768_cross_attention(tmp_path):
    _write_index(tmp_path, unet=["diffusers", "UNet2DConditionModel"])
    _write_unet_config(tmp_path, cross_attention_dim=768)
    assert _detect_base(tmp_path) == "sd-1"


def test_detect_base_unknown_index_falls_back_to_name(tmp_path):
    """Missing model_index.json should fall back to guessing from directory name."""
    d = tmp_path / "sana-flash"
    d.mkdir()
    assert _detect_base(d) == "sana"


# ── _guess_base_from_name (fallback heuristic) ───────────────────────


def test_guess_base_sdxl():
    assert _guess_base_from_name("stable-diffusion-xl-base") == "sdxl"
    assert _guess_base_from_name("SDXL-turbo") == "sdxl"


def test_guess_base_sd2():
    assert _guess_base_from_name("stable-diffusion-2.0") == "sd-2"
    assert _guess_base_from_name("sd2-base") == "sd-2"


def test_guess_base_sd1_default():
    assert _guess_base_from_name("some-random-model") == "sd-1"
    assert _guess_base_from_name("stable-diffusion-v1-5") == "sd-1"



# ── krea2 / openmoss detection (beads diffusers-ui-004.2 / -2e7.2) ─────────

def test_detect_base_krea2_via_class_name(tmp_path):
    d = tmp_path / "Krea-2-Turbo"
    d.mkdir()
    _write_index(d,
                 _class_name="Krea2Pipeline",
                 transformer=["diffusers", "Krea2Transformer2DModel"],
                 vae=["diffusers", "AutoencoderKLQwenImage"],
                 text_encoder=["transformers", "Qwen3VLModel"],
                 is_distilled=True, patch_size=2)
    assert _detect_base(d) == "krea2"


def test_detect_base_krea2_name_fallback(tmp_path):
    assert _guess_base_from_name("krea-2-turbo") == "krea2"


def test_detect_base_openmoss_class_name_and_file(tmp_path):
    d = tmp_path / "MOSS-Image-Base"
    d.mkdir()
    _write_index(d,
                 _class_name="MOSSImagePipeline",
                 transformer=["custom", "MOSSImageTransformer"],
                 vae=["diffusers", "AutoencoderKLFlux2"])
    (d / "pipeline_moss_image.py").write_text("# shipped remote code\n")
    assert _detect_base(d) == "openmoss"


def test_detect_base_openmoss_file_signature_beats_unreadable_index(tmp_path):
    d = tmp_path / "moss_partial"
    d.mkdir()
    (d / "model_index.json").write_text("{not valid json")
    (d / "pipeline_moss_image.py").write_text("# shipped remote code\n")
    assert _detect_base(d) == "openmoss"


def test_guess_base_openmoss_by_name():
    assert _guess_base_from_name("MOSS-Image-Base") == "openmoss"


# ── FLUX.2 Klein detection (diffusers-ui-2xi.1) ─────────────────────────────

def test_detect_base_flux2_klein_via_class_name(tmp_path):
    d = tmp_path / "FLUX.2-klein-4B"
    d.mkdir()
    _write_index(d,
                 _class_name="Flux2KleinPipeline",
                 transformer=["diffusers", "Flux2Transformer2DModel"],
                 vae=["diffusers", "AutoencoderKLFlux2"],
                 text_encoder=["transformers", "Qwen3ForCausalLM"])
    assert _detect_base(d) == "flux2_klein"


def test_detect_base_flux2_klein_must_not_swallow_plain_flux(tmp_path):
    """"klein" is the specific token: other FLUX repos (no BaseSpec row) must
    not be claimed by the pattern set."""
    assert _guess_base_from_name("FLUX.2-klein-base-4B") == "flux2_klein"
    assert _guess_base_from_name("flux2-klein-9b") == "flux2_klein"
    assert _guess_base_from_name("FLUX.2-dev") != "flux2_klein"
    assert _guess_base_from_name("FLUX.1-dev") != "flux2_klein"


def test_scan_local_dir_flux2_klein_candidate(tmp_path):
    d = tmp_path / "FLUX.2-klein-4B"
    d.mkdir()
    _write_index(d, _class_name="Flux2KleinPipeline")
    results = scan_local_dir(tmp_path)
    assert len(results) == 1
    cand = results[0]
    assert cand.base == "flux2_klein"
    assert cand.kind == "model"
    assert cand.source_type == "local_path"


def test_transformer_index_without_known_class_still_sana(tmp_path):
    """Regression guard for the ordering change: old-style sana dirs
    (transformer key, no/unknown _class_name) must still detect as sana."""
    d = tmp_path / "older_sana_ckpt"
    d.mkdir()
    _write_index(d,
                 transformer=["diffusers", "SanaTransformer2DModel"],
                 vae=["diffusers", "AutoencoderDC"])
    assert _detect_base(d) == "sana"


def test_scan_local_dir_openmoss_candidate(tmp_path):
    d = tmp_path / "MOSS-Image-Base"
    d.mkdir()
    _write_index(d, _class_name="MOSSImagePipeline")
    (d / "pipeline_moss_image.py").write_text("# remote code\n")
    results = scan_local_dir(tmp_path)
    assert len(results) == 1
    cand = results[0]
    assert cand.base == "openmoss"
    assert cand.kind == "model"
    assert cand.source_type == "local_path"


# ---------------------------------------------------------------------------
# find_safetensors_files (Add Composed picker) — diffusers-ui-dox
# ---------------------------------------------------------------------------

def _touch_safetensors(path: Path, age_s: float = 0.0):
    """Minimal valid safetensors file, optionally back-dated."""
    import os
    import time
    from safetensors.torch import save_file
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"w": torch.randn(2, 4)}, str(path))
    if age_s:
        t = time.time() - age_s
        os.utime(path, (t, t))


def test_find_safetensors_files_recursive(tmp_path):
    _touch_safetensors(tmp_path / "run1" / "diffusion_pytorch_model.safetensors")
    _touch_safetensors(tmp_path / "run1" / "ckpts" / "ep100.safetensors")
    (tmp_path / "run1" / "notes.txt").write_text("x")          # not safetensors
    files, truncated = find_safetensors_files(tmp_path)
    assert not truncated
    names = {f["name"] for f in files}
    assert names == {"diffusion_pytorch_model.safetensors", "ep100.safetensors"}
    row = next(f for f in files if f["name"] == "ep100.safetensors")
    assert row["path"].endswith("run1/ckpts/ep100.safetensors")
    assert row["dir"].endswith("run1/ckpts")
    assert row["size_bytes"] > 0 and row["mtime"]


def test_find_safetensors_files_skips_hidden_and_noise(tmp_path):
    _touch_safetensors(tmp_path / "keep.safetensors")
    _touch_safetensors(tmp_path / ".hidden" / "skip.safetensors")
    _touch_safetensors(tmp_path / "__pycache__" / "skip.safetensors")
    _touch_safetensors(tmp_path / "node_modules" / "pkg" / "skip.safetensors")
    files, _ = find_safetensors_files(tmp_path)
    assert [f["name"] for f in files] == ["keep.safetensors"]


def test_find_safetensors_files_flags_lora_by_name(tmp_path):
    _touch_safetensors(tmp_path / "gs1000" / LORA_WEIGHTS_FILENAME)
    _touch_safetensors(tmp_path / "gs1000" / "transformer.safetensors")
    files, _ = find_safetensors_files(tmp_path)
    kinds = {f["name"]: f["kind"] for f in files}
    assert kinds == {LORA_WEIGHTS_FILENAME: "lora", "transformer.safetensors": "checkpoint"}


def test_find_safetensors_files_newest_first_and_truncated(tmp_path, monkeypatch):
    _touch_safetensors(tmp_path / "old.safetensors", age_s=3600)
    _touch_safetensors(tmp_path / "new.safetensors")
    files, truncated = find_safetensors_files(tmp_path)
    assert [f["name"] for f in files] == ["new.safetensors", "old.safetensors"]
    assert truncated is False

    monkeypatch.setattr("backend.model_registry.scanner.MAX_SAFETENSORS_RESULTS", 1)
    files, truncated = find_safetensors_files(tmp_path)
    assert truncated is True
    assert [f["name"] for f in files] == ["new.safetensors"]


def test_find_safetensors_files_empty_dir(tmp_path):
    (tmp_path / "nothing").mkdir()
    files, truncated = find_safetensors_files(tmp_path / "nothing")
    assert files == [] and truncated is False
