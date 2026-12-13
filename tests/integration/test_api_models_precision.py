"""Integration tests for on-disk precision in the models API (diffusers-ui-qt8).

Uses real fake directories (the API reads the disk, so the fixtures are too):
an installed model whose weights already carry a quantizer must report the
precision, refuse a quantization change, and still accept the reset to none.
"""
import json

import pytest
from safetensors.torch import save_file
import torch


def make_quantized_repo(path, bits="Int8"):
    root = path / "already-int8"
    (root / "transformer").mkdir(parents=True)
    (root / "transformer" / "config.json").write_text(json.dumps(
        {"_class_name": "ZImageTransformer2DModel",
         "quantization_config": {"quant_method": "torchao",
                                 "quant_type": {"default": {"_type": f"{bits}WeightOnlyConfig"}}}}))
    save_file({"proj.weight": torch.zeros(4, 8, dtype=torch.bfloat16)},
              str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    (root / "vae").mkdir()
    (root / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline"}))
    return root


def make_dense_repo(path):
    root = path / "plain-bf16"
    (root / "unet").mkdir(parents=True)
    (root / "unet" / "config.json").write_text(json.dumps({"_class_name": "UNet2DConditionModel"}))
    save_file({"conv.weight": torch.zeros(4, 8, dtype=torch.bfloat16)},
              str(root / "unet" / "diffusion_pytorch_model.safetensors"))
    (root / "model_index.json").write_text(json.dumps({"_class_name": "StableDiffusionPipeline"}))
    return root


async def _install(client, source, base="zimage", name="M", **extra):
    resp = await client.post(
        f"/api/v2/models/install?source={source}",
        json={"name": name, "base": base, "source_type": "local_path", **extra},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.mark.asyncio
async def test_quantized_model_reports_precision(client, tmp_path):
    root = make_quantized_repo(tmp_path)
    data = await _install(client, str(root))
    assert data["precision"] == "INT8 (torchao)"
    assert data["precision_locked"] is True


@pytest.mark.asyncio
async def test_dense_model_reports_dtype_and_stays_editable(client, tmp_path):
    root = make_dense_repo(tmp_path)
    data = await _install(client, str(root), base="sd-1", name="Dense")
    assert data["precision"] == "BF16"
    assert data["precision_locked"] is False


@pytest.mark.asyncio
async def test_quantization_change_is_refused_on_a_locked_model(client, tmp_path):
    root = make_quantized_repo(tmp_path)
    key = (await _install(client, str(root)))["key"]

    resp = await client.patch(f"/api/v2/models/{key}", json={"quantization": "int4"})
    assert resp.status_code == 400
    assert "INT8 (torchao)" in resp.json()["detail"]
    assert "cannot be changed" in resp.json()["detail"]

    # the value never changed
    listed = (await client.get("/api/v2/models/")).json()["models"]
    assert next(m for m in listed if m["key"] == key)["quantization"] is None


@pytest.mark.asyncio
async def test_resetting_to_none_stays_allowed(client, tmp_path):
    """Legacy entries (quantization set before detection existed) must be
    clearable — that is the documented fix in the loader's refusal message."""
    root = make_quantized_repo(tmp_path)
    key = (await _install(client, str(root), quantization="int8"))["key"]

    resp = await client.patch(f"/api/v2/models/{key}", json={"quantization": ""})
    assert resp.status_code == 200
    assert resp.json()["quantization"] is None

    # and an equal request (int8 on an int8 repo) is not a contradiction
    resp = await client.patch(f"/api/v2/models/{key}", json={"quantization": "int8"})
    assert resp.status_code == 400   # the UI offers no such path; the API still blocks it


@pytest.mark.asyncio
async def test_unknown_source_reports_nothing(client, tmp_path):
    """A model dir with no readable component config keeps the select editable
    rather than inventing a chip."""
    root = tmp_path / "opaque"
    root.mkdir()
    (root / "model_index.json").write_text(json.dumps({"_class_name": "StableDiffusionPipeline"}))
    data = await _install(client, str(root), base="sd-1", name="Opaque")
    assert "precision" not in data
    assert "precision_locked" not in data
