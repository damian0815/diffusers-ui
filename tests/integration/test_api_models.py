"""Integration tests for /api/v2/models/* endpoints."""
import pytest

from tests.conftest import make_fake_sana_dir
from backend.model_registry.bases import BASE_SPECS
from backend.model_registry.scanner import LORA_WEIGHTS_FILENAME


async def _install_sana(client, path, name):
    resp = await client.post(
        f"/api/v2/models/install?source={path}",
        json={"name": name, "base": "sana", "source_type": "local_path"},
    )
    assert resp.status_code == 200
    return resp.json()["key"]


@pytest.mark.asyncio
async def test_list_models_empty(client):
    resp = await client.get("/api/v2/models/")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    assert isinstance(data["models"], list)


@pytest.mark.asyncio
async def test_install_model(client):
    resp = await client.post(
        "/api/v2/models/install?source=test/model",
        json={"name": "Test Model", "base": "sd-1", "source_type": "hf_repo_id"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "Test Model"
    assert "key" in data


@pytest.mark.asyncio
async def test_installed_model_appears_in_list(client):
    await client.post(
        "/api/v2/models/install?source=org/my-model",
        json={"name": "My Model", "base": "sdxl", "source_type": "hf_repo_id"},
    )
    resp = await client.get("/api/v2/models/")
    names = [m["name"] for m in resp.json()["models"]]
    assert "My Model" in names


@pytest.mark.asyncio
async def test_rename_model(client):
    install = await client.post(
        "/api/v2/models/install?source=org/rename-me",
        json={"name": "Old Name", "base": "sd-1", "source_type": "hf_repo_id"},
    )
    key = install.json()["key"]
    resp = await client.patch(f"/api/v2/models/{key}", json={"name": "New Name"})
    assert resp.status_code == 200
    assert resp.json()["name"] == "New Name"


@pytest.mark.asyncio
async def test_rename_nonexistent_model_returns_404(client):
    resp = await client.patch("/api/v2/models/no-such-key", json={"name": "X"})
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_delete_model(client):
    install = await client.post(
        "/api/v2/models/install?source=org/to-delete",
        json={"name": "Delete Me", "base": "sd-2", "source_type": "hf_repo_id"},
    )
    key = install.json()["key"]
    resp = await client.delete(f"/api/v2/models/{key}")
    assert resp.status_code == 200

    list_resp = await client.get("/api/v2/models/")
    keys = [m["key"] for m in list_resp.json()["models"]]
    assert key not in keys


@pytest.mark.asyncio
async def test_delete_nonexistent_model_returns_404(client):
    resp = await client.delete("/api/v2/models/no-such-key")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_scan_hf_cache_endpoint(client):
    resp = await client.get("/api/v2/models/scan_hf_cache")
    assert resp.status_code == 200
    assert "candidates" in resp.json()


@pytest.mark.asyncio
async def test_scan_local_dir_endpoint(client, tmp_path):
    # Create a fake pipeline directory
    model_dir = tmp_path / "my_model"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}")

    resp = await client.get(f"/api/v2/models/scan_local_dir?path={tmp_path}")
    assert resp.status_code == 200
    data = resp.json()
    assert "candidates" in data
    assert len(data["candidates"]) == 1
    assert data["candidates"][0]["name"] == "my_model"


@pytest.mark.asyncio
async def test_get_by_attrs_not_found(client):
    resp = await client.get("/api/v2/models/get_by_attrs?name=X&type=main&base=sd-1")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Merge model endpoints
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_create_merge_model(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "a", ["a", "b"])
    d2 = make_fake_sana_dir(tmp_path, "b", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana A")
    k2 = await _install_sana(client, d2, "Sana B")

    resp = await client.post(
        "/api/v2/models/merge",
        json={"name": "My Blend", "components": [{"key": k1, "weight": 1.0}, {"key": k2, "weight": 2.0}]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "My Blend"
    assert data["base"] == "sana"
    assert data["merge"] is not None
    comps = data["merge"]
    assert len(comps) == 2
    assert [c["key"] for c in comps] == [k1, k2]
    assert [c["name"] for c in comps] == ["Sana A", "Sana B"]
    assert [c["weight"] for c in comps] == [1.0, 2.0]

    listing = await client.get("/api/v2/models/")
    merged = next(m for m in listing.json()["models"] if m["key"] == data["key"])
    assert merged["merge"] is not None


@pytest.mark.asyncio
async def test_create_merge_architecture_mismatch(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "a", ["a", "b"])
    d2 = make_fake_sana_dir(tmp_path, "b", ["a", "b", "c"])
    k1 = await _install_sana(client, d1, "Sana A")
    k2 = await _install_sana(client, d2, "Sana B")

    resp = await client.post(
        "/api/v2/models/merge",
        json={"name": "Bad", "components": [{"key": k1}, {"key": k2}]},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert isinstance(detail, dict)
    assert detail["components"] is not None
    assert k2 in detail["components"]
    assert isinstance(detail["components"][k2], str)
    assert k1 not in detail["components"]


@pytest.mark.asyncio
async def test_create_merge_requires_two(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "a", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana A")
    resp = await client.post(
        "/api/v2/models/merge",
        json={"name": "Solo", "components": [{"key": k1}]},
    )
    assert resp.status_code == 400
    assert "at least 2" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_create_merge_rejects_missing_key(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "a", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana A")
    resp = await client.post(
        "/api/v2/models/merge",
        json={"name": "Ghost", "components": [{"key": k1}, {"key": "nope"}]},
    )
    assert resp.status_code == 400
    assert "No model with key" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_create_merge_rejects_non_sana(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "a", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana A")
    sd = await client.post(
        "/api/v2/models/install?source=org/sd",
        json={"name": "SD", "base": "sd-1", "source_type": "hf_repo_id"},
    )
    k2 = sd.json()["key"]
    resp = await client.post(
        "/api/v2/models/merge",
        json={"name": "Mixed", "components": [{"key": k1}, {"key": k2}]},
    )
    assert resp.status_code == 400
    assert "only SANA" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_create_merge_rejects_nested(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "a", ["a", "b"])
    d2 = make_fake_sana_dir(tmp_path, "b", ["a", "b"])
    d3 = make_fake_sana_dir(tmp_path, "c", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana A")
    k2 = await _install_sana(client, d2, "Sana B")
    k3 = await _install_sana(client, d3, "Sana C")
    merge = await client.post(
        "/api/v2/models/merge",
        json={"name": "Outer", "components": [{"key": k1}, {"key": k2}]},
    )
    merge_key = merge.json()["key"]
    resp = await client.post(
        "/api/v2/models/merge",
        json={"name": "Nested", "components": [{"key": merge_key}, {"key": k3}]},
    )
    assert resp.status_code == 400
    assert "nested" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_patch_quantization_on_merge_rejected(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "a", ["a", "b"])
    d2 = make_fake_sana_dir(tmp_path, "b", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana A")
    k2 = await _install_sana(client, d2, "Sana B")
    merge = await client.post(
        "/api/v2/models/merge",
        json={"name": "Blend", "components": [{"key": k1}, {"key": k2}]},
    )
    merge_key = merge.json()["key"]
    resp = await client.patch(f"/api/v2/models/{merge_key}", json={"quantization": "int8"})
    assert resp.status_code == 400
    assert "quantization" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Composed models (transformer override) — diffusers-ui-dox
# ---------------------------------------------------------------------------

def _make_override_sd(path, keys, prefix=""):
    import torch
    from pathlib import Path
    from safetensors.torch import save_file
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file({f"{prefix}{k}": torch.randn(2, 4) for k in keys}, str(path))
    return path


async def _create_override(client, base_key, transformer_path, name="Composed X"):
    return await client.post("/api/v2/models/override", json={
        "name": name, "base_key": base_key, "transformer_path": str(transformer_path),
    })


@pytest.mark.asyncio
async def test_create_override_happy(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "base", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana Base")
    sd = _make_override_sd(tmp_path / "trained.safetensors", ["a", "b"])

    resp = await _create_override(client, k1, sd)
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "Composed X"
    assert data["base"] == "sana"
    assert data["source"] == str(d1)          # copied from the base entry
    assert data["merge"] is None
    assert data["transformer_override"] == str(sd)
    assert data["override_missing"] is False
    assert data["quantization"] is None

    listing = await client.get("/api/v2/models/")
    row = next(m for m in listing.json()["models"] if m["key"] == data["key"])
    assert row["transformer_override"] == str(sd)
    # The base row itself is untouched by the composition.
    base_row = next(m for m in listing.json()["models"] if m["key"] == k1)
    assert base_row["transformer_override"] is None
    assert base_row["override_missing"] is False


@pytest.mark.asyncio
async def test_create_override_accepts_pipeline_prefixed_file(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "base", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana Base")
    sd = _make_override_sd(tmp_path / "full.safetensors", ["a", "b"], prefix="transformer.")
    assert (await _create_override(client, k1, sd)).status_code == 200


@pytest.mark.asyncio
async def test_override_rejects_unknown_base_key(client, tmp_path):
    sd = _make_override_sd(tmp_path / "trained.safetensors", ["a"])
    resp = await _create_override(client, "no-such-key", sd)
    assert resp.status_code == 400
    assert "No model with key" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_override_rejects_non_sana_base(client, tmp_path):
    resp = await client.post(
        "/api/v2/models/install?source=org/sd",
        json={"name": "SD", "base": "sd-1", "source_type": "hf_repo_id"},
    )
    k = resp.json()["key"]
    sd = _make_override_sd(tmp_path / "trained.safetensors", ["a"])
    resp = await _create_override(client, k, sd)
    assert resp.status_code == 400
    assert "only SANA" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_override_rejects_merge_base(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "a", ["a", "b"])
    d2 = make_fake_sana_dir(tmp_path, "b", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana A")
    k2 = await _install_sana(client, d2, "Sana B")
    merge = await client.post(
        "/api/v2/models/merge",
        json={"name": "Blend", "components": [{"key": k1}, {"key": k2}]},
    )
    sd = _make_override_sd(tmp_path / "trained.safetensors", ["a", "b"])
    resp = await _create_override(client, merge.json()["key"], sd)
    assert resp.status_code == 400
    assert "itself a merge" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_override_rejects_missing_file(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "base", ["a"])
    k1 = await _install_sana(client, d1, "Sana Base")
    resp = await _create_override(client, k1, tmp_path / "ghost.safetensors")
    assert resp.status_code == 400
    assert "not found" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_override_rejects_wrong_extension(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "base", ["a"])
    k1 = await _install_sana(client, d1, "Sana Base")
    ckpt = tmp_path / "trained.pt"
    ckpt.write_bytes(b"nope")
    resp = await _create_override(client, k1, ckpt)
    assert resp.status_code == 400
    assert ".safetensors" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_override_rejects_key_mismatch(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "base", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana Base")
    sd = _make_override_sd(tmp_path / "wrong.safetensors", ["a", "b", "c"])
    resp = await _create_override(client, k1, sd)
    assert resp.status_code == 400
    assert "does not match" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_patch_quantization_on_override_rejected(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "base", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana Base")
    sd = _make_override_sd(tmp_path / "trained.safetensors", ["a", "b"])
    created = await _create_override(client, k1, sd)
    key = created.json()["key"]

    resp = await client.patch(f"/api/v2/models/{key}", json={"quantization": "int8"})
    assert resp.status_code == 400
    assert "quantization" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_override_missing_surfaces_in_list(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "base", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana Base")
    sd = _make_override_sd(tmp_path / "trained.safetensors", ["a", "b"])
    key = (await _create_override(client, k1, sd)).json()["key"]

    sd.unlink()   # user moved/deleted the trained file after registration
    row = next(m for m in (await client.get("/api/v2/models/")).json()["models"]
               if m["key"] == key)
    assert row["override_missing"] is True
    assert row["transformer_override"] == str(sd)


# ---------------------------------------------------------------------------
# GET /safetensors — the Add Composed file picker (diffusers-ui-dox)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_safetensors_finds_and_labels_files(client, tmp_path):
    _make_override_sd(tmp_path / "run" / "full.safetensors", ["a"])
    _make_override_sd(tmp_path / "run" / "ck" / LORA_WEIGHTS_FILENAME, ["l"])
    (tmp_path / "run" / "readme.md").write_text("x")
    (tmp_path / ".cache_dir").mkdir()
    _make_override_sd(tmp_path / ".cache_dir" / "hidden.safetensors", ["h"])

    resp = await client.get(f"/api/v2/models/safetensors?path={tmp_path}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["path"] == str(tmp_path)
    by_name = {f["name"]: f for f in data["files"]}
    assert set(by_name) == {"full.safetensors", LORA_WEIGHTS_FILENAME}
    assert by_name["full.safetensors"]["kind"] == "checkpoint"
    assert by_name[LORA_WEIGHTS_FILENAME]["kind"] == "lora"


@pytest.mark.asyncio
async def test_list_safetensors_excludes_registered_overrides(client, tmp_path):
    d1 = make_fake_sana_dir(tmp_path, "base", ["a", "b"])
    k1 = await _install_sana(client, d1, "Sana Base")
    used = _make_override_sd(tmp_path / "run" / "used.safetensors", ["a", "b"])
    other = _make_override_sd(tmp_path / "run" / "other.safetensors", ["z"])
    await _create_override(client, k1, used)

    files = (await client.get(f"/api/v2/models/safetensors?path={tmp_path}")).json()["files"]
    paths = {f["path"] for f in files}
    assert str(used) not in paths        # now part of a composed model
    assert str(other) in paths           # still available


@pytest.mark.asyncio
async def test_list_safetensors_rejects_non_directory(client, tmp_path):
    resp = await client.get(f"/api/v2/models/safetensors?path={tmp_path / 'nope'}")
    assert resp.status_code == 400
    assert "Not a directory" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# VAE tiling (per-model)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_vae_tiling_defaults_to_false(client):
    resp = await client.post(
        "/api/v2/models/install?source=org/vae-default",
        json={"name": "Vae Default", "base": "sd-1", "source_type": "hf_repo_id"},
    )
    assert resp.status_code == 200
    assert resp.json()["vae_tiling"] is False


@pytest.mark.asyncio
async def test_install_with_vae_tiling_enabled(client):
    resp = await client.post(
        "/api/v2/models/install?source=org/vae-on",
        json={"name": "Vae On", "base": "sd-1", "source_type": "hf_repo_id",
              "vae_tiling": True},
    )
    assert resp.status_code == 200
    assert resp.json()["vae_tiling"] is True


@pytest.mark.asyncio
async def test_patch_vae_tiling(client):
    install = await client.post(
        "/api/v2/models/install?source=org/vae-patch",
        json={"name": "Vae Patch", "base": "sdxl", "source_type": "hf_repo_id"},
    )
    key = install.json()["key"]

    resp = await client.patch(f"/api/v2/models/{key}", json={"vae_tiling": True})
    assert resp.status_code == 200
    assert resp.json()["vae_tiling"] is True

    resp = await client.patch(f"/api/v2/models/{key}", json={"vae_tiling": False})
    assert resp.status_code == 200
    assert resp.json()["vae_tiling"] is False


@pytest.mark.asyncio
async def test_patch_vae_tiling_nonexistent_returns_404(client):
    resp = await client.patch("/api/v2/models/no-such-key", json={"vae_tiling": True})
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Compel (per-model prompt encoding)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_use_compel_defaults_to_true(client):
    resp = await client.post(
        "/api/v2/models/install?source=org/compel-default",
        json={"name": "Compel Default", "base": "sana", "source_type": "hf_repo_id"},
    )
    assert resp.status_code == 200
    assert resp.json()["use_compel"] is True


@pytest.mark.asyncio
async def test_install_with_use_compel_disabled(client):
    resp = await client.post(
        "/api/v2/models/install?source=org/compel-off",
        json={"name": "Compel Off", "base": "sana", "source_type": "hf_repo_id",
              "use_compel": False},
    )
    assert resp.status_code == 200
    assert resp.json()["use_compel"] is False


@pytest.mark.asyncio
async def test_patch_use_compel(client):
    install = await client.post(
        "/api/v2/models/install?source=org/compel-patch",
        json={"name": "Compel Patch", "base": "sana", "source_type": "hf_repo_id"},
    )
    key = install.json()["key"]

    resp = await client.patch(f"/api/v2/models/{key}", json={"use_compel": False})
    assert resp.status_code == 200
    assert resp.json()["use_compel"] is False

    resp = await client.patch(f"/api/v2/models/{key}", json={"use_compel": True})
    assert resp.status_code == 200
    assert resp.json()["use_compel"] is True


@pytest.mark.asyncio
async def test_patch_use_compel_nonexistent_returns_404(client):
    resp = await client.patch("/api/v2/models/no-such-key", json={"use_compel": False})
    assert resp.status_code == 404



# ── GET /bases (diffusers-ui-hrp.3: frontend's single source of truth) ─────

@pytest.mark.asyncio
async def test_bases_endpoint_returns_all_registered_bases(client):
    resp = await client.get("/api/v2/models/bases")
    assert resp.status_code == 200
    bases = resp.json()["bases"]
    from backend.model_registry.bases import BASE_SPECS
    assert [b["id"] for b in bases] == list(BASE_SPECS)


@pytest.mark.asyncio
async def test_bases_endpoint_row_fields(client):
    resp = await client.get("/api/v2/models/bases")
    rows = {b["id"]: b for b in resp.json()["bases"]}
    for base, spec in BASE_SPECS.items():
        row = rows[base]
        for field in ("id", "label", "badge_label", "install_hint", "name_patterns",
                      "default_steps", "default_cfg", "variant_defaults"):
            assert field in row, f"{base} missing {field}"
        assert row["label"] == spec.label
        caps = row["capabilities"]
        # camelCase keys matching frontend/bases.js
        for key in ("resolutionStep", "preview", "schedulerSwap", "stepCallback",
                    "compel", "cfgRescale", "img2img", "loras", "merges",
                    "quantization", "trainedNull"):
            assert key in caps, f"{base} capabilities missing {key}"
        assert caps["quantization"] == spec.capabilities.quantization
    assert rows["krea2"]["variant_defaults"] == [
        {"substring": "turbo", "steps": 8, "cfg": 0.0, "cfg_locked": True}]


@pytest.mark.asyncio
async def test_install_unknown_base_400(client):
    resp = await client.post(
        "/api/v2/models/install?source=org/x",
        json={"name": "M", "base": "not-a-base", "source_type": "hf_repo_id"},
    )
    assert resp.status_code == 400
    assert "not-a-base" in resp.json()["detail"]


# ── trained CFG null (y_embedding) provisioning — diffusers-ui-0p6 ───────────

import json as _json
import time as _time

import torch as _torch

from backend.config import settings as _settings
from backend.model_registry import null_embed as _null


@pytest.fixture
def null_dir(tmp_path, monkeypatch):
    """Provisioning target + a clean job registry."""
    root = tmp_path / "null_embeds"
    root.mkdir()
    monkeypatch.setattr(_settings, "sana_null_embeds_dir", root)
    _null.jobs.reset()
    return root


def _make_sana_dir(tmp_path, name: str, *, caption_channels: int = 16) -> str:
    """A local diffusers-shaped SANA dir + a raw .pth carrying the buffer."""
    from safetensors.torch import save_file as _save

    model_dir = tmp_path / name
    (model_dir / "transformer").mkdir(parents=True)
    (model_dir / "transformer" / "config.json").write_text(
        _json.dumps({"caption_channels": caption_channels}))
    (model_dir / "checkpoints").mkdir()
    y = _torch.randn(300, caption_channels)
    _torch.save({"state_dict": {"y_embedder.y_embedding": y,
                                "model.x": _torch.randn(8, 8)}},
                str(model_dir / "checkpoints" / f"{name}.pth"))
    return str(model_dir)


def _wait_job(source: str, timeout: float = 10.0) -> dict:
    deadline = _time.time() + timeout
    while _time.time() < deadline:
        job = _null.jobs.get(source)
        if job is not None and job.snapshot()["state"] != "running":
            return job.snapshot()
        _time.sleep(0.01)
    raise AssertionError(f"null-embed job for {source} never finished")


@pytest.mark.asyncio
async def test_null_embed_status_empty_registry(client, null_dir):
    """Needs the isolated sidecar dir: without it this reads whatever really
    exists in settings.sana_null_embeds_dir (the GPU host has one)."""
    resp = await client.get("/api/v2/models/sana-null-embed")
    assert resp.status_code == 200
    data = resp.json()
    assert data["items"] == [] and data["sidecars"] == []
    assert data["dir"].endswith("null_embeds")


@pytest.mark.asyncio
async def test_null_embed_status_lists_sana_models_only(client, tmp_path, null_dir):
    sana_dir = _make_sana_dir(tmp_path, "SanaStatus")
    sana_key = await _install_sana(client, sana_dir, "Sana Status")
    await client.post(
        "/api/v2/models/install?source=org/sdxl",
        json={"name": "Not Sana", "base": "sdxl", "source_type": "hf_repo_id"},
    )

    items = (await client.get("/api/v2/models/sana-null-embed")).json()["items"]

    assert [i["model_key"] for i in items] == [sana_key]
    probe = items[0]["probe"]
    assert probe["exists"] is False
    assert probe["caption_channels"] == 16
    assert probe["cached_pth"].endswith("SanaStatus.pth")


@pytest.mark.asyncio
async def test_null_embed_install_endpoint_writes_the_sidecar(client, tmp_path, null_dir):
    sana_dir = _make_sana_dir(tmp_path, "SanaInstall")
    key = await _install_sana(client, sana_dir, "Sana Install")

    resp = await client.post("/api/v2/models/sana-null-embed", json={"model_key": key})
    assert resp.status_code == 200
    assert resp.json()["started"] is True

    snap = _wait_job(sana_dir)
    assert snap["state"] == "done", snap
    assert snap["result"]["method"] == "cache"

    data = (await client.get("/api/v2/models/sana-null-embed")).json()
    assert data["items"][0]["probe"]["exists"] is True
    assert [s["stem"] for s in data["sidecars"]] == ["SanaInstall"]


@pytest.mark.asyncio
async def test_null_embed_install_is_idempotent_over_api(client, tmp_path, null_dir):
    sana_dir = _make_sana_dir(tmp_path, "SanaTwice")
    key = await _install_sana(client, sana_dir, "Sana Twice")
    await client.post("/api/v2/models/sana-null-embed", json={"model_key": key})
    _wait_job(sana_dir)
    before = (null_dir / "SanaTwice.safetensors").read_bytes()

    await client.post("/api/v2/models/sana-null-embed", json={"model_key": key})
    assert _wait_job(sana_dir)["result"]["method"] == "already-present"
    assert (null_dir / "SanaTwice.safetensors").read_bytes() == before


@pytest.mark.asyncio
async def test_null_embed_install_rejects_duplicate_jobs(client, tmp_path, null_dir):
    sana_dir = _make_sana_dir(tmp_path, "SanaBusy")
    key = await _install_sana(client, sana_dir, "Sana Busy")
    _null.jobs._jobs[sana_dir] = _null.Job(source=sana_dir)   # pretend it's running

    resp = await client.post("/api/v2/models/sana-null-embed", json={"model_key": key})
    assert resp.status_code == 409


@pytest.mark.asyncio
async def test_null_embed_install_reports_failure_to_the_ui(client, tmp_path, null_dir):
    model_dir = tmp_path / "SanaNothing"    # no .pth anywhere
    model_dir.mkdir()
    key = await _install_sana(client, str(model_dir), "Sana Nothing")

    resp = await client.post("/api/v2/models/sana-null-embed", json={"model_key": key})
    assert resp.status_code == 200
    snap = _wait_job(str(model_dir))
    assert snap["state"] == "error"
    assert "pth_path" in snap["error"]
    # and the status endpoint surfaces the same failure
    items = (await client.get("/api/v2/models/sana-null-embed")).json()["items"]
    assert items[0]["job"]["state"] == "error"


@pytest.mark.asyncio
async def test_null_embed_install_validates_input(client, null_dir):
    assert (await client.post("/api/v2/models/sana-null-embed", json={})).status_code == 400
    resp = await client.post("/api/v2/models/sana-null-embed",
                             json={"model_key": "no-such-key"})
    assert resp.status_code == 404
