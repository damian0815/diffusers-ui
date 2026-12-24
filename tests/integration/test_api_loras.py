"""Integration tests for /api/v1/loras/* endpoints."""
import pytest
import torch
from safetensors.torch import save_file


def _make_lora_folder(root, name):
    """Create root/<name>/pytorch_lora_weights.safetensors with a tiny tensor."""
    from backend.model_registry.scanner import LORA_WEIGHTS_FILENAME
    lora_dir = root / name
    lora_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {"lora_transformer_blocks.0.attn1.to_q.lora_A.weight": torch.zeros(2, 2)},
        str(lora_dir / LORA_WEIGHTS_FILENAME),
    )
    return lora_dir


@pytest.mark.asyncio
async def test_list_loras_empty(client):
    resp = await client.get("/api/v1/loras/")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_install_lora_from_folder_in_place_without_copying(client, tmp_path):
    from backend.config import settings
    from backend.model_registry.scanner import LORA_WEIGHTS_FILENAME

    lora_dir = _make_lora_folder(tmp_path / "external", "my_lora")
    resp = await client.post("/api/v1/loras/install", json={"source": str(lora_dir)})
    assert resp.status_code == 200
    data = resp.json()
    assert data["key"]
    assert data["name"] == "my_lora"
    assert data["filename"] == LORA_WEIGHTS_FILENAME
    assert data["path"] == str((lora_dir / LORA_WEIGHTS_FILENAME).resolve())
    assert data["base_models"] == ["sana"]
    assert data["files_missing"] is False
    # Must NOT redundantly copy into settings.loras_dir
    assert not settings.loras_dir.exists()

    listed = await client.get("/api/v1/loras/")
    assert len(listed.json()) == 1
    assert listed.json()[0]["key"] == data["key"]


@pytest.mark.asyncio
async def test_install_lora_idempotent(client, tmp_path):
    lora_dir = _make_lora_folder(tmp_path / "external", "detail_lora")
    first = await client.post("/api/v1/loras/install", json={"source": str(lora_dir)})
    second = await client.post("/api/v1/loras/install", json={"source": str(lora_dir)})
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["key"] == second.json()["key"]
    assert first.json()["path"] == second.json()["path"]


@pytest.mark.asyncio
async def test_rename_lora_updates_display_name_only(client, tmp_path):
    from backend.model_registry.scanner import LORA_WEIGHTS_FILENAME

    lora_dir = _make_lora_folder(tmp_path / "external", "raw_folder_name")
    weights = lora_dir / LORA_WEIGHTS_FILENAME
    created = (await client.post("/api/v1/loras/install", json={"source": str(lora_dir)})).json()

    resp = await client.patch(f"/api/v1/loras/{created['key']}", json={"name": "Pretty Display Name"})
    assert resp.status_code == 200
    updated = resp.json()
    assert updated["key"] == created["key"]
    assert updated["name"] == "Pretty Display Name"
    assert updated["path"] == str(weights.resolve())
    assert weights.is_file()

    # Blank name rejected with 400
    blank = await client.patch(f"/api/v1/loras/{created['key']}", json={"name": "   "})
    assert blank.status_code == 400

    # Unknown key returns 404
    missing = await client.patch("/api/v1/loras/no-such-key", json={"name": "X"})
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_delete_lora_deregisters_without_deleting_files(client, tmp_path):
    from backend.model_registry.scanner import LORA_WEIGHTS_FILENAME

    lora_dir = _make_lora_folder(tmp_path / "external", "keep_on_disk")
    weights = lora_dir / LORA_WEIGHTS_FILENAME
    created = (await client.post("/api/v1/loras/install", json={"source": str(lora_dir)})).json()

    resp = await client.delete(f"/api/v1/loras/{created['key']}")
    assert resp.status_code == 200
    assert resp.json() == {"deleted": created["key"]}
    assert (await client.get("/api/v1/loras/")).json() == []
    assert weights.is_file()

    # Deleting again returns 404
    again = await client.delete(f"/api/v1/loras/{created['key']}")
    assert again.status_code == 404


@pytest.mark.asyncio
async def test_list_loras_flags_missing_files(client, tmp_path):
    from backend.model_registry.scanner import LORA_WEIGHTS_FILENAME

    lora_dir = _make_lora_folder(tmp_path / "external", "vanishing_lora")
    weights = lora_dir / LORA_WEIGHTS_FILENAME
    await client.post("/api/v1/loras/install", json={"source": str(lora_dir)})
    weights.unlink()

    listed = (await client.get("/api/v1/loras/")).json()
    assert len(listed) == 1
    assert listed[0]["files_missing"] is True


@pytest.mark.asyncio
async def test_install_lora_missing_source_returns_404(client):
    resp = await client.post(
        "/api/v1/loras/install", json={"source": "/does/not/exist"}
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_scan_local_dir_returns_lora_candidates(client, tmp_path):
    _make_lora_folder(tmp_path, "style_lora")
    resp = await client.get(f"/api/v2/models/scan_local_dir?path={tmp_path}")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["candidates"]) == 1
    candidate = data["candidates"][0]
    assert candidate["kind"] == "lora"
    assert candidate["name"] == "style_lora"
