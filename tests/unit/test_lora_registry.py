"""Unit tests for backend/model_registry/lora_registry.py"""
from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from backend.model_registry.lora_registry import LoraNotFoundError, LoraRegistry
from backend.model_registry.scanner import LORA_WEIGHTS_FILENAME


def _make_lora_file(path, key="lora_transformer_blocks.0.attn1.to_q.lora_A.weight"):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({key: torch.zeros(2, 2)}, str(path))
    return path


def test_register_folder_in_place_without_copying(tmp_path):
    lora_dir = tmp_path / "external" / "my_style"
    weights = _make_lora_file(lora_dir / LORA_WEIGHTS_FILENAME)
    reg = LoraRegistry(tmp_path / "loras.json")

    entry = reg.register(lora_dir)
    assert entry.name == "my_style"
    assert entry.filename == LORA_WEIGHTS_FILENAME
    assert entry.path == str(weights.resolve())
    assert entry.base_models == ["sana"]
    assert not (tmp_path / "loras").exists()


def test_register_single_file_with_custom_name(tmp_path):
    weights = _make_lora_file(tmp_path / "external" / "raw_weights.safetensors")
    reg = LoraRegistry(tmp_path / "loras.json")

    entry = reg.register(weights, name="My Pretty Name")
    assert entry.name == "My Pretty Name"
    assert entry.filename == "raw_weights.safetensors"
    assert entry.path == str(weights.resolve())


def test_register_is_idempotent_by_path(tmp_path):
    lora_dir = tmp_path / "external" / "style_a"
    _make_lora_file(lora_dir / LORA_WEIGHTS_FILENAME)
    reg = LoraRegistry(tmp_path / "loras.json")

    first = reg.register(lora_dir)
    second = reg.register(lora_dir, name="Different Name")
    assert second.key == first.key
    assert len(reg.all()) == 1


def test_rename_persists_and_does_not_rename_disk_file(tmp_path):
    weights = _make_lora_file(tmp_path / "external" / "orig.safetensors")
    json_path = tmp_path / "loras.json"
    reg = LoraRegistry(json_path)
    entry = reg.register(weights)

    updated = reg.rename(entry.key, "Renamed LoRA")
    assert updated.name == "Renamed LoRA"
    assert updated.path == str(weights.resolve())
    assert weights.is_file()

    # Reload from disk
    reloaded = LoraRegistry(json_path)
    assert reloaded.get(entry.key).name == "Renamed LoRA"


def test_rename_rejects_blank_or_missing(tmp_path):
    weights = _make_lora_file(tmp_path / "external" / "orig.safetensors")
    reg = LoraRegistry(tmp_path / "loras.json")
    entry = reg.register(weights)

    with pytest.raises(ValueError):
        reg.rename(entry.key, "   ")
    with pytest.raises(LoraNotFoundError):
        reg.rename("nonexistent", "New Name")


def test_delete_deregisters_without_removing_disk_file(tmp_path):
    weights = _make_lora_file(tmp_path / "external" / "keep_me.safetensors")
    json_path = tmp_path / "loras.json"
    reg = LoraRegistry(json_path)
    entry = reg.register(weights)

    reg.delete(entry.key)
    assert reg.get(entry.key) is None
    assert reg.all() == []
    assert weights.is_file()

    with pytest.raises(LoraNotFoundError):
        reg.delete(entry.key)


def test_legacy_dir_migrated_once_and_deleted_entries_stay_gone(tmp_path):
    legacy_dir = tmp_path / "loras"
    legacy_file = _make_lora_file(legacy_dir / "old_lora.safetensors")
    json_path = tmp_path / "loras.json"

    reg = LoraRegistry(json_path, legacy_dir=legacy_dir)
    entries = reg.all()
    assert len(entries) == 1
    assert entries[0].name == "old_lora"
    assert entries[0].path == str(legacy_file.resolve())

    # Deregister it — disk file stays, and a subsequent reload must NOT re-import it
    reg.delete(entries[0].key)
    assert legacy_file.is_file()

    reg2 = LoraRegistry(json_path, legacy_dir=legacy_dir)
    assert reg2.all() == []


def test_resolve_path_supports_uuid_filename_and_name(tmp_path):
    weights = _make_lora_file(tmp_path / "external" / "file_a.safetensors")
    reg = LoraRegistry(tmp_path / "loras.json")
    entry = reg.register(weights, name="Friendly A")

    assert reg.resolve_path(entry.key) == weights.resolve()
    assert reg.resolve_path("file_a.safetensors") == weights.resolve()
    assert reg.resolve_path("Friendly A") == weights.resolve()
    assert reg.resolve_path("unknown") is None


def test_register_with_explicit_base_override_and_validation(tmp_path):
    weights = _make_lora_file(
        tmp_path / "external" / "generic.safetensors",
        key="layers.0.linear.lora_A.weight",
    )
    reg = LoraRegistry(tmp_path / "loras.json")

    with pytest.raises(ValueError):
        reg.register(weights, base="not_a_real_base")

    entry = reg.register(weights, base="zimage")
    assert entry.base_models == ["zimage"]
    assert entry.name == "generic"
