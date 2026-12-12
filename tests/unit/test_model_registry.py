"""Unit tests for backend/model_registry/registry.py"""
import pytest
from pathlib import Path
from backend.model_registry.registry import ModelRegistry, ModelNotFoundError, ModelMergeError
from backend.domain import ModelEntry, MergeComponent


@pytest.fixture
def registry(tmp_path):
    return ModelRegistry(tmp_path / "models.json")


def make_entry(key="k1", name="My Model", base="sd-2",
               source="org/repo", source_type="hf_repo_id") -> ModelEntry:
    return ModelEntry(key=key, name=name, base=base,
                      source=source, source_type=source_type)


def make_sana_entry(key, name, source="org/sana", source_type="hf_repo_id",
                    hf_api_key=None) -> ModelEntry:
    return ModelEntry(key=key, name=name, base="sana",
                      source=source, source_type=source_type,
                      hf_api_key=hf_api_key)


def test_empty_registry_returns_empty_list(registry):
    assert registry.all() == []


def test_add_and_retrieve(registry):
    entry = make_entry()
    registry.add(entry)
    assert registry.get("k1").name == "My Model"


def test_get_nonexistent_returns_none(registry):
    assert registry.get("nope") is None


def test_all_returns_all_entries(registry):
    registry.add(make_entry("k1", "M1"))
    registry.add(make_entry("k2", "M2"))
    names = {e.name for e in registry.all()}
    assert names == {"M1", "M2"}


def test_rename(registry):
    registry.add(make_entry())
    registry.rename("k1", "New Name")
    assert registry.get("k1").name == "New Name"


def test_rename_nonexistent_raises(registry):
    with pytest.raises(ModelNotFoundError):
        registry.rename("nope", "X")


def test_delete(registry):
    registry.add(make_entry())
    registry.delete("k1")
    assert registry.get("k1") is None


def test_delete_nonexistent_raises(registry):
    with pytest.raises(ModelNotFoundError):
        registry.delete("nope")


def test_persists_across_instances(tmp_path):
    path = tmp_path / "models.json"
    r1 = ModelRegistry(path)
    r1.add(ModelEntry(key="k1", name="Persist", base="sd-2",
                      source="org/repo", source_type="hf_repo_id"))
    r2 = ModelRegistry(path)
    assert r2.get("k1").name == "Persist"


def test_register_new_generates_uuid(tmp_path):
    r = ModelRegistry(tmp_path / "m.json")
    entry = r.register_new(name="Test", base="sd-1", source="a/b",
                           source_type="hf_repo_id")
    assert len(entry.key) == 36  # UUID format
    assert r.get(entry.key) is not None


# ---------------------------------------------------------------------------
# VAE tiling tests
# ---------------------------------------------------------------------------

def test_vae_tiling_defaults_to_false(registry):
    entry = registry.add(make_entry())
    assert entry.vae_tiling is False


def test_register_new_sets_vae_tiling(tmp_path):
    r = ModelRegistry(tmp_path / "m.json")
    entry = r.register_new(name="Test", base="sana", source="a/b",
                           source_type="hf_repo_id", vae_tiling=True)
    assert entry.vae_tiling is True


def test_update_vae_tiling(registry):
    registry.add(make_entry())
    registry.update_vae_tiling("k1", True)
    assert registry.get("k1").vae_tiling is True
    registry.update_vae_tiling("k1", False)
    assert registry.get("k1").vae_tiling is False


def test_update_vae_tiling_nonexistent_raises(registry):
    with pytest.raises(ModelNotFoundError):
        registry.update_vae_tiling("nope", True)


def test_vae_tiling_persists_across_instances(tmp_path):
    path = tmp_path / "models.json"
    r1 = ModelRegistry(path)
    r1.add(make_entry())
    r1.update_vae_tiling("k1", True)
    r2 = ModelRegistry(path)
    assert r2.get("k1").vae_tiling is True


# ---------------------------------------------------------------------------
# Compel (per-model prompt encoding) tests
# ---------------------------------------------------------------------------

def test_use_compel_defaults_to_true(registry):
    entry = registry.add(make_entry())
    assert entry.use_compel is True


def test_use_compel_defaults_to_true_for_legacy_entries(registry):
    # An entry missing the key (old models.json) must load with the default ON.
    entry = ModelEntry(**{
        "key": "legacy", "name": "Legacy", "base": "sana",
        "source": "org/sana", "source_type": "hf_repo_id",
    })
    registry.add(entry)
    assert registry.get("legacy").use_compel is True


def test_register_new_sets_use_compel(tmp_path):
    r = ModelRegistry(tmp_path / "m.json")
    entry = r.register_new(name="Test", base="sana", source="a/b",
                           source_type="hf_repo_id", use_compel=False)
    assert entry.use_compel is False


def test_update_use_compel(registry):
    registry.add(make_entry())
    registry.update_use_compel("k1", False)
    assert registry.get("k1").use_compel is False
    registry.update_use_compel("k1", True)
    assert registry.get("k1").use_compel is True


def test_update_use_compel_nonexistent_raises(registry):
    with pytest.raises(ModelNotFoundError):
        registry.update_use_compel("nope", False)


def test_use_compel_persists_across_instances(tmp_path):
    path = tmp_path / "models.json"
    r1 = ModelRegistry(path)
    r1.add(make_entry())
    r1.update_use_compel("k1", False)
    r2 = ModelRegistry(path)
    assert r2.get("k1").use_compel is False


def test_add_merge_defaults_use_compel_to_true(registry):
    registry.add(make_sana_entry("k1", "Sana A"))
    registry.add(make_sana_entry("k2", "Sana B"))
    merged = registry.add_merge("Blend", [("k1", 1.0), ("k2", 1.0)])
    assert merged.use_compel is True


# ---------------------------------------------------------------------------
# Merge model tests
# ---------------------------------------------------------------------------

def test_add_merge_creates_entry(registry):
    k1 = registry.add(make_sana_entry("k1", "Sana A", hf_api_key="secret"))
    k2 = registry.add(make_sana_entry("k2", "Sana B"))
    merged = registry.add_merge("Blend", [("k1", 1.0), ("k2", 2.0)])
    assert merged.base == "sana"
    assert merged.source == "org/sana"
    assert merged.source_type == "hf_repo_id"
    assert merged.hf_api_key == "secret"
    assert merged.quantization is None
    assert isinstance(merged.merge, list)
    assert len(merged.merge) == 2
    assert all(isinstance(c, MergeComponent) for c in merged.merge)
    assert [c.key for c in merged.merge] == ["k1", "k2"]
    assert [c.weight for c in merged.merge] == [1.0, 2.0]
    assert registry.get(merged.key) is merged


def test_merge_persists_across_instances(tmp_path):
    path = tmp_path / "models.json"
    r1 = ModelRegistry(path)
    r1.add(make_sana_entry("k1", "A"))
    r1.add(make_sana_entry("k2", "B"))
    merged = r1.add_merge("Blend", [("k1", 1.0), ("k2", 1.5)])
    r2 = ModelRegistry(path)
    restored = r2.get(merged.key)
    assert restored.merge is not None
    assert all(isinstance(c, MergeComponent) for c in restored.merge)
    assert restored.merge[1].weight == 1.5


def test_merge_requires_at_least_two(registry):
    registry.add(make_sana_entry("k1", "A"))
    with pytest.raises(ModelMergeError):
        registry.add_merge("Blend", [("k1", 1.0)])


def test_merge_rejects_missing_key(registry):
    registry.add(make_sana_entry("k1", "A"))
    with pytest.raises(ModelMergeError, match="No model with key"):
        registry.add_merge("Blend", [("k1", 1.0), ("nope", 1.0)])


def test_merge_rejects_non_sana(registry):
    registry.add(make_sana_entry("k1", "A"))
    registry.add(make_entry("k2", "SD", base="sd-1"))
    with pytest.raises(ModelMergeError, match="only SANA"):
        registry.add_merge("Blend", [("k1", 1.0), ("k2", 1.0)])


def test_merge_rejects_nested(registry):
    k1 = registry.add(make_sana_entry("k1", "A"))
    k2 = registry.add(make_sana_entry("k2", "B"))
    merged = registry.add_merge("Blend", [("k1", 1.0), ("k2", 1.0)])
    with pytest.raises(ModelMergeError, match="nested"):
        registry.add_merge("Nested", [(merged.key, 1.0), ("k1", 1.0)])


@pytest.mark.parametrize("bad_weight", [0, -1])
def test_merge_rejects_non_positive_weight(registry, bad_weight):
    registry.add(make_sana_entry("k1", "A"))
    registry.add(make_sana_entry("k2", "B"))
    with pytest.raises(ModelMergeError, match="positive"):
        registry.add_merge("Blend", [("k1", 1.0), ("k2", bad_weight)])


# ---------------------------------------------------------------------------
# Composed model tests (transformer_override) — diffusers-ui-dox
# ---------------------------------------------------------------------------

def test_transformer_override_defaults_to_none(registry):
    entry = registry.add(make_sana_entry("k1", "A"))
    assert entry.transformer_override is None


def test_legacy_models_json_without_override_field_loads(tmp_path):
    """An old models.json (no transformer_override key) must round-trip."""
    import json
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"k1": {
        "key": "k1", "name": "Legacy", "base": "sana",
        "source": "org/sana", "source_type": "hf_repo_id",
    }}))
    r = ModelRegistry(path)
    assert r.get("k1").transformer_override is None
    r.add(make_sana_entry("k2", "New"))          # write-back keeps the old entry
    assert ModelRegistry(path).get("k1").transformer_override is None


def test_register_override_copies_base_entry(registry):
    base = registry.add(ModelEntry(key="k1", name="Sana Base", base="sana",
                                   source="/models/sana", source_type="local_path",
                                   hf_api_key="tok", vae_tiling=True, use_compel=False))
    composed = registry.register_override("My Fine-tune", base, "/w/trained.safetensors")
    assert composed.key != base.key
    assert composed.name == "My Fine-tune"
    assert composed.base == "sana"
    assert composed.source == "/models/sana"
    assert composed.source_type == "local_path"
    assert composed.hf_api_key == "tok"
    assert composed.vae_tiling is True
    assert composed.use_compel is False
    assert composed.quantization is None          # never copied (incompatible)
    assert composed.merge is None
    assert composed.transformer_override == "/w/trained.safetensors"
    assert registry.get(composed.key) is composed


def test_register_override_survives_base_deletion(registry):
    base = registry.add(make_sana_entry("k1", "A"))
    composed = registry.register_override("C", base, "/x.safetensors")
    registry.delete("k1")
    assert registry.get(composed.key).transformer_override == "/x.safetensors"


def test_register_override_rejects_non_sana(registry):
    other = registry.add(make_entry("k2", "SD", base="sd-1"))
    with pytest.raises(ModelMergeError, match="only SANA"):
        registry.register_override("C", other, "/x.safetensors")


def test_register_override_rejects_merge_base(registry):
    k1 = registry.add(make_sana_entry("k1", "A"))
    k2 = registry.add(make_sana_entry("k2", "B"))
    merged = registry.add_merge("Blend", [(k1.key, 1.0), (k2.key, 1.0)])
    with pytest.raises(ModelMergeError, match="itself a merge"):
        registry.register_override("C", merged, "/x.safetensors")


def test_override_persists_across_instances(tmp_path):
    path = tmp_path / "models.json"
    r1 = ModelRegistry(path)
    base = r1.add(make_sana_entry("k1", "A"))
    composed = r1.register_override("C", base, "/x.safetensors")
    r2 = ModelRegistry(path)
    restored = r2.get(composed.key)
    assert restored.transformer_override == "/x.safetensors"
    assert restored.merge is None

