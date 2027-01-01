"""Unit tests for model aliasing, HF IDs, and per-remote-GPU source overrides."""
from __future__ import annotations

import json
import pytest
import httpx

from backend.domain import (
    ModelEntry,
    QueueItem,
    RemoteModelSource,
    infer_source_type,
    make_params,
)
from backend.model_registry.registry import (
    ModelAliasConflictError,
    ModelRegistry,
)
from backend.render_backend.pool import (
    RemotePoolBackend,
    RenderBackendRegistry,
    _model_entry_to_payload,
)
from backend.render_backend.protocol import BatchCompletedEvent


# ---------------------------------------------------------------------------
# Domain normalization & helpers
# ---------------------------------------------------------------------------

def test_infer_source_type():
    assert infer_source_type("/mnt/models/zimage") == "local_path"
    assert infer_source_type("~/models/sana") == "local_path"
    assert infer_source_type("./local_model") == "local_path"
    assert infer_source_type("C:\\models\\sdxl") == "local_path"
    assert infer_source_type("Tongyi-MAI/Z-Image-Turbo") == "hf_repo_id"


def test_model_entry_normalizes_aliases_hf_id_and_remote_sources():
    entry = ModelEntry(
        key="uuid-1",
        name="Z-Image Turbo",
        base="zimage",
        source="/local/zimage",
        source_type="local_path",
        aliases=["  zimage ", "ZIMAGE", "", "z-turbo"],
        hf_id="  Tongyi-MAI/Z-Image-Turbo  ",
        remote_sources={
            "gpu-1": "/mnt/fast/zimage",
            "gpu-2": {"source": "Tongyi-MAI/Z-Image-Turbo"},
            "gpu-3": {"source": ""},
        },
    )
    assert entry.aliases == ["zimage", "z-turbo"]
    assert entry.hf_id == "Tongyi-MAI/Z-Image-Turbo"
    assert entry.effective_hf_id == "Tongyi-MAI/Z-Image-Turbo"
    assert set(entry.remote_sources.keys()) == {"gpu-1", "gpu-2"}
    assert entry.remote_sources["gpu-1"] == RemoteModelSource(
        source="/mnt/fast/zimage", source_type="local_path"
    )
    assert entry.remote_sources["gpu-2"] == RemoteModelSource(
        source="Tongyi-MAI/Z-Image-Turbo", source_type="hf_repo_id"
    )
    assert entry.source_for_backend("gpu-1") == ("/mnt/fast/zimage", "local_path")
    assert entry.source_for_backend("gpu-2") == ("Tongyi-MAI/Z-Image-Turbo", "hf_repo_id")
    assert entry.source_for_backend("gpu-unknown") == ("/local/zimage", "local_path")


def test_effective_hf_id_falls_back_to_hf_source():
    hf_entry = ModelEntry(
        key="k1",
        name="SDXL",
        base="sdxl",
        source="stabilityai/stable-diffusion-xl-base-1.0",
        source_type="hf_repo_id",
    )
    assert hf_entry.effective_hf_id == "stabilityai/stable-diffusion-xl-base-1.0"

    local_entry = ModelEntry(
        key="k2",
        name="Local SDXL",
        base="sdxl",
        source="/data/sdxl",
        source_type="local_path",
    )
    assert local_entry.effective_hf_id is None


# ---------------------------------------------------------------------------
# ModelRegistry.resolve / resolve_any / persistence / conflicts
# ---------------------------------------------------------------------------

def test_registry_resolve_precedence_and_case_insensitivity(tmp_path):
    reg = ModelRegistry(tmp_path / "models.json")
    m1 = reg.register_new(
        name="Z-Image Turbo",
        base="zimage",
        source="/data/models/zimage",
        source_type="local_path",
        aliases=["zimage", "remote-uuid-999"],
        hf_id="Tongyi-MAI/Z-Image-Turbo",
    )
    m2 = reg.register_new(
        name="SDXL Base",
        base="sdxl",
        source="stabilityai/stable-diffusion-xl-base-1.0",
        source_type="hf_repo_id",
        aliases=["sdxl"],
    )

    assert reg.resolve(m1.key) is m1
    assert reg.resolve("zimage") is m1
    assert reg.resolve("ZIMAGE") is m1
    assert reg.resolve("remote-uuid-999") is m1
    assert reg.resolve("Z-Image Turbo") is m1
    assert reg.resolve("z-image turbo") is m1
    assert reg.resolve("Tongyi-MAI/Z-Image-Turbo") is m1
    assert reg.resolve("tongyi-mai/z-image-turbo") is m1
    assert reg.resolve("/data/models/zimage") is m1
    assert reg.resolve("stabilityai/stable-diffusion-xl-base-1.0") is m2
    assert reg.resolve("nonexistent") is None
    assert reg.resolve("") is None
    assert reg.resolve(None) is None

    # resolve_any tries candidates in order
    assert reg.resolve_any("unknown-uuid", "Z-Image Turbo") is m1
    assert reg.resolve_any("sdxl", "Z-Image Turbo") is m2


def test_registry_alias_conflict_rejected(tmp_path):
    reg = ModelRegistry(tmp_path / "models.json")
    m1 = reg.register_new(
        name="Model One",
        base="sd-1",
        source="org/m1",
        source_type="hf_repo_id",
        aliases=["shared-slug"],
    )
    m2 = reg.register_new(
        name="Model Two",
        base="sd-1",
        source="org/m2",
        source_type="hf_repo_id",
    )

    with pytest.raises(ModelAliasConflictError):
        reg.update_aliases(m2.key, ["SHARED-SLUG"])

    # Colliding with another model's UUID key is also rejected
    with pytest.raises(ModelAliasConflictError):
        reg.update_aliases(m2.key, [m1.key])

    # Updating the same model with its own existing alias is allowed
    reg.update_aliases(m1.key, ["shared-slug", "m1-alt"])
    assert reg.get(m1.key).aliases == ["shared-slug", "m1-alt"]


def test_aliases_hf_id_and_remote_sources_persist_across_reload(tmp_path):
    path = tmp_path / "models.json"
    reg1 = ModelRegistry(path)
    entry = reg1.register_new(
        name="SANA 1.5",
        base="sana",
        source="Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        source_type="hf_repo_id",
        aliases=["sana15", "foreign-uuid-abc"],
        hf_id="Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        remote_sources={"gpu-box-1": "/root/models/sana15"},
    )

    reg2 = ModelRegistry(path)
    loaded = reg2.get(entry.key)
    assert loaded is not None
    assert loaded.aliases == ["sana15", "foreign-uuid-abc"]
    assert loaded.hf_id == "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers"
    assert loaded.source_for_backend("gpu-box-1") == ("/root/models/sana15", "local_path")
    assert reg2.resolve("sana15").key == entry.key


# ---------------------------------------------------------------------------
# RemotePoolBackend per-backend source override dispatch
# ---------------------------------------------------------------------------

def test_model_entry_to_payload_applies_backend_override():
    entry = ModelEntry(
        key="uuid-z",
        name="Z-Image Turbo",
        base="zimage",
        source="Tongyi-MAI/Z-Image-Turbo",
        source_type="hf_repo_id",
        remote_sources={"gpu-local": "/srv/models/z-image-turbo"},
    )
    p_override = _model_entry_to_payload(entry, backend_id="gpu-local")
    assert p_override["key"] == "uuid-z"
    assert p_override["source"] == "/srv/models/z-image-turbo"
    assert p_override["source_type"] == "local_path"

    p_default = _model_entry_to_payload(entry, backend_id="gpu-other")
    assert p_default["key"] == "uuid-z"
    assert p_default["source"] == "Tongyi-MAI/Z-Image-Turbo"
    assert p_default["source_type"] == "hf_repo_id"


@pytest.mark.asyncio
async def test_remote_pool_sends_per_backend_override_on_failover(tmp_path):
    """GPU A receives its local path override; on 404 failover GPU B receives the HF ID."""
    reg = RenderBackendRegistry(tmp_path / "render_backends.json")
    gpu_a = reg.add(name="GPU A", url="http://gpu-a.test", backend_id="gpu-a")
    gpu_b = reg.add(name="GPU B", url="http://gpu-b.test", backend_id="gpu-b")

    entry = ModelEntry(
        key="uuid-m",
        name="Z-Image Turbo",
        base="zimage",
        source="Tongyi-MAI/Z-Image-Turbo",
        source_type="hf_repo_id",
        remote_sources={
            gpu_a.id: RemoteModelSource("/mnt/gpu-a/zimage", "local_path"),
        },
    )

    seen_models: dict[str, dict] = {}

    def make_client(cfg):
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/assets/check":
                return httpx.Response(200, json={"present": [], "missing": []})
            if request.url.path == "/render/batch":
                body = json.loads(request.content.decode("utf-8"))
                seen_models[cfg.id] = body["model"]
                if cfg.id == gpu_a.id:
                    return httpx.Response(
                        404,
                        json={"detail": {"error": "model_unavailable", "message": "not found"}},
                    )
                ndjson = (
                    json.dumps({
                        "type": "completed",
                        "elapsed_seconds": 0.5,
                        "images": [
                            {
                                "item_id": 1,
                                "image_b64": "",
                                "width": 512,
                                "height": 512,
                            }
                        ],
                    })
                    + "\n"
                )
                return httpx.Response(200, content=ndjson.encode("utf-8"))
            return httpx.Response(404)

        return httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url=cfg.normalized_url(),
        )

    pool = RemotePoolBackend(registry=reg, client_factory=make_client)
    item = QueueItem(item_id=1, params=make_params(model_key=entry.key))

    events = [ev async for ev in pool.render_batch([item], entry)]
    assert any(isinstance(ev, BatchCompletedEvent) for ev in events)
    assert seen_models[gpu_a.id]["source"] == "/mnt/gpu-a/zimage"
    assert seen_models[gpu_a.id]["source_type"] == "local_path"
    assert seen_models[gpu_a.id]["key"] == entry.key
    assert seen_models[gpu_b.id]["source"] == "Tongyi-MAI/Z-Image-Turbo"
    assert seen_models[gpu_b.id]["source_type"] == "hf_repo_id"
    assert seen_models[gpu_b.id]["key"] == entry.key
