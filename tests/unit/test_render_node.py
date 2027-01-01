"""Unit/ASGI tests for the standalone remote render node server (tqm.3)."""
from __future__ import annotations

import base64
import hashlib
import json

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image as PILImage

from backend.render_backend.protocol import (
    BatchCancelledEvent,
    BatchCompletedEvent,
    BatchProcessingEvent,
    CompletedGeneration,
    ModelLoadingEvent,
    PreviewFrameEvent,
)
from backend.render_node.app import create_render_node_app
from backend.render_node.gpu import GpuStatus


class _StubRenderBackend:
    def __init__(self) -> None:
        self.loaded_model_key: str | None = None
        self.max_batch_size: int = 0
        self.probe_batch_size: int = 2
        self.vae_slicing: bool = False
        self.cancel_called: bool = False
        self.last_model_entry = None

    def set_max_batch_size(self, n: int) -> None:
        self.max_batch_size = n

    def set_vae_slicing(self, enabled: bool) -> None:
        self.vae_slicing = enabled

    def save_batch_state(self) -> None:
        pass

    def load_batch_state(self) -> None:
        pass

    async def get_max_batch_size(self, pixel_area: int, model_entry=None) -> int:
        return 3

    async def render_batch(self, batch, model_entry):
        self.last_model_entry = model_entry
        self.loaded_model_key = model_entry.key
        yield ModelLoadingEvent(model_key=model_entry.key, model_name=model_entry.name)
        yield BatchProcessingEvent(item_ids=[i.item_id for i in batch])
        if self.cancel_called:
            yield BatchCancelledEvent()
            return
        yield PreviewFrameEvent(
            item_id=batch[0].item_id,
            step=1,
            total_steps=4,
            jpeg_bytes=b"\xff\xd8\xff\xe0",
        )
        yield BatchCompletedEvent(
            images=[
                CompletedGeneration(
                    item_id=i.item_id,
                    pil_image=PILImage.new("RGB", (32, 32), "blue"),
                    width=32,
                    height=32,
                    effective_null_conditioning="empty",
                    nag_ran=True,
                )
                for i in batch
            ],
            elapsed_seconds=0.25,
        )

    def request_cancel(self) -> None:
        self.cancel_called = True

    async def cancel(self) -> None:
        self.cancel_called = True

    async def unload_model(self) -> bool:
        was = self.loaded_model_key is not None
        self.loaded_model_key = None
        return was


def _healthy_gpu(*args, **kwargs) -> GpuStatus:
    return GpuStatus(
        device="cuda",
        gpu_name="Fake RTX 4090",
        free_vram_bytes=20 * 1024**3,
        total_vram_bytes=24 * 1024**3,
        process_reserved_bytes=2 * 1024**3,
        external_used_bytes=0,
        busy_other_process=False,
        can_render_bs1=True,
    )


def _contended_gpu(*args, **kwargs) -> GpuStatus:
    return GpuStatus(
        device="cuda",
        gpu_name="Fake RTX 4090",
        free_vram_bytes=512 * 1024**2,
        total_vram_bytes=24 * 1024**3,
        process_reserved_bytes=0,
        external_used_bytes=23 * 1024**3,
        busy_other_process=True,
        can_render_bs1=False,
        reason="GPU contended by external process",
    )


@pytest.mark.asyncio
async def test_bearer_token_auth(tmp_path):
    app = create_render_node_app(
        token="super-secret",
        cache_dir=tmp_path / "cache",
        render_backend=_StubRenderBackend(),
        gpu_probe=_healthy_gpu,
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://node") as c:
        assert (await c.get("/status")).status_code == 401
        assert (
            await c.get("/status", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        ok = await c.get("/status", headers={"Authorization": "Bearer super-secret"})
        assert ok.status_code == 200
        data = ok.json()
        assert data["status"] == "ready"
        assert data["max_batch_size"] == 3
        assert data["gpu"]["gpu_name"] == "Fake RTX 4090"


@pytest.mark.asyncio
async def test_asset_check_and_atomic_put(tmp_path):
    app = create_render_node_app(
        token="",
        cache_dir=tmp_path / "cache",
        render_backend=_StubRenderBackend(),
        gpu_probe=_healthy_gpu,
    )
    payload = b"fake-lora-weights-v1"
    sha = hashlib.sha256(payload).hexdigest()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://node") as c:
        chk = await c.post("/assets/check", json={"assets": [{"kind": "lora", "sha256": sha}]})
        assert chk.status_code == 200
        assert chk.json()["missing"] == [{"kind": "lora", "sha256": sha}]

        # Mismatched digest rejected
        bad = await c.put(f"/assets/lora/{sha}", content=b"tampered")
        assert bad.status_code == 400

        # Valid upload succeeds
        put = await c.put(
            f"/assets/lora/{sha}",
            content=payload,
            headers={"X-Asset-Filename": "my_lora.safetensors"},
        )
        assert put.status_code == 200
        assert put.json()["stored"] is True
        assert put.json()["size"] == len(payload)

        # Subsequent check reports present
        chk2 = await c.post("/assets/check", json={"assets": [{"kind": "lora", "sha256": sha}]})
        assert chk2.json()["present"] == [{"kind": "lora", "sha256": sha}]
        assert chk2.json()["missing"] == []


@pytest.mark.asyncio
async def test_render_batch_503_on_gpu_contention_and_404_on_missing_local_model(tmp_path):
    app_busy = create_render_node_app(
        token="",
        cache_dir=tmp_path / "cache1",
        render_backend=_StubRenderBackend(),
        gpu_probe=_contended_gpu,
    )
    body = {
        "model": {
            "key": "m1",
            "name": "M1",
            "base": "sd-1",
            "source": "org/model",
            "source_type": "hf_repo_id",
        },
        "items": [{"item_id": 1, "params": {"prompt": "cat", "model_key": "m1"}}],
    }
    async with AsyncClient(transport=ASGITransport(app=app_busy), base_url="http://node") as c:
        st = await c.get("/status")
        assert st.json()["status"] == "busy"
        assert st.json()["max_batch_size"] == 0
        assert st.json()["gpu"]["busy_other_process"] is True

        resp = await c.post("/render/batch", json=body)
        assert resp.status_code == 503
        assert resp.json()["detail"]["error"] == "gpu_busy"

    app_ok = create_render_node_app(
        token="",
        cache_dir=tmp_path / "cache2",
        render_backend=_StubRenderBackend(),
        gpu_probe=_healthy_gpu,
    )
    missing_local = {
        "model": {
            "key": "m_local",
            "name": "Local",
            "base": "sd-1",
            "source": str(tmp_path / "does_not_exist"),
            "source_type": "local_path",
        },
        "items": [{"item_id": 2, "params": {"prompt": "dog", "model_key": "m_local"}}],
    }
    async with AsyncClient(transport=ASGITransport(app=app_ok), base_url="http://node") as c:
        resp = await c.post("/render/batch", json=missing_local)
        assert resp.status_code == 404
        assert resp.json()["detail"]["error"] == "model_unavailable"


@pytest.mark.asyncio
async def test_render_batch_streams_ndjson_and_uses_node_hf_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "node-box-hf-token")
    stub = _StubRenderBackend()
    app = create_render_node_app(
        token="",
        cache_dir=tmp_path / "cache",
        render_backend=stub,
        gpu_probe=_healthy_gpu,
    )
    from dataclasses import asdict
    from tests.conftest import make_params

    body = {
        "model": {
            "key": "m1",
            "name": "M1",
            "base": "sd-1",
            "source": "org/gated-model",
            "source_type": "hf_repo_id",
            "hf_api_key": "client-token-must-be-ignored",
        },
        "items": [{"item_id": 7, "params": asdict(make_params(prompt="sunset", model_key="m1"))}],
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://node") as c:
        resp = await c.post("/render/batch", json=body)
        assert resp.status_code == 200
        events = [json.loads(line) for line in resp.text.strip().splitlines()]
        types = [e["type"] for e in events]
        assert types == ["loading", "processing", "preview", "completed"]
        assert base64.b64decode(events[2]["image_b64"]) == b"\xff\xd8\xff\xe0"
        img_row = events[3]["images"][0]
        assert img_row["item_id"] == 7
        assert img_row["effective_null_conditioning"] == "empty"
        assert img_row["nag_ran"] is True
        assert stub.last_model_entry.hf_api_key == "node-box-hf-token"

        # Unload model works
        unload = await c.post("/model/unload")
        assert unload.status_code == 200
        assert unload.json()["unloaded"] is True
        assert stub.loaded_model_key is None

        # Cancel endpoint works
        cancel = await c.post("/render/cancel")
        assert cancel.status_code == 200
        assert stub.cancel_called is True


def test_render_node_cli_defaults_and_env_wiring(monkeypatch, tmp_path):
    import os
    import uvicorn
    from backend.render_node import cli as node_cli

    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("DIFFUSERS_UI_RENDER_TOKEN", raising=False)
    monkeypatch.delenv("DIFFUSERS_UI_RENDER_CACHE_DIR", raising=False)

    defaults = node_cli.build_parser().parse_args([])
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8766
    assert defaults.token == ""

    captured = {}

    def fake_run(app_str, **kwargs):
        captured["app"] = app_str
        captured["token"] = os.environ.get("DIFFUSERS_UI_RENDER_TOKEN")
        captured["cache_dir"] = os.environ.get("DIFFUSERS_UI_RENDER_CACHE_DIR")
        captured["kwargs"] = kwargs

    monkeypatch.setattr(node_cli, "torch_available", lambda: True)
    monkeypatch.setattr(uvicorn, "run", fake_run)

    cache_path = tmp_path / "my_cache"
    node_cli.main([
        "--host", "0.0.0.0",
        "--port", "9000",
        "--token", "tok123",
        "--cache-dir", str(cache_path),
    ])
    assert captured["app"] == "backend.render_node.app:app"
    assert captured["token"] == "tok123"
    assert captured["cache_dir"] == str(cache_path.resolve())
    assert cache_path.is_dir()
    assert captured["kwargs"] == {"host": "0.0.0.0", "port": 9000, "log_level": "info"}


def test_render_node_cli_exits_without_torch(monkeypatch, capsys):
    from backend.render_node import cli as node_cli

    monkeypatch.setattr(node_cli, "torch_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        node_cli.main([])
    assert exc.value.code == 1
    assert "PyTorch" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# GPU contention / self-exclusion unit tests (backend/render_node/gpu.py)
# ---------------------------------------------------------------------------

def _fake_cuda_module(
    *,
    free_bytes: int,
    total_bytes: int,
    reserved_bytes: int,
    allocated_bytes: int,
    gpu_name: str = "NVIDIA GeForce RTX 4080 SUPER",
):
    import types

    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        mem_get_info=lambda idx=0: (free_bytes, total_bytes),
        memory_reserved=lambda idx=0: reserved_bytes,
        memory_allocated=lambda idx=0: allocated_bytes,
        get_device_name=lambda idx=0: gpu_name,
    )
    return types.SimpleNamespace(cuda=cuda)


def test_probe_gpu_status_excludes_self_when_unloaded_or_switching(monkeypatch):
    """A large model already loaded by THIS process (leaving ~76 MiB driver-free
    and ~317 MiB own CUDA context overhead) must NOT mark itself contended."""
    import sys
    from backend.render_node import gpu as gpu_mod

    # Exact numbers observed on the live RTX 4080 SUPER render node.
    fake_torch = _fake_cuda_module(
        free_bytes=80_281_600,
        total_bytes=16_718_168_064,
        reserved_bytes=16_305_356_800,
        allocated_bytes=12_000_000_000,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    # Test fallback path (NVML unavailable -> ~317 MiB own CUDA context overhead)
    monkeypatch.setattr(gpu_mod, "_query_nvml_external_vram", lambda idx, pid: None)

    st = gpu_mod.probe_gpu_status("cuda", model_already_loaded=False)
    assert st.can_render_bs1 is True
    assert st.busy_other_process is False
    assert st.reason is None
    assert st.available_vram_bytes == 80_281_600 + 16_305_356_800

    # Same with NVML exact per-PID accounting returning 0 external bytes
    monkeypatch.setattr(gpu_mod, "_query_nvml_external_vram", lambda idx, pid: 0)
    st_nvml = gpu_mod.probe_gpu_status("cuda", model_already_loaded=False)
    assert st_nvml.can_render_bs1 is True
    assert st_nvml.busy_other_process is False
    assert st_nvml.external_used_bytes == 0


def test_probe_gpu_status_excludes_self_cached_and_heavy_loaded_model(monkeypatch):
    """When the target model is already loaded, PyTorch cached blocks count as
    available headroom, and a heavy model alone on the GPU never deadlocks."""
    import sys
    from backend.render_node import gpu as gpu_mod

    # Case 1: 12 GiB weights + ~3.2 GiB cached blocks -> plenty of headroom
    fake_torch = _fake_cuda_module(
        free_bytes=80_281_600,
        total_bytes=16_718_168_064,
        reserved_bytes=16_305_356_800,
        allocated_bytes=12_000_000_000,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(gpu_mod, "_query_nvml_external_vram", lambda idx, pid: 0)

    st = gpu_mod.probe_gpu_status("cuda", model_already_loaded=True)
    assert st.can_render_bs1 is True
    assert st.busy_other_process is False
    assert st.available_vram_bytes == 80_281_600 + (16_305_356_800 - 12_000_000_000)

    # Case 2: Heavy 14.8 GiB model weights with zero external processes -> still ready
    fake_torch_heavy = _fake_cuda_module(
        free_bytes=80_000_000,
        total_bytes=16_718_168_064,
        reserved_bytes=16_300_000_000,
        allocated_bytes=15_800_000_000,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_heavy)
    st_heavy = gpu_mod.probe_gpu_status("cuda", model_already_loaded=True)
    assert st_heavy.can_render_bs1 is True
    assert st_heavy.busy_other_process is False


def test_probe_gpu_status_detects_real_external_contention(monkeypatch):
    """External process consuming VRAM must still trigger busy_other_process."""
    import sys
    from backend.render_node import gpu as gpu_mod

    gib = 1024**3

    # Unloaded node, external process takes 14 GiB of 16 GiB GPU
    fake_torch_unloaded = _fake_cuda_module(
        free_bytes=2 * gib,
        total_bytes=16 * gib,
        reserved_bytes=0,
        allocated_bytes=0,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_unloaded)
    monkeypatch.setattr(gpu_mod, "_query_nvml_external_vram", lambda idx, pid: 14 * gib)

    st = gpu_mod.probe_gpu_status("cuda", model_already_loaded=False)
    assert st.can_render_bs1 is False
    assert st.busy_other_process is True
    assert "external process" in (st.reason or "")

    # Loaded model (12 GiB) + external process (3.5 GiB) -> starved for activations
    fake_torch_loaded = _fake_cuda_module(
        free_bytes=int(0.3 * gib),
        total_bytes=16 * gib,
        reserved_bytes=int(12.2 * gib),
        allocated_bytes=12 * gib,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_loaded)
    monkeypatch.setattr(gpu_mod, "_query_nvml_external_vram", lambda idx, pid: int(3.5 * gib))

    st_loaded = gpu_mod.probe_gpu_status("cuda", model_already_loaded=True)
    assert st_loaded.can_render_bs1 is False
    assert st_loaded.busy_other_process is True
    assert "external process" in (st_loaded.reason or "")
