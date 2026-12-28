"""Integration tests for /api/v1/render-backends/ REST API (tqm.6)."""
from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from backend.render_node.app import create_render_node_app
from backend.render_node.gpu import GpuStatus


class _ProbeStubBackend:
    loaded_model_key = "loaded_sdxl"
    probe_batch_size = 2
    vae_slicing = False

    async def get_max_batch_size(self, pixel_area, model_entry=None):
        return 2

    async def unload_model(self):
        was = self.loaded_model_key is not None
        self.loaded_model_key = None
        return was


def _gpu_ok(*args, **kwargs) -> GpuStatus:
    return GpuStatus(
        device="cuda",
        gpu_name="RTX 4090",
        free_vram_bytes=18 * 1024**3,
        total_vram_bytes=24 * 1024**3,
        process_reserved_bytes=4 * 1024**3,
        external_used_bytes=0,
        busy_other_process=False,
        can_render_bs1=True,
    )


@pytest.mark.asyncio
async def test_render_backends_crud_probe_retry_and_unload(client, tmp_path):
    # Initially empty
    r0 = await client.get("/api/v1/render-backends/")
    assert r0.status_code == 200
    assert r0.json()["backends"] == []

    # Invalid URL rejected
    bad = await client.post(
        "/api/v1/render-backends/",
        json={"name": "Bad", "url": "ftp://example.com"},
    )
    assert bad.status_code == 422

    # Create a backend
    created = await client.post(
        "/api/v1/render-backends/",
        json={
            "name": "Vast 4090",
            "url": "http://127.0.0.1:8766/",
            "token": "my-secret",
            "enabled": True,
            "lifecycle": {"provider": "manual", "idle_timeout_s": 900},
        },
    )
    assert created.status_code == 201
    row = created.json()
    bid = row["id"]
    assert row["name"] == "Vast 4090"
    assert row["url"] == "http://127.0.0.1:8766"
    assert row["has_token"] is True
    assert "token" not in row

    # Wire a mocked render_node ASGI app into the pool's client_factory for live probe + unload
    stub = _ProbeStubBackend()
    node_app = create_render_node_app(
        token="my-secret",
        cache_dir=tmp_path / "node_cache",
        render_backend=stub,
        gpu_probe=_gpu_ok,
    )
    pool = client._transport.app.state.remote_pool
    pool._client_factory = lambda cfg: AsyncClient(
        transport=ASGITransport(app=node_app), base_url=cfg.url
    )

    # Live probe
    probe_resp = await client.post(f"/api/v1/render-backends/{bid}/probe")
    assert probe_resp.status_code == 200
    pdata = probe_resp.json()
    assert pdata["probe"]["ok"] is True
    assert pdata["backend"]["status"] == "ready"
    assert pdata["backend"]["loaded_model_key"] == "loaded_sdxl"
    assert pdata["backend"]["gpu"]["gpu_name"] == "RTX 4090"

    # Unload model on that node
    unload_resp = await client.post(f"/api/v1/render-backends/{bid}/unload")
    assert unload_resp.status_code == 200
    assert unload_resp.json()["unloaded"] is True
    assert stub.loaded_model_key is None

    # Disable via PATCH
    patch_resp = await client.patch(
        f"/api/v1/render-backends/{bid}",
        json={"enabled": False, "name": "Vast 4090 (Paused)"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["enabled"] is False
    assert patch_resp.json()["name"] == "Vast 4090 (Paused)"

    # Retry now endpoint
    retry_resp = await client.post("/api/v1/render-backends/retry_now")
    assert retry_resp.status_code == 200
    assert retry_resp.json()["all_unavailable"] is False

    # Delete
    del_resp = await client.delete(f"/api/v1/render-backends/{bid}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    r_final = await client.get("/api/v1/render-backends/")
    assert r_final.json()["backends"] == []
