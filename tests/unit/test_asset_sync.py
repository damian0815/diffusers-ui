"""Unit/integration tests for SHA-256 asset hashing and sync (tqm.4)."""
from __future__ import annotations

import os
import time

import pytest
from httpx import ASGITransport, AsyncClient

from backend.domain import QueueItem
from backend.render_backend.assets import (
    FileHashCache,
    collect_batch_assets,
    sync_batch_assets,
)
from backend.render_node.app import create_render_node_app
from backend.render_node.gpu import GpuStatus
from tests.conftest import make_params


def _healthy_gpu(*args, **kwargs) -> GpuStatus:
    return GpuStatus(
        device="cpu",
        gpu_name="CPU",
        free_vram_bytes=0,
        total_vram_bytes=0,
        process_reserved_bytes=0,
        external_used_bytes=0,
        busy_other_process=False,
        can_render_bs1=True,
    )


def test_file_hash_cache_detects_overwritten_file(tmp_path):
    cache = FileHashCache()
    lora = tmp_path / "style.safetensors"
    lora.write_bytes(b"v1-weights")
    h1 = cache.sha256_file(lora)
    # Second call hits cache
    assert cache.sha256_file(lora) == h1

    # Overwrite with same length but different bytes and bumped mtime_ns
    lora.write_bytes(b"v2-weights")
    st = lora.stat()
    os.utime(lora, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    h2 = cache.sha256_file(lora)
    assert h2 != h1


@pytest.mark.asyncio
async def test_sync_batch_assets_uploads_missing_and_resyncs_on_overwrite(tmp_path):
    loras_dir = tmp_path / "loras"
    images_dir = tmp_path / "images"
    loras_dir.mkdir()
    images_dir.mkdir()

    lora_file = loras_dir / "hero.safetensors"
    lora_file.write_bytes(b"lora-version-1")
    init_img = images_dir / "init.png"
    init_img.write_bytes(b"\x89PNG-fake-image")

    class _DummyBackend:
        loaded_model_key = None
        probe_batch_size = 1
        vae_slicing = False
        async def get_max_batch_size(self, pixel_area, model_entry=None):
            return 1

    node_app = create_render_node_app(
        token="tok",
        cache_dir=tmp_path / "node_cache",
        render_backend=_DummyBackend(),
        gpu_probe=_healthy_gpu,
    )

    cache = FileHashCache()
    item = QueueItem(
        params=make_params(
            lora_keys=["hero.safetensors"],
            lora_strengths=[0.8],
            init_image="init.png",
        )
    )
    manifest1 = collect_batch_assets(
        [item], hash_cache=cache, loras_dir=loras_dir, images_dir=images_dir
    )
    headers = {"Authorization": "Bearer tok"}

    async with AsyncClient(transport=ASGITransport(app=node_app), base_url="http://node") as c:
        # First sync uploads both lora and image
        uploaded = await sync_batch_assets(c, "http://node", headers, manifest1)
        assert uploaded == 2

        # Second sync with unchanged files uploads nothing
        uploaded_again = await sync_batch_assets(c, "http://node", headers, manifest1)
        assert uploaded_again == 0

        # Overwrite LoRA file with same filename -> new SHA-256 -> re-syncs only LoRA!
        lora_file.write_bytes(b"lora-version-2-retrained")
        st = lora_file.stat()
        os.utime(lora_file, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000))

        manifest2 = collect_batch_assets(
            [item], hash_cache=cache, loras_dir=loras_dir, images_dir=images_dir
        )
        assert manifest2.loras["hero.safetensors"][1] != manifest1.loras["hero.safetensors"][1]
        uploaded_retrained = await sync_batch_assets(c, "http://node", headers, manifest2)
        assert uploaded_retrained == 1
