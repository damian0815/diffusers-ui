"""Unit tests for RenderBackendRegistry and RemotePoolBackend (tqm.5)."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image as PILImage

from backend.domain import ModelEntry, QueueItem
from backend.render_backend.pool import RemotePoolBackend, RenderBackendRegistry
from backend.render_backend.protocol import (
    BackendUnavailableEvent,
    BatchCompletedEvent,
    BatchProcessingEvent,
    CompletedGeneration,
    LifecycleConfig,
    ModelLoadingEvent,
    PreviewFrameEvent,
)
from backend.render_node.app import create_render_node_app
from backend.render_node.gpu import GpuStatus
from tests.conftest import make_params


def _gpu_ok(*args, **kwargs) -> GpuStatus:
    return GpuStatus(
        device="cuda",
        gpu_name="Fake 4090",
        free_vram_bytes=20 * 1024**3,
        total_vram_bytes=24 * 1024**3,
        process_reserved_bytes=0,
        external_used_bytes=0,
        busy_other_process=False,
        can_render_bs1=True,
    )


def _gpu_busy(*args, **kwargs) -> GpuStatus:
    return GpuStatus(
        device="cuda",
        gpu_name="Fake 4090",
        free_vram_bytes=128 * 1024**2,
        total_vram_bytes=24 * 1024**3,
        process_reserved_bytes=0,
        external_used_bytes=23 * 1024**3,
        busy_other_process=True,
        can_render_bs1=False,
        reason="external process using VRAM",
    )


class _FastNodeBackend:
    def __init__(self, color: str = "green", max_bs: int = 2):
        self.color = color
        self.max_bs = max_bs
        self.loaded_model_key: str | None = None
        self.probe_batch_size: int = max_bs
        self.vae_slicing: bool = False
        self.calls: int = 0

    def set_max_batch_size(self, n: int) -> None:
        pass

    def set_vae_slicing(self, enabled: bool) -> None:
        self.vae_slicing = enabled

    def save_batch_state(self) -> None:
        pass

    def load_batch_state(self) -> None:
        pass

    async def get_max_batch_size(self, pixel_area: int, model_entry=None) -> int:
        return self.max_bs

    async def render_batch(self, batch, model_entry):
        self.calls += 1
        self.loaded_model_key = model_entry.key
        yield ModelLoadingEvent(model_key=model_entry.key, model_name=model_entry.name)
        yield BatchProcessingEvent(item_ids=[i.item_id for i in batch])
        yield PreviewFrameEvent(
            item_id=batch[0].item_id, step=1, total_steps=2, jpeg_bytes=b"\xff\xd8"
        )
        yield BatchCompletedEvent(
            images=[
                CompletedGeneration(
                    item_id=i.item_id,
                    pil_image=PILImage.new("RGB", (32, 32), self.color),
                    width=32,
                    height=32,
                )
                for i in batch
            ],
            elapsed_seconds=0.1,
        )

    def request_cancel(self) -> None:
        pass

    async def cancel(self) -> None:
        pass

    async def unload_model(self) -> bool:
        self.loaded_model_key = None
        return True


def test_registry_persistence_crud(tmp_path):
    path = tmp_path / "render_backends.json"
    reg = RenderBackendRegistry(path)
    assert reg.all() == []

    b1 = reg.add(
        name="GPU A",
        url="http://127.0.0.1:8766/",
        token="secret",
        lifecycle=LifecycleConfig(provider="manual", idle_timeout_s=600),
    )
    assert b1.url == "http://127.0.0.1:8766"
    assert b1.to_dict(include_token=False)["has_token"] is True
    assert "token" not in b1.to_dict(include_token=False)

    # Reload from disk
    reg2 = RenderBackendRegistry(path)
    assert len(reg2.all()) == 1
    assert reg2.get(b1.id).token == "secret"
    assert reg2.get(b1.id).lifecycle.idle_timeout_s == 600

    reg2.update(b1.id, enabled=False, name="GPU A Renamed")
    assert reg2.enabled() == []
    assert reg2.get(b1.id).name == "GPU A Renamed"

    assert reg2.remove(b1.id) is True
    assert reg2.all() == []


@pytest.mark.asyncio
async def test_remote_pool_round_robin_failover_over_busy_and_offline(tmp_path):
    reg = RenderBackendRegistry(tmp_path / "backends.json")
    b_offline = reg.add(name="Offline GPU", url="http://offline-node", token="t1")
    b_busy = reg.add(name="Busy GPU", url="http://busy-node", token="t2")
    b_ok = reg.add(name="Healthy GPU", url="http://ok-node", token="t3")

    busy_app = create_render_node_app(
        token="t2", cache_dir=tmp_path / "c2", render_backend=_FastNodeBackend(), gpu_probe=_gpu_busy
    )
    ok_backend = _FastNodeBackend(color="green", max_bs=4)
    ok_app = create_render_node_app(
        token="t3", cache_dir=tmp_path / "c3", render_backend=ok_backend, gpu_probe=_gpu_ok
    )

    class _OfflineTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            raise httpx.ConnectError("connection refused")

    def make_client(cfg):
        if cfg.id == b_offline.id:
            return AsyncClient(transport=_OfflineTransport(), base_url=cfg.url)
        if cfg.id == b_busy.id:
            return AsyncClient(transport=ASGITransport(app=busy_app), base_url=cfg.url)
        return AsyncClient(transport=ASGITransport(app=ok_app), base_url=cfg.url)

    broadcaster = MagicMock()
    broadcaster.broadcast_event = AsyncMock()

    pool = RemotePoolBackend(
        reg,
        broadcaster=broadcaster,
        client_factory=make_client,
        cooldown_s=60.0,
        backoff_initial_s=0.05,
        backoff_max_s=0.2,
    )

    entry = ModelEntry(
        key="m1", name="M1", base="sd-1", source="org/m1", source_type="hf_repo_id"
    )
    # get_max_batch_size probes offline -> busy -> ok, and returns ok's max_bs (4)
    max_bs = await pool.get_max_batch_size(512 * 512, model_entry=entry)
    assert max_bs == 4

    item = QueueItem(params=make_params(model_key="m1"))
    events = [ev async for ev in pool.render_batch([item], entry)]
    assert any(isinstance(e, BatchCompletedEvent) for e in events)
    completed = [e for e in events if isinstance(e, BatchCompletedEvent)][0]
    assert completed.backend_id == b_ok.id
    assert ok_backend.calls == 1


@pytest.mark.asyncio
async def test_remote_pool_all_busy_backoff_and_retry_now(tmp_path):
    reg = RenderBackendRegistry(tmp_path / "backends.json")
    b_busy = reg.add(name="Busy GPU", url="http://busy-node", token="")
    busy_app = create_render_node_app(
        token="", cache_dir=tmp_path / "c1", render_backend=_FastNodeBackend(), gpu_probe=_gpu_busy
    )

    pool = RemotePoolBackend(
        reg,
        client_factory=lambda cfg: AsyncClient(transport=ASGITransport(app=busy_app), base_url=cfg.url),
        cooldown_s=60.0,
        backoff_initial_s=5.0,
        backoff_max_s=10.0,
    )
    entry = ModelEntry(
        key="m1", name="M1", base="sd-1", source="org/m1", source_type="hf_repo_id"
    )
    item = QueueItem(params=make_params(model_key="m1"))

    # Trigger retry_now() shortly after render_batch enters backoff wait
    async def wake_early():
        await asyncio.sleep(0.05)
        pool.retry_now()

    waker = asyncio.create_task(wake_early())
    events = [ev async for ev in pool.render_batch([item], entry)]
    await waker

    assert len(events) == 1
    assert isinstance(events[0], BackendUnavailableEvent)
    # retry_now() cleared cooldown on the backend
    assert pool._state_for(b_busy.id).in_cooldown() is False
