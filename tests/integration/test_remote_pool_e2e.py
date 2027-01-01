"""End-to-end integration tests for the remote GPU pool (diffusers-ui-tqm.7).

Uses real PipelineWorker + QueueManager + ModelRegistry + RemotePoolBackend
against mocked render_node ASGI apps (no GPU, no network sockets).
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image as PILImage

from backend.domain import ItemStatus, ModelEntry, QueueItem
from backend.model_registry.registry import ModelRegistry
from backend.pipeline.worker import PipelineWorker
from backend.queue.manager import QueueManager
from backend.render_backend.pool import RemotePoolBackend, RenderBackendRegistry
from backend.render_backend.protocol import (
    BatchCancelledEvent,
    BatchCompletedEvent,
    BatchProcessingEvent,
    CompletedGeneration,
    ModelLoadingEvent,
    PreviewFrameEvent,
    RenderStatusEvent,
)
from backend.render_node.app import create_render_node_app
from backend.render_node.gpu import GpuStatus
from tests.conftest import make_params


def _gpu_ok(*args, **kwargs) -> GpuStatus:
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


def _gpu_busy(*args, **kwargs) -> GpuStatus:
    return GpuStatus(
        device="cuda",
        gpu_name="Fake RTX 4090",
        free_vram_bytes=256 * 1024**2,
        total_vram_bytes=24 * 1024**3,
        process_reserved_bytes=0,
        external_used_bytes=23 * 1024**3,
        busy_other_process=True,
        can_render_bs1=False,
        reason="external process using VRAM",
    )


class _OfflineTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request):
        raise httpx.ConnectError("connection refused")


class _MockNodeBackend:
    """Configurable render backend for mocked render_node ASGI apps."""

    def __init__(
        self,
        *,
        color: str = "green",
        max_bs: int = 2,
        disconnect_mid_batch: bool = False,
        wait_for_cancel: bool = False,
    ) -> None:
        self.color = color
        self.max_bs = max_bs
        self.disconnect_mid_batch = disconnect_mid_batch
        self.wait_for_cancel = wait_for_cancel
        self.loaded_model_key: str | None = None
        self.probe_batch_size: int = max_bs
        self.vae_slicing: bool = False
        self.cancel_event = asyncio.Event()
        self.preview_sent = asyncio.Event()
        self.render_calls = 0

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
        self.render_calls += 1
        self.loaded_model_key = model_entry.key
        yield ModelLoadingEvent(model_key=model_entry.key, model_name=model_entry.name)
        yield BatchProcessingEvent(item_ids=[i.item_id for i in batch])

        if self.disconnect_mid_batch:
            # Close stream abruptly without yielding a terminal event.
            return

        yield PreviewFrameEvent(
            item_id=batch[0].item_id,
            step=1,
            total_steps=4,
            jpeg_bytes=b"\xff\xd8\xff\xe0preview",
        )
        self.preview_sent.set()

        if self.wait_for_cancel:
            await asyncio.wait_for(self.cancel_event.wait(), timeout=5.0)
            yield BatchCancelledEvent()
            return

        yield BatchCompletedEvent(
            images=[
                CompletedGeneration(
                    item_id=i.item_id,
                    pil_image=PILImage.new("RGB", (64, 64), self.color),
                    width=64,
                    height=64,
                )
                for i in batch
            ],
            elapsed_seconds=0.1,
        )

    def request_cancel(self) -> None:
        self.cancel_event.set()

    async def cancel(self) -> None:
        self.cancel_event.set()

    async def unload_model(self) -> bool:
        self.loaded_model_key = None
        return True


def _setup_model_registry(tmp_path) -> tuple[ModelRegistry, ModelEntry]:
    reg = ModelRegistry(tmp_path / "models.json")
    entry = reg.add(
        ModelEntry(
            key="test_sd1",
            name="Test SD1",
            base="sd-1",
            source="org/test-sd1",
            source_type="hf_repo_id",
        )
    )
    return reg, entry


async def _wait_for_status(queue: QueueManager, item_id: int, target: ItemStatus, timeout: float = 5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        item = queue.get_item(item_id)
        if item is not None and item.status == target:
            return item
        await asyncio.sleep(0.02)
    item = queue.get_item(item_id)
    raise AssertionError(f"Item {item_id} did not reach {target}; current={item.status if item else None}")


@pytest.mark.asyncio
async def test_e2e_round_robin_failover_offline_busy_healthy(tmp_path, monkeypatch):
    """Offline node + 503 gpu_busy node -> seamlessly fails over to healthy node."""
    from backend import config as cfg_mod

    monkeypatch.setattr(cfg_mod.settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(cfg_mod.settings, "thumbnails_dir", tmp_path / "images" / "thumbs")

    model_reg, entry = _setup_model_registry(tmp_path)
    pool_reg = RenderBackendRegistry(tmp_path / "backends.json")
    b_off = pool_reg.add(name="Offline", url="http://node-off", token="t")
    b_busy = pool_reg.add(name="Busy", url="http://node-busy", token="t")
    b_ok = pool_reg.add(name="Healthy", url="http://node-ok", token="t")

    busy_app = create_render_node_app(
        token="t", cache_dir=tmp_path / "c_busy", render_backend=_MockNodeBackend(), gpu_probe=_gpu_busy
    )
    ok_be = _MockNodeBackend(color="green", max_bs=2)
    ok_app = create_render_node_app(
        token="t", cache_dir=tmp_path / "c_ok", render_backend=ok_be, gpu_probe=_gpu_ok
    )

    def make_client(cfg):
        if cfg.id == b_off.id:
            return AsyncClient(transport=_OfflineTransport(), base_url=cfg.url)
        if cfg.id == b_busy.id:
            return AsyncClient(transport=ASGITransport(app=busy_app), base_url=cfg.url)
        return AsyncClient(transport=ASGITransport(app=ok_app), base_url=cfg.url)

    queue = QueueManager()
    broadcaster = MagicMock()
    broadcaster.broadcast = AsyncMock()
    broadcaster.broadcast_event = AsyncMock()

    pool = RemotePoolBackend(
        pool_reg,
        broadcaster=broadcaster,
        client_factory=make_client,
        cooldown_s=60.0,
        backoff_initial_s=0.05,
    )
    worker = PipelineWorker(
        queue=queue,
        registry=model_reg,
        broadcaster=broadcaster,
        render_backend=pool,
    )

    worker_task = asyncio.create_task(worker.run())
    try:
        items = [await queue.enqueue(QueueItem(params=make_params(model_key=entry.key)))]
        done = await _wait_for_status(queue, items[0].item_id, ItemStatus.COMPLETED)
        assert done.output_image_name is not None
        assert (tmp_path / "images" / done.output_image_name).is_file()
        assert ok_be.render_calls == 1
        assert pool._state_for(b_off.id).status == "offline"
        assert pool._state_for(b_busy.id).status == "busy"
    finally:
        await worker.stop()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_e2e_mid_batch_disconnect_requeues_and_fails_over(tmp_path, monkeypatch):
    """Node 1 disconnects mid-batch -> item returns to pending (never failed) and
    completes on Node 2."""
    from backend import config as cfg_mod

    monkeypatch.setattr(cfg_mod.settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(cfg_mod.settings, "thumbnails_dir", tmp_path / "images" / "thumbs")

    model_reg, entry = _setup_model_registry(tmp_path)
    pool_reg = RenderBackendRegistry(tmp_path / "backends.json")
    b_drop = pool_reg.add(name="Flaky", url="http://node-drop", token="")
    b_good = pool_reg.add(name="Solid", url="http://node-good", token="")

    drop_be = _MockNodeBackend(disconnect_mid_batch=True)
    drop_app = create_render_node_app(
        token="", cache_dir=tmp_path / "c_drop", render_backend=drop_be, gpu_probe=_gpu_ok
    )
    good_be = _MockNodeBackend(color="purple")
    good_app = create_render_node_app(
        token="", cache_dir=tmp_path / "c_good", render_backend=good_be, gpu_probe=_gpu_ok
    )

    def make_client(cfg):
        app = drop_app if cfg.id == b_drop.id else good_app
        return AsyncClient(transport=ASGITransport(app=app), base_url=cfg.url)

    queue = QueueManager()
    broadcaster = MagicMock()
    broadcaster.broadcast = AsyncMock()
    broadcaster.broadcast_event = AsyncMock()

    pool = RemotePoolBackend(
        pool_reg,
        broadcaster=broadcaster,
        client_factory=make_client,
        cooldown_s=60.0,
        backoff_initial_s=0.05,
    )
    worker = PipelineWorker(
        queue=queue,
        registry=model_reg,
        broadcaster=broadcaster,
        render_backend=pool,
    )

    worker_task = asyncio.create_task(worker.run())
    try:
        items = [await queue.enqueue(QueueItem(params=make_params(model_key=entry.key)))]
        done = await _wait_for_status(queue, items[0].item_id, ItemStatus.COMPLETED)
        assert done.error is None
        assert drop_be.render_calls == 1
        assert good_be.render_calls == 1
        assert pool._state_for(b_drop.id).in_cooldown() is True
    finally:
        await worker.stop()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_e2e_sha256_lora_resync_after_file_modification(tmp_path, monkeypatch):
    """Overwriting a LoRA file with the same filename triggers automatic SHA-256 re-sync."""
    from backend import config as cfg_mod

    loras_dir = tmp_path / "loras"
    loras_dir.mkdir()
    monkeypatch.setattr(cfg_mod.settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(cfg_mod.settings, "thumbnails_dir", tmp_path / "images" / "thumbs")
    monkeypatch.setattr(cfg_mod.settings, "loras_dir", loras_dir)

    lora_path = loras_dir / "portrait.safetensors"
    v1_bytes = b"lora-weights-version-1"
    v2_bytes = b"lora-weights-version-2-retrained"
    lora_path.write_bytes(v1_bytes)
    sha1 = hashlib.sha256(v1_bytes).hexdigest()
    sha2 = hashlib.sha256(v2_bytes).hexdigest()

    model_reg, entry = _setup_model_registry(tmp_path)
    pool_reg = RenderBackendRegistry(tmp_path / "backends.json")
    pool_reg.add(name="GPU1", url="http://node1", token="")

    node_app = create_render_node_app(
        token="", cache_dir=tmp_path / "node_cache", render_backend=_MockNodeBackend(), gpu_probe=_gpu_ok
    )
    pool = RemotePoolBackend(
        pool_reg,
        client_factory=lambda cfg: AsyncClient(transport=ASGITransport(app=node_app), base_url=cfg.url),
    )
    queue = QueueManager()
    broadcaster = MagicMock()
    broadcaster.broadcast = AsyncMock()
    broadcaster.broadcast_event = AsyncMock()
    worker = PipelineWorker(
        queue=queue,
        registry=model_reg,
        broadcaster=broadcaster,
        render_backend=pool,
    )

    # First render syncs v1
    item1 = QueueItem(
        params=make_params(
            model_key=entry.key,
            lora_keys=["portrait.safetensors"],
            lora_strengths=[0.8],
        )
    )
    await worker._run_batch([item1])
    assert node_app.state.asset_store.has("lora", sha1) is True
    assert node_app.state.asset_store.has("lora", sha2) is False

    # Overwrite same filename on thin client
    lora_path.write_bytes(v2_bytes)
    st = lora_path.stat()
    os.utime(lora_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))

    # Second render automatically re-syncs v2
    item2 = QueueItem(
        params=make_params(
            model_key=entry.key,
            lora_keys=["portrait.safetensors"],
            lora_strengths=[0.8],
        )
    )
    await worker._run_batch([item2])
    assert node_app.state.asset_store.has("lora", sha2) is True


@pytest.mark.asyncio
async def test_e2e_live_preview_and_cancel_propagation(tmp_path, monkeypatch):
    """Live preview frames stream back to PreviewBroadcaster and cancel propagates
    to the remote render node via POST /render/cancel."""
    from backend import config as cfg_mod

    monkeypatch.setattr(cfg_mod.settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(cfg_mod.settings, "thumbnails_dir", tmp_path / "images" / "thumbs")

    model_reg, entry = _setup_model_registry(tmp_path)
    pool_reg = RenderBackendRegistry(tmp_path / "backends.json")
    pool_reg.add(name="GPU1", url="http://node1", token="tok")

    slow_be = _MockNodeBackend(wait_for_cancel=True)
    node_app = create_render_node_app(
        token="tok", cache_dir=tmp_path / "node_cache", render_backend=slow_be, gpu_probe=_gpu_ok
    )
    pool = RemotePoolBackend(
        pool_reg,
        client_factory=lambda cfg: AsyncClient(transport=ASGITransport(app=node_app), base_url=cfg.url),
    )
    queue = QueueManager()
    broadcaster = MagicMock()
    broadcaster.broadcast = AsyncMock()
    broadcaster.broadcast_event = AsyncMock()

    worker = PipelineWorker(
        queue=queue,
        registry=model_reg,
        broadcaster=broadcaster,
        render_backend=pool,
    )

    worker_task = asyncio.create_task(worker.run())
    try:
        items = [await queue.enqueue(QueueItem(params=make_params(model_key=entry.key)))]
        await asyncio.wait_for(slow_be.preview_sent.wait(), timeout=5.0)

        # Cancel in-flight remote generation -> propagates POST /render/cancel
        worker.cancel_generation()
        cancelled = await _wait_for_status(queue, items[0].item_id, ItemStatus.CANCELLED)
        assert cancelled.status == ItemStatus.CANCELLED
        assert slow_be.cancel_event.is_set() is True
        # Preview frame streamed from the remote node was forwarded to PreviewBroadcaster
        broadcaster.broadcast.assert_awaited()
        call_args = broadcaster.broadcast.await_args_list[0].args
        assert call_args[0] == items[0].item_id
        assert call_args[3] == b"\xff\xd8\xff\xe0preview"
    finally:
        await worker.stop()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass


def test_e2e_remote_mode_forced_even_when_torch_installed():
    """DIFFUSERS_UI_MODE=remote forces thin-client mode even if torch is present."""
    script = r"""
import os
os.environ["DIFFUSERS_UI_MODE"] = "remote"
import backend.main as main_mod
assert main_mod.runtime_mode == "remote"
assert main_mod.app.state.mode == "remote"
assert main_mod.app.state.loader is None
assert main_mod.app.state.ti_trainer is None
assert main_mod.app.state.bsf_service is None
print("REMOTE_MODE_OK")
"""
    env = os.environ.copy()
    env["DIFFUSERS_UI_MODE"] = "remote"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "REMOTE_MODE_OK" in proc.stdout


@pytest.mark.asyncio
async def test_e2e_already_loaded_model_with_real_gpu_probe_not_marked_busy(tmp_path, monkeypatch):
    """When a large model is already loaded on the render node, real probe_gpu_status
    must not falsely report VRAM contention."""
    import types
    import backend.config as cfg_mod
    from backend.render_node import gpu as gpu_mod

    monkeypatch.setattr(cfg_mod.settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(cfg_mod.settings, "thumbnails_dir", tmp_path / "images" / "thumbs")
    monkeypatch.setattr(cfg_mod.settings, "device", "cuda")

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        mem_get_info=lambda idx=0: (80_281_600, 16_718_168_064),
        memory_reserved=lambda idx=0: 16_305_356_800,
        memory_allocated=lambda idx=0: 12_000_000_000,
        get_device_name=lambda idx=0: "NVIDIA GeForce RTX 4080 SUPER",
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=fake_cuda))
    monkeypatch.setattr(gpu_mod, "_query_nvml_external_vram", lambda idx, pid: None)

    model_reg, entry = _setup_model_registry(tmp_path)
    pool_reg = RenderBackendRegistry(tmp_path / "backends.json")
    pool_reg.add(name="GPU4080", url="http://node-4080", token="")

    node_be = _MockNodeBackend(color="orange", max_bs=2)
    node_be.loaded_model_key = entry.key
    # Use the REAL probe_gpu_status (not a mock!)
    node_app = create_render_node_app(
        token="",
        cache_dir=tmp_path / "node_cache",
        render_backend=node_be,
        gpu_probe=gpu_mod.probe_gpu_status,
    )
    pool = RemotePoolBackend(
        pool_reg,
        client_factory=lambda cfg: AsyncClient(transport=ASGITransport(app=node_app), base_url=cfg.url),
    )
    queue = QueueManager()
    broadcaster = MagicMock()
    broadcaster.broadcast = AsyncMock()
    broadcaster.broadcast_event = AsyncMock()
    worker = PipelineWorker(
        queue=queue,
        registry=model_reg,
        broadcaster=broadcaster,
        render_backend=pool,
    )

    worker_task = asyncio.create_task(worker.run())
    try:
        item = await queue.enqueue(QueueItem(params=make_params(model_key=entry.key)))
        done = await _wait_for_status(queue, item.item_id, ItemStatus.COMPLETED)
        assert done.error is None
        assert node_be.render_calls == 1
    finally:
        await worker.stop()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_e2e_streams_lora_upload_and_hf_download_status_with_eta(tmp_path, monkeypatch):
    """Thin client broadcasts live render_status events for LoRA upload and
    remote HF model download (with progress + ETA), then clears to idle."""
    import backend.config as cfg_mod

    monkeypatch.setattr(cfg_mod.settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(cfg_mod.settings, "thumbnails_dir", tmp_path / "images" / "thumbs")
    loras_dir = tmp_path / "loras"
    loras_dir.mkdir()
    lora_bytes = b"w" * (300 * 1024)
    (loras_dir / "cine.safetensors").write_bytes(lora_bytes)

    class _StatusEmittingNodeBackend(_MockNodeBackend):
        async def render_batch(self, batch, model_entry):
            self.render_calls += 1
            self.loaded_model_key = model_entry.key
            yield RenderStatusEvent(
                stage="downloading_model",
                model_name=model_entry.name,
                message=f"Downloading {model_entry.name} from HuggingFace…",
                detail="transformer/model-00001-of-00002.safetensors",
                progress=0.4,
                bytes_done=400_000_000,
                bytes_total=1_000_000_000,
                items_done=1,
                items_total=2,
                rate_bps=50_000_000.0,
                eta_seconds=12.0,
            )
            yield RenderStatusEvent(
                stage="loading_model",
                model_name=model_entry.name,
                message=f"Loading {model_entry.name}…",
                detail="Loading pipeline components",
                progress=0.5,
                items_done=2,
                items_total=4,
                eta_seconds=3.0,
            )
            async for ev in super().render_batch(batch, model_entry):
                yield ev

    model_reg, entry = _setup_model_registry(tmp_path)
    pool_reg = RenderBackendRegistry(tmp_path / "backends.json")
    cfg = pool_reg.add(name="GPU-Status", url="http://node-status", token="s3cr3t")

    node_be = _StatusEmittingNodeBackend(color="blue", max_bs=1)
    node_app = create_render_node_app(
        token="s3cr3t",
        cache_dir=tmp_path / "node_cache",
        render_backend=node_be,
        gpu_probe=_gpu_ok,
    )

    recorded_status: list[dict] = []
    broadcaster = MagicMock()
    broadcaster.broadcast = AsyncMock()

    async def _capture_event(event_name: str, data: dict):
        if event_name == "render_status":
            recorded_status.append(dict(data))

    broadcaster.broadcast_event = AsyncMock(side_effect=_capture_event)

    pool = RemotePoolBackend(
        pool_reg,
        broadcaster=broadcaster,
        loras_dir_getter=lambda: loras_dir,
        client_factory=lambda _cfg: AsyncClient(
            transport=ASGITransport(app=node_app), base_url=_cfg.url
        ),
    )
    queue = QueueManager()
    worker = PipelineWorker(
        queue=queue,
        registry=model_reg,
        broadcaster=broadcaster,
        render_backend=pool,
    )

    worker_task = asyncio.create_task(worker.run())
    try:
        item = await queue.enqueue(
            QueueItem(
                params=make_params(
                    model_key=entry.key,
                    lora_keys=["cine.safetensors"],
                    lora_strengths=[0.75],
                )
            )
        )
        done = await _wait_for_status(queue, item.item_id, ItemStatus.COMPLETED)
        assert done.error is None
    finally:
        await worker.stop()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass

    stages = [e["stage"] for e in recorded_status]
    assert "uploading_assets" in stages
    assert "downloading_model" in stages
    assert "loading_model" in stages
    assert stages[-1] == "idle"

    upload_ev = next(e for e in recorded_status if e["stage"] == "uploading_assets")
    assert upload_ev["backend_id"] == cfg.id
    assert upload_ev["backend_name"] == "GPU-Status"
    assert upload_ev["bytes_total"] == len(lora_bytes)
    assert upload_ev["detail"] == "cine.safetensors"

    dl_ev = next(e for e in recorded_status if e["stage"] == "downloading_model")
    assert dl_ev["backend_id"] == cfg.id
    assert dl_ev["backend_name"] == "GPU-Status"
    assert dl_ev["progress"] == pytest.approx(0.4)
    assert dl_ev["eta_seconds"] == pytest.approx(12.0)
    assert dl_ev["bytes_done"] == 400_000_000
    assert dl_ev["bytes_total"] == 1_000_000_000

    # Worker status is cleared back to None when idle
    assert worker.current_status is None


@pytest.mark.asyncio
async def test_remote_pool_video_mp4_and_poster_e2e(tmp_path, monkeypatch):
    """End-to-end NDJSON transfer of a multi-MB MP4 + poster image from render_node to thin client."""
    from backend.config import settings

    monkeypatch.setattr(settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(settings, "thumbnails_dir", tmp_path / "thumbs")

    # 2 MiB synthetic MP4 payload to verify large NDJSON lines stream cleanly
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + (b"\xab\xcd\xef\x01" * (512 * 1024))

    class _VideoNodeBackend(_MockNodeBackend):
        async def render_batch(self, batch, model_entry):
            self.render_calls += 1
            yield ModelLoadingEvent(model_key=model_entry.key, model_name=model_entry.name)
            yield BatchProcessingEvent(item_ids=[i.item_id for i in batch])
            yield BatchCompletedEvent(
                images=[
                    CompletedGeneration(
                        item_id=i.item_id,
                        media_type="video",
                        video_bytes=fake_mp4,
                        pil_image=PILImage.new("RGB", (704, 480), "purple"),
                        width=704,
                        height=480,
                        num_frames=i.params.num_frames,
                        fps=i.params.fps,
                    )
                    for i in batch
                ],
                elapsed_seconds=2.5,
            )

    model_reg = ModelRegistry(tmp_path / "models.json")
    wan_entry = model_reg.add(
        ModelEntry(
            key="wan22_test",
            name="Wan 2.2 5B",
            base="wan22_5b",
            source="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            source_type="hf_repo_id",
        )
    )

    node_backend = _VideoNodeBackend(max_bs=4)
    node_app = create_render_node_app(
        token="vid-tok",
        cache_dir=tmp_path / "node_cache",
        render_backend=node_backend,
        gpu_probe=_gpu_ok,
    )

    pool_reg = RenderBackendRegistry(tmp_path / "backends.json")
    pool_reg.add(
        name="GPU-Video",
        url="http://gpu-vid",
        token="vid-tok",
        enabled=True,
    )

    broadcaster = MagicMock()
    broadcaster.broadcast = AsyncMock()
    broadcaster.broadcast_event = AsyncMock()

    pool = RemotePoolBackend(
        pool_reg,
        broadcaster=broadcaster,
        client_factory=lambda _cfg: AsyncClient(
            transport=ASGITransport(app=node_app), base_url=_cfg.url
        ),
    )

    # Video models are capped at batch size 1 even when node reports max_batch_size=4
    assert await pool.get_max_batch_size(704 * 480, model_entry=wan_entry) == 1

    queue = QueueManager()
    worker = PipelineWorker(
        queue=queue,
        registry=model_reg,
        broadcaster=broadcaster,
        render_backend=pool,
    )
    recorded: list[dict] = []

    async def fake_record(item, image_name, model_name, **kwargs):
        recorded.append({"image_name": image_name, **kwargs})

    worker._record_in_gallery = fake_record

    worker_task = asyncio.create_task(worker.run())
    try:
        item = await queue.enqueue(
            QueueItem(
                params=make_params(
                    model_key=wan_entry.key,
                    width=704,
                    height=480,
                    steps=10,
                    cfg=5.0,
                    sampler="euler_flowmatch_dynshift",
                    num_frames=49,
                    fps=24,
                )
            )
        )
        done = await _wait_for_status(queue, item.item_id, ItemStatus.COMPLETED)
        assert done.error is None
        assert done.output_image_name is not None
        assert done.output_image_name.endswith(".mp4")
    finally:
        await worker.stop()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass

    mp4_path = settings.images_dir / done.output_image_name
    thumb_path = settings.thumbnails_dir / f"{mp4_path.stem}.jpg"
    assert mp4_path.is_file()
    assert mp4_path.read_bytes() == fake_mp4
    assert thumb_path.is_file()
    assert len(recorded) == 1
    assert recorded[0]["media_type"] == "video"
    assert recorded[0]["num_frames"] == 49
    assert recorded[0]["fps"] == 24


@pytest.mark.asyncio
async def test_e2e_remote_step_progress_advances_past_encoding_prompts(
    tmp_path, monkeypatch
):
    """Full stack (PipelineWorker -> RemotePoolBackend -> render_node ->
    LocalRenderBackend) streams step progress past 'encoding_prompts' even when
    the model has preview_variant=None (e.g. wan22_5b)."""
    from pathlib import Path
    from types import SimpleNamespace
    import numpy as np

    from backend.config import settings
    from backend.render_backend.local import LocalRenderBackend

    monkeypatch.setattr(settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(settings, "thumbnails_dir", tmp_path / "images" / "thumbs")
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(
        "diffusers.utils.export_to_video",
        lambda frames, out_path, fps=24: (
            Path(out_path).write_bytes(b"\x00\x00\x00\x18ftypmp42") or out_path
        ),
    )

    class _SteppingWanPipe:
        def __init__(self):
            self.scheduler = SimpleNamespace(timesteps=[1000, 750, 500, 250])

        def __call__(
            self,
            prompt=None,
            negative_prompt=None,
            height=480,
            width=704,
            num_frames=17,
            num_inference_steps=4,
            guidance_scale=5.0,
            generator=None,
            callback_on_step_end=None,
            callback_on_step_end_tensor_inputs=None,
        ):
            for idx, ts in enumerate(self.scheduler.timesteps):
                if callback_on_step_end is not None:
                    callback_on_step_end(self, idx, ts, {})
            frames = np.zeros((3, 16, 16, 3), dtype=np.uint8)
            return SimpleNamespace(frames=[frames])

    loader = MagicMock()
    loader.load.return_value = _SteppingWanPipe()
    node_backend = LocalRenderBackend(
        loader=loader, images_dir_getter=lambda: tmp_path / "node_imgs"
    )
    node_app = create_render_node_app(
        token="step-tok",
        cache_dir=tmp_path / "node_cache",
        render_backend=node_backend,
        gpu_probe=_gpu_ok,
    )

    model_reg = ModelRegistry(tmp_path / "models.json")
    wan_entry = model_reg.add(
        ModelEntry(
            key="wan22_prog",
            name="Wan 2.2 5B",
            base="wan22_5b",
            source="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            source_type="hf_repo_id",
        )
    )

    pool_reg = RenderBackendRegistry(tmp_path / "backends.json")
    pool_reg.add(
        name="california 4080s",
        url="http://gpu-ca",
        token="step-tok",
        enabled=True,
    )

    render_statuses: list[dict] = []
    broadcaster = MagicMock()
    broadcaster.broadcast = AsyncMock()

    async def _capture_event(event_name: str, data: dict):
        if event_name == "render_status":
            render_statuses.append(dict(data))

    broadcaster.broadcast_event = AsyncMock(side_effect=_capture_event)

    pool = RemotePoolBackend(
        pool_reg,
        broadcaster=broadcaster,
        client_factory=lambda _cfg: AsyncClient(
            transport=ASGITransport(app=node_app), base_url=_cfg.url
        ),
    )
    queue = QueueManager()
    worker = PipelineWorker(
        queue=queue,
        registry=model_reg,
        broadcaster=broadcaster,
        render_backend=pool,
    )

    worker_task = asyncio.create_task(worker.run())
    try:
        item = await queue.enqueue(
            QueueItem(
                params=make_params(
                    model_key=wan_entry.key,
                    width=704,
                    height=480,
                    steps=4,
                    cfg=5.0,
                    sampler="euler_flowmatch_dynshift",
                    num_frames=17,
                    fps=24,
                )
            )
        )
        done = await _wait_for_status(queue, item.item_id, ItemStatus.COMPLETED)
        assert done.error is None
    finally:
        await worker.stop()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass

    stages = [s.get("stage") for s in render_statuses]
    assert "encoding_prompts" in stages
    rendering_events = [s for s in render_statuses if s.get("stage") == "rendering"]
    assert [(s["items_done"], s["items_total"]) for s in rendering_events] == [
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 4),
    ]
    assert rendering_events[0]["message"] == "Rendering step 1/4…"
    assert rendering_events[0]["progress"] == pytest.approx(0.25)
    assert rendering_events[0]["backend_name"] == "california 4080s"
    assert rendering_events[-1]["progress"] == pytest.approx(1.0)
    assert render_statuses[-1]["stage"] == "idle"

