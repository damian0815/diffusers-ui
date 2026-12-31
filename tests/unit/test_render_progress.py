"""Unit tests for progress/ETA tracking, tqdm download/load hooks, and asset sync progress."""
from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient
from tqdm.std import tqdm

from backend.domain import QueueItem
from backend.render_backend.assets import (
    FileHashCache,
    collect_batch_assets,
    sync_batch_assets,
)
from backend.render_backend.progress import TqdmProgressHook, TransferProgressTracker
from backend.render_backend.protocol import RenderStatusEvent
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


def test_transfer_progress_tracker_computes_bytes_rate_and_eta():
    now = [100.0]
    tracker = TransferProgressTracker(
        total_bytes=1000,
        total_items=2,
        min_emit_interval_s=0.25,
        min_eta_elapsed_s=0.25,
        clock=lambda: now[0],
    )

    assert tracker.should_emit() is True
    snap0 = tracker.snapshot()
    assert snap0["progress"] == 0.0
    assert snap0["eta_seconds"] is None  # too early for ETA

    # Advance 250 bytes after 0.5s -> 500 B/s, remaining 750 B -> 1.5s ETA
    now[0] = 100.5
    tracker.advance(250, detail="style.safetensors")
    assert tracker.should_emit() is True
    snap1 = tracker.snapshot()
    assert snap1["progress"] == pytest.approx(0.25)
    assert snap1["bytes_done"] == 250
    assert snap1["bytes_total"] == 1000
    assert snap1["rate_bps"] == pytest.approx(500.0)
    assert snap1["eta_seconds"] == pytest.approx(1.5)
    assert snap1["detail"] == "style.safetensors"

    # Throttling suppresses immediate re-emit
    now[0] = 100.6
    assert tracker.should_emit() is False
    assert tracker.should_emit(force=True) is True

    # Complete all bytes -> ETA becomes 0.0
    now[0] = 102.0
    tracker.advance(750, delta_items=2)
    snap2 = tracker.snapshot()
    assert snap2["progress"] == pytest.approx(1.0)
    assert snap2["eta_seconds"] == 0.0
    assert snap2["items_done"] == 2
    assert snap2["items_total"] == 2


def test_transfer_progress_tracker_item_only_eta():
    now = [50.0]
    tracker = TransferProgressTracker(
        total_items=4,
        min_eta_elapsed_s=0.25,
        clock=lambda: now[0],
    )
    now[0] = 52.0
    tracker.advance(0, delta_items=2, detail="Loading pipeline components")
    snap = tracker.snapshot()
    assert snap["progress"] == pytest.approx(0.5)
    assert snap["eta_seconds"] == pytest.approx(2.0)
    assert snap["bytes_done"] is None


def test_tqdm_progress_hook_captures_disabled_hf_download_bars():
    now = [10.0]
    events: list[RenderStatusEvent] = []

    with TqdmProgressHook(
        model_name="Flux Klein",
        on_status=events.append,
        min_emit_interval_s=0.0,
        clock=lambda: now[0],
    ):
        fetch_bar = tqdm(
            total=2,
            desc="Fetching 2 files",
            unit="it",
            disable=True,
        )
        shard1 = tqdm(
            total=1000,
            desc="model-00001-of-00002.safetensors",
            unit="B",
            unit_scale=True,
            disable=True,
        )
        shard2 = tqdm(
            total=1000,
            desc="model-00002-of-00002.safetensors",
            unit="B",
            unit_scale=True,
            disable=True,
        )

        now[0] = 11.0
        shard1.update(500)
        now[0] = 12.0
        shard1.update(500)
        shard1.close()
        fetch_bar.update(1)

        now[0] = 13.0
        shard2.update(1000)
        shard2.close()
        fetch_bar.update(1)
        fetch_bar.close()

    dl_events = [e for e in events if e.stage == "downloading_model"]
    assert dl_events, "Expected downloading_model events from disabled tqdm byte bars"

    mid = next(e for e in dl_events if e.bytes_done == 500)
    assert mid.bytes_total == 2000
    assert mid.progress == pytest.approx(0.25)
    assert mid.items_total == 2
    assert mid.rate_bps is not None and mid.rate_bps > 0
    assert mid.eta_seconds is not None and mid.eta_seconds > 0
    assert mid.model_name == "Flux Klein"

    final = dl_events[-1]
    assert final.bytes_done == 2000
    assert final.bytes_total == 2000
    assert final.progress == pytest.approx(1.0)
    assert final.eta_seconds == 0.0


def test_tqdm_progress_hook_captures_loading_iter_and_restores_on_error():
    now = [20.0]
    events: list[RenderStatusEvent] = []
    orig_update = tqdm.update

    with pytest.raises(RuntimeError, match="boom"):
        with TqdmProgressHook(
            model_name="SDXL",
            on_status=events.append,
            min_emit_interval_s=0.0,
            clock=lambda: now[0],
        ):
            for _ in tqdm(
                range(3),
                desc="Loading pipeline components...",
                disable=True,
            ):
                now[0] += 0.5
            raise RuntimeError("boom")

    # Hook must cleanly restore tqdm.std.tqdm methods even after an exception
    assert tqdm.update is orig_update

    load_events = [e for e in events if e.stage == "loading_model"]
    assert any(
        e.items_done == 3 and e.items_total == 3 and e.progress == pytest.approx(1.0)
        for e in load_events
    )


@pytest.mark.asyncio
async def test_sync_batch_assets_emits_progress_and_bytes(tmp_path):
    loras_dir = tmp_path / "loras"
    loras_dir.mkdir()
    lora_file = loras_dir / "big_style.safetensors"
    payload = b"x" * (600 * 1024)  # 600 KiB -> multiple 256 KiB upload chunks
    lora_file.write_bytes(payload)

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
        params=make_params(lora_keys=["big_style.safetensors"], lora_strengths=[0.7])
    )
    manifest = collect_batch_assets([item], hash_cache=cache, loras_dir=loras_dir)
    headers = {"Authorization": "Bearer tok"}
    events: list[RenderStatusEvent] = []

    async with AsyncClient(
        transport=ASGITransport(app=node_app), base_url="http://node"
    ) as c:
        uploaded = await sync_batch_assets(
            c, "http://node", headers, manifest, on_progress=events.append
        )

    assert uploaded == 1
    assert any(e.stage == "checking_assets" for e in events)
    upload_events = [e for e in events if e.stage == "uploading_assets"]
    assert upload_events
    assert upload_events[0].bytes_total == len(payload)
    assert upload_events[0].detail == "big_style.safetensors"
    assert upload_events[-1].bytes_done == len(payload)
    assert upload_events[-1].bytes_total == len(payload)
    assert upload_events[-1].items_done == 1
    assert upload_events[-1].items_total == 1
    assert upload_events[-1].progress == pytest.approx(1.0)
