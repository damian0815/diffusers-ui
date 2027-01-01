"""Unit tests for RenderBackend / BackendLifecycle protocols and LocalRenderBackend."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image as PILImage

from backend.domain import QueueItem
from backend.model_registry.registry import ModelEntry
from backend.pipeline.worker import PipelineWorker
from backend.render_backend.local import LocalRenderBackend
from backend.render_backend.protocol import (
    BackendLifecycle,
    BackendUnavailableEvent,
    BatchCompletedEvent,
    BatchProcessingEvent,
    CompletedGeneration,
    LifecycleConfig,
    ManualLifecycle,
    PreviewFrameEvent,
    RenderBackend,
)
from tests.conftest import make_params


def test_manual_lifecycle_conforms_and_is_noop():
    cfg = LifecycleConfig(provider="manual", start_cmd="echo start", idle_timeout_s=300)
    assert LifecycleConfig.from_dict(cfg.to_dict()) == cfg
    lc = ManualLifecycle(cfg)
    assert isinstance(lc, BackendLifecycle)


@pytest.mark.asyncio
async def test_manual_lifecycle_methods():
    lc = ManualLifecycle()
    assert await lc.is_running() is True
    await lc.ensure_started()
    await lc.stop()
    assert await lc.is_running() is True


def test_local_render_backend_conforms_to_protocol():
    loader = MagicMock()
    backend = LocalRenderBackend(loader=loader)
    assert isinstance(backend, RenderBackend)
    assert backend.loaded_model_key is None


@pytest.mark.asyncio
async def test_worker_consumes_custom_render_backend_stream(tmp_path, monkeypatch):
    from backend import config as cfg_mod

    monkeypatch.setattr(cfg_mod.settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(cfg_mod.settings, "thumbnails_dir", tmp_path / "images" / "thumbs")

    class FakeBackend:
        loaded_model_key = "fake_model"
        max_batch_size = 0
        probe_batch_size = 2
        vae_slicing = False

        def set_max_batch_size(self, n: int) -> None:
            self.max_batch_size = n

        def set_vae_slicing(self, enabled: bool) -> None:
            self.vae_slicing = enabled

        def save_batch_state(self) -> None:
            pass

        def load_batch_state(self) -> None:
            pass

        async def get_max_batch_size(self, pixel_area: int, model_entry=None) -> int:
            return 2

        async def render_batch(self, batch, model_entry):
            yield BatchProcessingEvent(item_ids=[i.item_id for i in batch])
            yield PreviewFrameEvent(
                item_id=batch[0].item_id,
                step=1,
                total_steps=4,
                jpeg_bytes=b"\xff\xd8\xff",
            )
            yield BatchCompletedEvent(
                images=[
                    CompletedGeneration(
                        item_id=batch[0].item_id,
                        pil_image=PILImage.new("RGB", (64, 64), "red"),
                        width=64,
                        height=64,
                        effective_null_conditioning="empty",
                        nag_ran=False,
                    )
                ],
                elapsed_seconds=0.5,
            )

        def request_cancel(self) -> None:
            pass

        async def cancel(self) -> None:
            pass

        async def unload_model(self) -> bool:
            self.loaded_model_key = None
            return True

    backend = FakeBackend()
    assert isinstance(backend, RenderBackend)

    queue = MagicMock()
    queue.mark_processing = AsyncMock()
    queue.mark_completed = AsyncMock()
    queue.requeue_items = AsyncMock()

    registry = MagicMock()
    registry.get.return_value = ModelEntry(
        key="fake_model", name="Fake", base="sd-1", source="org/fake", source_type="hf_repo_id"
    )
    broadcaster = MagicMock()
    broadcaster.broadcast = AsyncMock()
    broadcaster.broadcast_event = AsyncMock()

    worker = PipelineWorker(
        queue=queue,
        registry=registry,
        broadcaster=broadcaster,
        render_backend=backend,
    )

    item = QueueItem(params=make_params(model_key="fake_model", null_conditioning="trained"))
    oom = await worker._run_batch([item])
    assert oom is False
    queue.mark_processing.assert_awaited_once_with(item)
    broadcaster.broadcast.assert_awaited_once_with(item.item_id, 1, 4, b"\xff\xd8\xff")
    queue.mark_completed.assert_awaited_once()
    assert item.params.null_conditioning == "empty"


@pytest.mark.asyncio
async def test_worker_requeues_items_on_backend_unavailable():
    class UnavailableBackend:
        loaded_model_key = None
        max_batch_size = 0
        probe_batch_size = 1
        vae_slicing = False

        def set_max_batch_size(self, n: int) -> None:
            pass

        def set_vae_slicing(self, enabled: bool) -> None:
            pass

        def save_batch_state(self) -> None:
            pass

        def load_batch_state(self) -> None:
            pass

        async def get_max_batch_size(self, pixel_area: int, model_entry=None) -> int:
            return 1

        async def render_batch(self, batch, model_entry):
            yield BackendUnavailableEvent(reason="all backends busy", retry_after_s=5.0)

        def request_cancel(self) -> None:
            pass

        async def cancel(self) -> None:
            pass

        async def unload_model(self) -> bool:
            return False

    queue = MagicMock()
    queue.requeue_items = AsyncMock()
    queue.mark_failed = AsyncMock()
    registry = MagicMock()
    registry.get.return_value = ModelEntry(
        key="m", name="M", base="sd-1", source="org/m", source_type="hf_repo_id"
    )
    broadcaster = MagicMock()
    broadcaster.broadcast_event = AsyncMock()

    worker = PipelineWorker(
        queue=queue,
        registry=registry,
        broadcaster=broadcaster,
        render_backend=UnavailableBackend(),
    )

    item = QueueItem(params=make_params(model_key="m"))
    oom = await worker._run_batch([item])
    assert oom is False
    queue.requeue_items.assert_awaited_once_with([item])
    queue.mark_failed.assert_not_awaited()
