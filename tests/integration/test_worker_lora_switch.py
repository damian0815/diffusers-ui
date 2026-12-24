"""Integration tests for LoRA state across model switches and pipeline reloads.

Exercises PipelineWorker._run_batch together with a real PipelineLoader and
ModelRegistry so stale worker-side LoRA tracking cannot survive a model swap
or an external PipelineLoader.unload() (e.g. trainer takeover).
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image as PILImage

from backend.config import settings
from backend.domain import ItemStatus, ModelEntry, QueueItem
from backend.model_registry.loader import PipelineLoader
from backend.model_registry.registry import ModelRegistry
from backend.pipeline.worker import PipelineWorker
from tests.conftest import make_params


class _StrictLoRAPipeline:
    """Fake DiffusionPipeline that enforces diffusers' set_adapters contract."""

    def __init__(self, label: str):
        self.label = label
        self.adapters: set[str] = set()
        self.load_calls: list[tuple[str, str]] = []
        self.unload_calls: int = 0
        self.last_set_adapters: tuple[list[str], list[float]] | None = None
        self.call_adapter_snapshots: list[tuple[list[str], list[float]] | None] = []
        self.scheduler = MagicMock()
        self.scheduler.config = {}
        self.vae = MagicMock()
        self.vae.to.return_value = self.vae
        self.components = {}

    def to(self, **kwargs):
        return self

    def load_lora_weights(self, loras_dir, weight_name, adapter_name):
        self.adapters.add(adapter_name)
        self.load_calls.append((weight_name, adapter_name))

    def enable_lora(self):
        pass

    def set_adapters(self, names, adapter_weights=None):
        missing = set(names) - self.adapters
        if missing:
            raise ValueError(
                f"Adapter name(s) {missing} not in the list of present adapters: {self.adapters}."
            )
        self.last_set_adapters = (list(names), list(adapter_weights or []))

    def unload_lora_weights(self):
        self.adapters.clear()
        self.unload_calls += 1

    def __call__(self, **kwargs):
        self.call_adapter_snapshots.append(
            self.last_set_adapters if self.adapters else None
        )
        return SimpleNamespace(images=[PILImage.new("RGB", (64, 64), "white")])


def _make_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(settings, "thumbnails_dir", tmp_path / "images" / "thumbs")
    (tmp_path / "images" / "thumbs").mkdir(parents=True, exist_ok=True)

    registry = ModelRegistry(tmp_path / "models.json")
    entry_a = registry.add(
        ModelEntry(
            key="model-a",
            name="Model A",
            base="sd-1",
            source="org/model-a",
            source_type="hf_repo_id",
            use_compel=False,
        )
    )
    entry_b = registry.add(
        ModelEntry(
            key="model-b",
            name="Model B",
            base="sd-1",
            source="org/model-b",
            source_type="hf_repo_id",
            use_compel=False,
        )
    )

    loader = PipelineLoader(registry=registry)
    queue = MagicMock()
    for name in ("mark_failed", "mark_processing", "mark_completed", "mark_cancelled"):
        setattr(queue, name, AsyncMock())
    broadcaster = MagicMock()
    broadcaster.broadcast_event = AsyncMock()

    worker = PipelineWorker(
        queue=queue,
        registry=registry,
        loader=loader,
        broadcaster=broadcaster,
        session_factory=None,
        default_board_id=None,
    )
    return worker, loader, entry_a, entry_b


def _lora_item(model_key: str, lora_key: str, strength: float = 0.8) -> QueueItem:
    item = QueueItem(
        params=make_params(
            model_key=model_key,
            width=64,
            height=64,
            steps=2,
            lora_keys=[lora_key],
            lora_strengths=[strength],
        )
    )
    item.status = ItemStatus.PROCESSING
    return item


@pytest.mark.asyncio
async def test_lora_reloads_cleanly_across_model_switch_and_external_unload(
    tmp_path, monkeypatch
):
    """Running the same LoRA after switching models — and after an external
    PipelineLoader.unload() of the same model — must load the adapter onto
    each fresh pipeline instance and complete every batch."""
    worker, loader, entry_a, entry_b = _make_worker(tmp_path, monkeypatch)
    created: list[_StrictLoRAPipeline] = []

    def fake_from_pretrained(source, **kwargs):
        pipe = _StrictLoRAPipeline(source)
        created.append(pipe)
        return pipe

    monkeypatch.setattr(worker, "_apply_scheduler", lambda *a, **k: None)

    with patch("diffusers.DiffusionPipeline.from_pretrained", side_effect=fake_from_pretrained):
        # 1. Batch on Model A with style.safetensors
        oom = await worker._run_batch([_lora_item(entry_a.key, "style.safetensors", 0.7)])
        assert oom is False
        assert len(created) == 1
        assert created[0].load_calls == [("style.safetensors", "lora_adapter_0")]
        assert created[0].last_set_adapters == (["lora_adapter_0"], [0.7])

        # 2. Switch to Model B with the SAME LoRA — must load onto Model B's pipeline
        oom = await worker._run_batch([_lora_item(entry_b.key, "style.safetensors", 0.9)])
        assert oom is False
        assert len(created) == 2
        assert created[1].load_calls == [("style.safetensors", "lora_adapter_0")]
        assert created[1].unload_calls == 0
        assert created[1].last_set_adapters == (["lora_adapter_0"], [0.9])

        # 3. External unload (e.g. trainer) then same Model B with the same LoRA
        loader.unload()
        oom = await worker._run_batch([_lora_item(entry_b.key, "style.safetensors", 0.6)])
        assert oom is False
        assert len(created) == 3
        assert created[2].load_calls == [("style.safetensors", "lora_adapter_0")]
        assert created[2].unload_calls == 0
        assert created[2].last_set_adapters == (["lora_adapter_0"], [0.6])

    worker._queue.mark_failed.assert_not_awaited()
    assert worker._queue.mark_completed.await_count == 3


@pytest.mark.asyncio
async def test_multi_lora_different_strengths_never_share_batch_and_apply_exact_weights(
    tmp_path, monkeypatch
):
    """End-to-end: queued items with the same multi-LoRA set but different
    strengths must not be grouped into one batch, must update adapter weights
    between batches without reloading, and must unload cleanly on a no-LoRA run."""
    from backend.pipeline.batcher import get_critical_params
    from backend.queue.manager import QueueManager

    worker, _loader, entry_a, _entry_b = _make_worker(tmp_path, monkeypatch)
    qm = QueueManager()
    worker._queue = qm

    item1 = await qm.enqueue(QueueItem(params=make_params(
        model_key=entry_a.key, width=64, height=64, steps=2,
        lora_keys=["a.safetensors", "b.safetensors"], lora_strengths=[1.0, 0.2],
    )))
    item2 = await qm.enqueue(QueueItem(params=make_params(
        model_key=entry_a.key, width=64, height=64, steps=2,
        lora_keys=["a.safetensors", "b.safetensors"], lora_strengths=[0.0, 0.8],
    )))
    item3 = await qm.enqueue(QueueItem(params=make_params(
        model_key=entry_a.key, width=64, height=64, steps=2,
    )))

    pipe = _StrictLoRAPipeline("org/model-a")
    monkeypatch.setattr(worker, "_apply_scheduler", lambda *a, **k: None)

    batches_run: list[list[int]] = []
    with patch("diffusers.DiffusionPipeline.from_pretrained", return_value=pipe):
        for _ in range(3):
            pivots = await qm.next_pending_batch_window(0, limit=1)
            assert pivots
            pivot = pivots[0]
            crit = get_critical_params(pivot.params)
            rest = await qm.dequeue_matching(
                lambda it, _c=crit, _r=pivot.priority_value: (
                    it.priority_value == _r and get_critical_params(it.params) == _c
                ),
                limit=3,
            )
            batch = [pivot, *rest]
            batches_run.append([i.item_id for i in batch])
            await worker._run_batch(batch)

    assert batches_run == [[item1.item_id], [item2.item_id], [item3.item_id]]
    assert pipe.call_adapter_snapshots == [
        (["lora_adapter_0", "lora_adapter_1"], [1.0, 0.2]),
        (["lora_adapter_0", "lora_adapter_1"], [0.0, 0.8]),
        None,
    ]
    assert pipe.load_calls == [
        ("a.safetensors", "lora_adapter_0"),
        ("b.safetensors", "lora_adapter_1"),
    ]
    assert pipe.unload_calls == 1
    assert pipe.adapters == set()


@pytest.mark.asyncio
async def test_worker_loads_registered_lora_in_place_by_uuid_after_rename(
    tmp_path, monkeypatch
):
    """A LoRA registered from an arbitrary directory (never copied into
    settings.loras_dir) must load from its original directory by UUID key even
    after its display name is renamed."""
    import torch
    from safetensors.torch import save_file
    from backend.model_registry.lora_registry import LoraRegistry
    from backend.model_registry.scanner import LORA_WEIGHTS_FILENAME

    worker, _loader, entry_a, _entry_b = _make_worker(tmp_path, monkeypatch)

    external_dir = tmp_path / "elsewhere" / "trained_run_42"
    external_dir.mkdir(parents=True)
    save_file(
        {"lora_te_text_model.encoder.layers.0.lora_A.weight": torch.zeros(2, 2)},
        str(external_dir / LORA_WEIGHTS_FILENAME),
    )

    lora_registry = LoraRegistry(tmp_path / "loras.json")
    lora_entry = lora_registry.register(external_dir)
    lora_registry.rename(lora_entry.key, "My Custom LoRA Name")
    worker._lora_registry = lora_registry

    loaded_dirs: list[tuple] = []

    class _RecordingPipeline(_StrictLoRAPipeline):
        def load_lora_weights(self, loras_dir, weight_name, adapter_name):
            loaded_dirs.append((loras_dir, weight_name, adapter_name))
            super().load_lora_weights(loras_dir, weight_name, adapter_name)

    pipe = _RecordingPipeline("org/model-a")
    monkeypatch.setattr(worker, "_apply_scheduler", lambda *a, **k: None)

    with patch("diffusers.DiffusionPipeline.from_pretrained", return_value=pipe):
        oom = await worker._run_batch([_lora_item(entry_a.key, lora_entry.key, 0.75)])

    assert oom is False
    assert loaded_dirs == [(external_dir.resolve(), LORA_WEIGHTS_FILENAME, "lora_adapter_0")]
    assert pipe.last_set_adapters == (["lora_adapter_0"], [0.75])


