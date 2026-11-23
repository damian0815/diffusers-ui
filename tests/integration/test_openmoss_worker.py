"""Worker-level coverage for openmoss (bead diffusers-ui-2e7.4).

The MOSS-Image custom pipeline accepts NO callback_on_step_end, so:
  * the call kwargs must not contain SD-era knobs the remote code rejects;
  * in-flight cancellation rides the temporary scheduler.step wrapper the
    worker installs around the run — and must never leak it;
  * dims are snapped to multiples of 16 (the pipeline hard-raises otherwise);
  * sampler/prediction_type are ignored (serialized scheduler stays).
"""
import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from backend.config import settings
from backend.domain import ItemStatus, ModelEntry, QueueItem, make_params
from backend.pipeline.worker import PipelineWorker

from tests.conftest import FakeMOSSPipeline, FakeMOSSScheduler


def make_moss_entry(**overrides) -> ModelEntry:
    defaults = dict(key="mk", name="MOSS", base="openmoss",
                    source="OpenMOSS-Team/MOSS-Image-Base",
                    source_type="hf_repo_id")
    return ModelEntry(**{**defaults, **overrides})


def _worker_with(tmp_path, monkeypatch, moss_pipeline, entry=None):
    monkeypatch.setattr(settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(settings, "thumbnails_dir", tmp_path / "images" / "thumbs")
    worker = PipelineWorker(
        queue=MagicMock(), registry=MagicMock(),
        loader=MagicMock(), broadcaster=MagicMock(),
        session_factory=None, default_board_id=None,
    )
    for name in ("mark_failed", "mark_processing", "mark_completed", "mark_cancelled"):
        setattr(worker._queue, name, AsyncMock())
    worker._broadcaster.broadcast_event = AsyncMock()
    worker._registry.get.return_value = entry or make_moss_entry()
    worker._loader.load.return_value = moss_pipeline
    return worker


def _item(**overrides) -> QueueItem:
    params = make_params(model_key="mk", **overrides)
    return QueueItem(params=params)


@pytest.mark.asyncio
async def test_call_kwargs_exclude_rejected_params(tmp_path, monkeypatch, moss_pipeline):
    """No callback/SD-era kwargs reach the remote __call__; dims are 16-snapped."""
    worker = _worker_with(tmp_path, monkeypatch, moss_pipeline)
    item = _item(width=500, height=600, steps=4, sampler="euler_a",
                 cfg=3.0, prediction_type="v_prediction",
                 cfg_rescale_multiplier=0.7)
    item.status = ItemStatus.PROCESSING
    oom = await worker._run_batch([item])
    assert oom is False

    kw = moss_pipeline.last_kwargs
    for banned in ("callback_on_step_end", "callback_on_step_end_tensor_inputs",
                   "guidance_rescale", "prediction_type", "uncond_skip_layers",
                   "slg_layers", "slg_scale"):
        assert banned not in kw, f"{banned} leaked into the openmoss call"
    assert kw["width"] % 16 == 0 and kw["height"] % 16 == 0
    assert (kw["width"], kw["height"]) == (496, 608)  # rounded from 500x600
    assert kw["guidance_scale"] == 3.0
    assert kw["num_inference_steps"] == 4
    # negative prompt goes through as a plain string (compel=False)
    assert isinstance(kw["prompt"], str)
    worker._queue.mark_completed.assert_awaited_once()


@pytest.mark.asyncio
async def test_scheduler_never_swapped_for_openmoss(tmp_path, monkeypatch, moss_pipeline):
    """caps.scheduler_swap=False: _apply_scheduler must not touch the pipeline."""
    worker = _worker_with(tmp_path, monkeypatch, moss_pipeline)
    sched_id = id(moss_pipeline.scheduler)
    item = _item(sampler="dpmpp_2m", width=512, height=512)
    item.status = ItemStatus.PROCESSING
    await worker._run_batch([item])
    assert id(moss_pipeline.scheduler) == sched_id


@pytest.mark.asyncio
async def test_cancel_midrun_restores_step_and_marks_cancelled(
        tmp_path, monkeypatch, moss_pipeline):
    """Cancel set after step 2: wrapper raises at the next boundary; the
    scheduler.step is restored to the ORIGINAL bound method (no leak)."""
    worker = _worker_with(tmp_path, monkeypatch, moss_pipeline)

    def poke(n: int):
        if n >= 2:
            worker._cancel_event.set()

    moss_pipeline.scheduler.mid_run = poke
    original_step = moss_pipeline.scheduler.step  # bound method, pre-wrap

    item = _item(width=512, height=512, steps=8)
    item.status = ItemStatus.PROCESSING
    oom = await worker._run_batch([item])
    assert oom is False

    worker._queue.mark_cancelled.assert_awaited_once()
    event_types = [c.args[0] for c in worker._broadcaster.broadcast_event.await_args_list]
    assert "queue_item_cancelled" in event_types
    # wrapper must not leak: the restored method is the original again —
    # calling it with the event STILL set must not raise GenerationCancelled
    assert moss_pipeline.scheduler.step.__func__ is original_step.__func__
    worker._cancel_event.set()
    moss_pipeline.scheduler.step(None, 0, None)  # original ignores the event


@pytest.mark.asyncio
async def test_step_wrapper_restored_after_upstream_failure(
        tmp_path, monkeypatch, moss_pipeline):
    """Even when generation raises a real error, the wrapper never leaks."""
    worker = _worker_with(tmp_path, monkeypatch, moss_pipeline)
    moss_pipeline.scheduler.explode_at = 1
    original_step = moss_pipeline.scheduler.step

    item = _item(width=512, height=512)
    item.status = ItemStatus.PROCESSING
    oom = await worker._run_batch([item])
    assert oom is False
    worker._queue.mark_failed.assert_awaited_once()
    assert moss_pipeline.scheduler.step.__func__ is original_step.__func__


@pytest.mark.asyncio
async def test_cancel_at_last_step_boundary_still_completes(
        tmp_path, monkeypatch, moss_pipeline):
    """Cancel raised exactly at the final step boundary: the run has no next
    step to check it on, so the item completes — and the wrapper is restored
    anyway. (Cancellation is honored at step boundaries, not preemptively.)"""
    worker = _worker_with(tmp_path, monkeypatch, moss_pipeline)

    def poke(n: int):
        if n >= 1:
            worker._cancel_event.set()

    moss_pipeline.scheduler.mid_run = poke
    original_step = moss_pipeline.scheduler.step

    item = _item(width=512, height=512, steps=1)
    item.status = ItemStatus.PROCESSING
    oom = await worker._run_batch([item])
    assert oom is False
    worker._queue.mark_completed.assert_awaited_once()
    assert moss_pipeline.scheduler.step.__func__ is original_step.__func__


@pytest.mark.asyncio
async def test_feature_guard_img2img_fails_without_load(tmp_path, monkeypatch, moss_pipeline):
    """img2img on openmoss fails via the capability guard — pipeline never runs."""
    worker = _worker_with(tmp_path, monkeypatch, moss_pipeline)
    item = _item(width=512, height=512, init_image="src.png")
    oom = await worker._run_batch([item])
    assert oom is False
    worker._loader.load.assert_not_called()
    assert moss_pipeline.last_kwargs is None
