"""API-level coverage for openmoss models (bead diffusers-ui-2e7.6):
install → scan → register → list → enqueue → cancel/resubmit against the
fake MOSS-Image pipeline (tests/conftest.py FakeMOSSPipeline)."""
import asyncio
import contextlib
import json
import time

import pytest

from backend.model_registry.loader import PipelineLoader
from tests.conftest import FakeMOSSScheduler, make_enqueue_body

HF_SOURCE = "OpenMOSS-Team/MOSS-Image-Base"


@pytest.fixture
async def moss_client(client, monkeypatch, moss_pipeline, mock_pipeline):
    """Client whose loader hands the fake MOSS pipeline to openmoss entries.

    NOTE: httpx's ASGITransport does NOT run the app lifespan, so the worker
    task the fixture's lifespan would normally start must be driven here.
    """
    def fake_load(self, entry, vae_slicing=False):
        return moss_pipeline if entry.base == "openmoss" else mock_pipeline

    monkeypatch.setattr(PipelineLoader, "load", fake_load)
    worker = client._transport.app.state.worker
    task = asyncio.create_task(worker.run())
    try:
        yield client
    finally:
        await worker.stop()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _install(client, source=HF_SOURCE, source_type="hf_repo_id",
                   name="MOSS-Image", **body_over) -> str:
    body = {"name": name, "base": "openmoss", "source_type": source_type, **body_over}
    resp = await client.post(f"/api/v2/models/install?source={source}", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["key"]


async def _wait_status(client, item_id: int, wanted: tuple[str, ...],
                       timeout: float = 10.0) -> str:
    deadline = time.perf_counter() + timeout
    status = "?"
    while time.perf_counter() < deadline:
        resp = await client.get(f"/api/v1/queue/default/i/{item_id}")
        assert resp.status_code == 200
        status = resp.json()["status"]
        if status in wanted:
            return status
        await asyncio.sleep(0.02)
    pytest.fail(f"item {item_id} never reached {wanted} (last={status})")


async def _enqueue(client, model_key: str, **batch_over) -> int:
    body = make_enqueue_body()
    body["batch"].update({"model_key": model_key, **batch_over})
    resp = await client.post("/api/v1/queue/default/enqueue_batch", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["items"][0]["item_id"]


# ── 1. registration round-trips for both source types ─────────────────────

@pytest.mark.asyncio
async def test_register_hf_repo_id_roundtrip(moss_client):
    key = await _install(moss_client)
    resp = await moss_client.get("/api/v2/models/")
    assert resp.status_code == 200
    models = {m["key"]: m for m in resp.json()["models"]}
    assert key in models
    m = models[key]
    assert m["base"] == "openmoss"
    assert m["source"] == HF_SOURCE
    assert m["source_type"] == "hf_repo_id"
    assert m["quantization"] is None


@pytest.mark.asyncio
async def test_register_local_path_roundtrip(moss_client, tmp_path):
    d = tmp_path / "MOSS-Image-Base"
    d.mkdir()
    key = await _install(moss_client, source=str(d), source_type="local_path")
    resp = await moss_client.get("/api/v2/models/")
    m = {x["key"]: x for x in resp.json()["models"]}[key]
    assert m["base"] == "openmoss"
    assert m["source_type"] == "local_path"


# ── 2. quantization accepted for openmoss (bead 2e7.8 landed); bogus still
# rejected by the shared VALID_QUANTIZATIONS gate.

@pytest.mark.asyncio
@pytest.mark.parametrize("quant", ["int8", "int4"])
async def test_register_accepts_quantization(moss_client, quant):
    key = await _install(moss_client, name=f"MOSS {quant}", quantization=quant)
    resp = await moss_client.get("/api/v2/models/")
    m = {x["key"]: x for x in resp.json()["models"]}[key]
    assert m["quantization"] == quant


@pytest.mark.asyncio
async def test_register_bogus_quantization_rejected(moss_client):
    body = {"name": "MOSS fp8", "base": "openmoss",
            "source_type": "hf_repo_id", "quantization": "fp8"}
    resp = await moss_client.post(f"/api/v2/models/install?source={HF_SOURCE}", json=body)
    assert resp.status_code == 400
    assert "fp8" in resp.json()["detail"]


# ── 3. scan detects MOSS-Image pipelines ──────────────────────────────────

@pytest.mark.asyncio
async def test_scan_detects_openmoss_candidate(moss_client, tmp_path):
    d = tmp_path / "MOSS-Image-Base"
    d.mkdir()
    (d / "model_index.json").write_text(json.dumps({
        "_class_name": "MOSSImagePipeline",
        "transformer": ["custom", "MOSSImageTransformer"],
        "vae": ["diffusers", "AutoencoderKLFlux2"],
    }))
    (d / "pipeline_moss_image.py").write_text("# remote code\n")

    resp = await moss_client.get(f"/api/v2/models/scan_local_dir?path={tmp_path}")
    assert resp.status_code == 200
    cands = [c for c in resp.json()["candidates"] if c["name"] == "MOSS-Image-Base"]
    assert len(cands) == 1
    assert cands[0]["base"] == "openmoss"
    assert cands[0].get("kind", "model") == "model"


# ── 4. enqueue with an invalid-for-openmoss sampler completes untouched ───

@pytest.mark.asyncio
async def test_enqueue_dpmpp_completes_and_scheduler_untouched(moss_client, moss_pipeline):
    sched_before = moss_pipeline.scheduler
    key = await _install(moss_client)
    item_id = await _enqueue(moss_client, key, sampler="dpmpp",
                             width=500, height=600, steps=4, cfg=3.0,
                             cfg_rescale_multiplier=0.7, prediction_type="v_prediction")
    assert await _wait_status(moss_client, item_id, ("completed",)) == "completed"

    kw = moss_pipeline.last_kwargs
    assert kw is not None
    # swap was SKIPPED, not merely absent-from-kwargs: same object, fake class
    assert moss_pipeline.scheduler is sched_before
    assert isinstance(moss_pipeline.scheduler, FakeMOSSScheduler)
    # snapped to multiples of 16 even though the user entered 500x600
    assert (kw["width"], kw["height"]) == (496, 608)
    # remote code rejects all of these; the fake would have TypeError'd
    for banned in ("callback_on_step_end", "callback_on_step_end_tensor_inputs",
                   "guidance_rescale", "prediction_type", "uncond_skip_layers"):
        assert banned not in kw


# ── 5. resubmit + persisted queue round-trip ──────────────────────────────

@pytest.mark.asyncio
async def test_resubmit_openmoss_item_roundtrip(moss_client):
    key = await _install(moss_client)
    item_id = await _enqueue(moss_client, key, steps=4)
    assert await _wait_status(moss_client, item_id, ("completed",)) == "completed"

    resp = await moss_client.post(f"/api/v1/queue/default/i/{item_id}/resubmit")
    assert resp.status_code == 200
    new_id = resp.json()["item_id"]
    assert new_id != item_id
    assert await _wait_status(moss_client, new_id, ("completed",)) == "completed"

    resp = await moss_client.get("/api/v1/queue/default/?limit=200")
    assert resp.status_code == 200
    ids = {it["item_id"] for it in resp.json()["items"]}
    assert {item_id, new_id} <= ids


# ── 6. cancel-current ends an openmoss run within one step boundary ───────

@pytest.mark.asyncio
async def test_cancel_current_openmoss_via_scheduler_wrapper(moss_client, moss_pipeline):
    def slow_first_step(n: int):
        if n == 1:
            time.sleep(0.4)   # in the worker thread; leaves a cancel window

    moss_pipeline.scheduler.mid_run = slow_first_step
    original_step = moss_pipeline.scheduler.step  # bound method, pre-wrap

    key = await _install(moss_client)
    item_id = await _enqueue(moss_client, key, steps=8)

    # wait until the run actually started, then cancel in-flight
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        st = (await moss_client.get(f"/api/v1/queue/default/i/{item_id}")).json()["status"]
        if st == "processing":
            break
        await asyncio.sleep(0.01)

    resp = await moss_client.put("/api/v1/queue/default/cancel_current")
    assert resp.status_code == 200
    assert await _wait_status(moss_client, item_id, ("cancelled",)) == "cancelled"

    # the endpoint marks items cancelled immediately; wait for the WORKER
    # thread to actually unwind the run (pipeline called + wrapper restored).
    # While the wrapper is still installed, scheduler.step is the plain
    # _cancel_step function — __func__ only exists once restored/bound.
    expected_fn = original_step.__func__

    def _step_restored() -> bool:
        return getattr(moss_pipeline.scheduler.step, "__func__", None) is expected_fn

    deadline = time.perf_counter() + 2.0
    while time.perf_counter() < deadline:
        if moss_pipeline.last_kwargs is not None and _step_restored():
            break
        await asyncio.sleep(0.02)

    # the run really went through the wrapped scheduler and aborted within
    # one step boundary of the cancel signal
    assert moss_pipeline.last_kwargs is not None
    assert moss_pipeline.scheduler.step_count <= 3
    assert _step_restored()
    # restored step no longer consults any cancel machinery:
    moss_pipeline.scheduler.step(None, 0, None)
