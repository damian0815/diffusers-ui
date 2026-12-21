"""Integration tests for NAG end-to-end (diffusers-ui-cx3).

Runs the real PipelineWorker against a tiny FAKE Z-Image pipeline whose
transformer is the actual (tiny) ZImageTransformer2DModel. That means the real
``nag_context`` hook executes inside the real batch path, and the recorded
gallery metadata reflects whether NAG actually ran — no mocking of the hook.

Coverage:
  * enqueue Z-Image-Turbo at cfg=0 with a weighted negative + nag_scale →
    NAG runs, negative_prompt_embeds reach the hook, gallery records nag_scale.
  * a blank negative, cfg>1, or nag_scale=1.0 → NAG does NOT run, gallery
    nag columns are NULL.
  * API range validation rejects illegal NAG hyper-parameters (422).
  * CFG<=1.0 runs keep negative_prompt_embeds for the pipeline's own branch.
"""
import asyncio
import contextlib
import time

import pytest
import torch
from PIL import Image as PILImage
from types import SimpleNamespace

from diffusers import ZImageTransformer2DModel
from backend.model_registry.loader import PipelineLoader
from tests.conftest import make_enqueue_body

HF_SOURCE = "Tongyi-MAI/Z-Image-Turbo"


def _tiny_zimage_transformer() -> ZImageTransformer2DModel:
    return ZImageTransformer2DModel(
        dim=32, n_layers=2, n_refiner_layers=1, n_heads=4, n_kv_heads=4,
        cap_feat_dim=16, qk_norm=True, axes_dims=[4, 2, 2], axes_lens=[128, 16, 16],
    )


class FakeZImagePipeline:
    """Minimal stand-in for ZImagePipeline. Drives the REAL nag_context hook by
    running the tiny transformer once inside ``__call__``.

    Both prompt paths are exercised:
      * compel ON  → the worker calls build_zimage_prompt_embeds (monkeypatched
        below) and gets prompt_embeds / negative_prompt_embeds lists.
      * compel OFF → the worker passes raw strings and calls encode_prompt.
    """

    def __init__(self):
        self.transformer = _tiny_zimage_transformer()
        # The worker wraps scheduler.step to stash x̂₀ for taef1 previews; the
        # fake pipeline never calls it, but the save/restore must find it.
        self.scheduler = SimpleNamespace(
            config={}, step=lambda *a, **k: None,
        )
        self._execution_device = torch.device("cpu")
        self.last_call_kwargs: dict | None = None
        self.calls = 0

    def _batch_n(self, kwargs):
        gen = kwargs.get("generator")
        if isinstance(gen, list):
            return len(gen)
        pe = kwargs.get("prompt_embeds")
        if isinstance(pe, list):
            return len(pe)
        p = kwargs.get("prompt")
        return len(p) if isinstance(p, list) else 1

    def encode_prompt(self, prompt=None, device=None,
                     do_classifier_free_guidance=True, negative_prompt=None,
                     **kwargs):
        prompts = prompt if isinstance(prompt, list) else [prompt]
        embeds = [torch.randn(6, 16) for _ in prompts]  # [L, cap_feat_dim]
        if do_classifier_free_guidance and negative_prompt is not None:
            neg = negative_prompt if isinstance(negative_prompt, list) else [negative_prompt]
            return embeds, [torch.randn(5, 16) for _ in neg]
        return embeds, []

    def __call__(self, **kwargs):
        self.calls += 1
        self.last_call_kwargs = kwargs
        n = self._batch_n(kwargs)
        x = [torch.randn(16, 1, 8, 8) for _ in range(n)]
        t = torch.full((n,), 500.0)
        cap_feats = kwargs.get("prompt_embeds") or [torch.randn(6, 16) for _ in range(n)]
        with torch.no_grad():
            # Real transformer forward → fires the installed nag_context hook.
            self.transformer(x, t, cap_feats, return_dict=False)
        size = (int(kwargs.get("width", 512)), int(kwargs.get("height", 512)))
        return SimpleNamespace(images=[PILImage.new("RGB", size, "white")
                                       for _ in range(n)])


@pytest.fixture
async def zimage_client(client, monkeypatch):
    """Client whose loader returns a fresh FakeZImagePipeline with the compel
    encoder monkeypatched to emit negative embeddings (so the NAG hook gets a
    genuine list-of-tensors conditioning), with the worker task driven
    manually (ASGITransport skips lifespan)."""
    pipeline = FakeZImagePipeline()
    monkeypatch.setattr(PipelineLoader, "load",
                        lambda self, entry, vae_slicing=False: pipeline)

    def fake_build_zimage(pipe, prompts, neg_prompts):
        return {
            "prompt": None,
            "negative_prompt": None,
            "prompt_embeds": [torch.randn(6, 16) for _ in prompts],
            "negative_prompt_embeds": [torch.randn(5, 16) for _ in neg_prompts],
        }

    monkeypatch.setattr(
        "backend.pipeline.worker.build_zimage_prompt_embeds", fake_build_zimage)
    worker = client._transport.app.state.worker
    task = asyncio.create_task(worker.run())
    try:
        yield client, pipeline
    finally:
        await worker.stop()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _install(client, name="Z-Image-Turbo", use_compel=True):
    resp = await client.post(
        f"/api/v2/models/install?source={HF_SOURCE}",
        json={"name": name, "base": "zimage", "source_type": "hf_repo_id",
              "use_compel": use_compel},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["key"]


async def _enqueue(client, model_key, **over):
    body = make_enqueue_body()
    body["batch"].update({"model_key": model_key, **over})
    resp = await client.post("/api/v1/queue/default/enqueue_batch", json=body)
    return resp.status_code, resp.json()


async def _wait_done(client, item_id, timeout=15.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        r = await client.get(f"/api/v1/queue/default/i/{item_id}")
        status = r.json()["status"]
        if status in ("completed", "failed", "cancelled"):
            return r.json()
        await asyncio.sleep(0.03)
    pytest.fail(f"item {item_id} never finished")


async def _image_meta(client, image_name, timeout=10.0):
    """The worker marks the item completed BEFORE the gallery row commits, so
    poll the metadata endpoint instead of racing the write."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        r = await client.get(f"/api/v1/images/i/{image_name}/metadata")
        if r.status_code == 200:
            return r.json()
        await asyncio.sleep(0.05)
    pytest.fail(f"metadata for {image_name} never appeared ({r.status_code})")


# ── happy path: turbo + weighted negative + strength ─────────────────────

@pytest.mark.asyncio
async def test_turbo_negative_runs_nag_and_records_metadata(zimage_client):
    client, pipeline = zimage_client
    key = await _install(client)

    status, data = await _enqueue(
        client, key, cfg=0.0, steps=3, negative_prompt="(blue:0.5)",
        nag_scale=3.5, nag_tau=2.0, nag_alpha=0.4,
    )
    assert status == 200, data
    item = await _wait_done(client, data["items"][0]["item_id"])
    assert item["status"] == "completed", item

    assert pipeline.calls >= 1
    # Compel produced a positive prompt_embeds list (still handed to the
    # pipeline) and the worker pulled the negatives out (CFG==0 → NAG owns
    # the negative stream).
    assert pipeline.last_call_kwargs.get("prompt_embeds") is not None
    assert "negative_prompt_embeds" not in pipeline.last_call_kwargs

    meta = await _image_meta(client, item["output_image_name"])
    assert meta["nag_scale"] == pytest.approx(3.5)
    assert meta["nag_tau"] == pytest.approx(2.0)
    assert meta["nag_alpha"] == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_blank_negative_does_not_run_nag(zimage_client):
    client, pipeline = zimage_client
    key = await _install(client)
    status, data = await _enqueue(client, key, cfg=0.0, steps=2, negative_prompt="")
    assert status == 200
    item = await _wait_done(client, data["items"][0]["item_id"])
    assert item["status"] == "completed", item
    meta = await _image_meta(client, item["output_image_name"])
    assert meta["nag_scale"] is None
    assert meta["nag_tau"] is None
    assert meta["nag_alpha"] is None


@pytest.mark.asyncio
async def test_nag_scale_one_is_off(zimage_client):
    client, pipeline = zimage_client
    key = await _install(client)
    status, data = await _enqueue(
        client, key, cfg=0.0, steps=2, negative_prompt="furry", nag_scale=1.0,
    )
    assert status == 200
    item = await _wait_done(client, data["items"][0]["item_id"])
    meta = await _image_meta(client, item["output_image_name"])
    assert meta["nag_scale"] is None


@pytest.mark.asyncio
async def test_cfg_above_one_keeps_pipeline_cfg_no_nag(zimage_client):
    """A non-distilled Z-Image (name without 'turbo') at cfg=4 with a
    negative: real CFG path, NAG must not stack and must not record. The
    pipeline keeps its own negative_prompt_embeds (worker did not strip)."""
    client, pipeline = zimage_client
    key = await _install(client, name="Z-Image-Base")
    status, data = await _enqueue(
        client, key, cfg=4.0, steps=2, negative_prompt="modern architecture",
        nag_scale=3.0,
    )
    assert status == 200
    item = await _wait_done(client, data["items"][0]["item_id"])
    assert item["status"] == "completed", item
    meta = await _image_meta(client, item["output_image_name"])
    assert meta["nag_scale"] is None
    assert pipeline.last_call_kwargs.get("negative_prompt_embeds") is not None


# ── API validation ───────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("over", [
    {"nag_scale": 0.5},      # < 1.0
    {"nag_scale": 0.0},
    {"nag_tau": 0.0},        # <= 0.0
    {"nag_tau": -1.0},
    {"nag_alpha": -0.1},     # outside [0,1]
    {"nag_alpha": 1.5},
])
async def test_enqueue_rejects_illegal_nag_params(zimage_client, over):
    client, _ = zimage_client
    key = await _install(client)
    status, data = await _enqueue(client, key, cfg=0.0, **over)
    assert status == 422, (status, data, over)
    assert "detail" in data


@pytest.mark.asyncio
async def test_bases_endpoint_serves_nag_capability(zimage_client):
    client, _ = zimage_client
    rows = {b["id"]: b for b in (await client.get("/api/v2/models/bases")).json()["bases"]}
    assert rows["zimage"]["capabilities"]["nag"] is True
    assert rows["sana"]["capabilities"]["nag"] is False
    assert rows["krea2"]["capabilities"]["nag"] is False
