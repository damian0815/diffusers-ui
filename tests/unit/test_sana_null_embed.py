"""Unit tests for the SANA trained-CFG-null sidecar discovery (diffusers-ui-vus).

Covers ``backend.model_registry.loader._attach_sana_null_embed``: filename
matching against the model source, shape validation against the transformer's
caption_channels, and the silent no-op paths.
"""
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from backend.config import settings
from backend.model_registry.loader import _attach_sana_null_embed


def _fake_pipeline(caption_channels=16):
    config = SimpleNamespace(caption_channels=caption_channels)
    return SimpleNamespace(transformer=SimpleNamespace(config=config))


def _entry(source):
    return SimpleNamespace(source=source)  # the helper only reads .source


def _write(tmp_path, name, y, key="y_embedding"):
    save_file({key: y}, str(tmp_path / f"{name}.safetensors"))


def test_sidecar_found_by_repo_basename_when_source_has_diffusers_suffix(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "sana_null_embeds_dir", tmp_path)
    y = torch.randn(300, 16)
    _write(tmp_path, "SANA1.5_1.6B_1024px", y)

    pipe = _fake_pipeline()
    _attach_sana_null_embed(pipe, _entry("Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers"))

    assert torch.equal(pipe._sana_null_embed, y)


def test_sidecar_found_by_exact_local_dir_basename(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "sana_null_embeds_dir", tmp_path)
    y = torch.randn(300, 16)
    _write(tmp_path, "my_sana_merge", y)

    pipe = _fake_pipeline()
    _attach_sana_null_embed(pipe, _entry("/models/my_sana_merge"))

    assert torch.equal(pipe._sana_null_embed, y)


def test_wrong_caption_channels_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "sana_null_embeds_dir", tmp_path)
    _write(tmp_path, "sana_model", torch.randn(300, 999))  # transformer wants 16

    pipe = _fake_pipeline()
    _attach_sana_null_embed(pipe, _entry("acme/sana_model"))

    assert not hasattr(pipe, "_sana_null_embed")


def test_no_sidecar_is_a_noop(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "sana_null_embeds_dir", tmp_path)

    pipe = _fake_pipeline()
    _attach_sana_null_embed(pipe, _entry("acme/unknown_model"))

    assert not hasattr(pipe, "_sana_null_embed")


def test_file_without_y_embedding_key_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "sana_null_embeds_dir", tmp_path)
    _write(tmp_path, "sana_model", torch.randn(300, 16), key="something_else")

    pipe = _fake_pipeline()
    _attach_sana_null_embed(pipe, _entry("acme/sana_model"))

    assert not hasattr(pipe, "_sana_null_embed")


# ── worker wiring: the per-generation choice reaches the encoder per row ────
# (diffusers-ui-gs7)

from backend.domain import ItemStatus, ModelEntry, QueueItem, make_params  # noqa: E402
from backend.model_registry.bases import default_sampler_for_base  # noqa: E402
from backend.pipeline.worker import PipelineWorker  # noqa: E402


class _FakeSanaScheduler:
    """Just enough scheduler for the worker's swap attempt (it tolerates failure)."""

    def __init__(self):
        self.timesteps = list(range(4))
        self.config = {"class_name": "FakeScheduler"}

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls()

    def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
        self.timesteps = list(range(num_inference_steps or 4))

    def step(self, model_output, timestep, sample, **kwargs):
        return SimpleNamespace(prev_sample=sample)


class _FakeSanaPipeline:
    def __init__(self):
        self.scheduler = _FakeSanaScheduler()

    def __call__(self, **kwargs):
        n = len(kwargs.get("generator") or [1])
        return SimpleNamespace(images=[_white() for _ in range(n)])


def _white():
    from PIL import Image as PILImage
    return PILImage.new("RGB", (64, 64), "white")


def _bare_sana_worker(monkeypatch, tmp_path, pipeline):
    """PipelineWorker with mocked queue/registry/loader/broadcaster (no DB, GPU)."""
    from unittest.mock import AsyncMock, MagicMock

    monkeypatch.setattr(settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(settings, "thumbnails_dir", tmp_path / "images" / "thumbs")
    worker = PipelineWorker(
        queue=MagicMock(), registry=MagicMock(), loader=MagicMock(),
        broadcaster=MagicMock(), session_factory=None, default_board_id=None,
    )
    for name in ("mark_failed", "mark_processing", "mark_completed", "mark_cancelled"):
        setattr(worker._queue, name, AsyncMock())
    worker._broadcaster.broadcast_event = AsyncMock()
    worker._broadcaster.broadcast = AsyncMock()
    worker._registry.get.return_value = ModelEntry(
        key="sana-key", name="SANA model", base="sana",
        source="Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        source_type="hf_repo_id",
    )
    worker._loader.load.return_value = pipeline
    return worker


def _sana_item(**overrides) -> QueueItem:
    """A sana item whose sampler satisfies the base's sampler_family policy
    (diffusers-ui-43e made SANA flow-family), so the worker's feature guard lets
    the batch through instead of failing it before encoding."""
    params = dict(model_key="sana-key", width=512, height=512, steps=4,
                  sampler=default_sampler_for_base("sana"))
    params.update(overrides)
    item = QueueItem(params=make_params(**params))
    item.status = ItemStatus.PROCESSING
    return item


@pytest.mark.asyncio
async def test_worker_passes_per_item_null_choice_to_the_sana_encoder(monkeypatch, tmp_path):
    """A batch mixing "trained" and "empty" must reach the encoder as per-row
    flags — the swap is row-wise, so the two items can share one pipeline call."""
    captured = {}

    def fake_encoder(pipeline, prompts, neg_prompts, use_trained_null=None):
        captured["flags"] = use_trained_null
        return {"prompt": None, "negative_prompt": None, "prompt_embeds": "e",
                "negative_prompt_embeds": "n", "prompt_attention_mask": "m",
                "negative_prompt_attention_mask": "nm"}

    worker = _bare_sana_worker(monkeypatch, tmp_path, _FakeSanaPipeline())
    monkeypatch.setattr("backend.pipeline.worker.build_sana_prompt_embeds", fake_encoder)
    monkeypatch.setattr("backend.pipeline.worker.latents_to_preview_image", lambda *a, **k: None)

    batch = [
        _sana_item(null_conditioning="trained"),
        _sana_item(null_conditioning="empty"),
    ]

    assert await worker._run_batch(batch) is False
    assert captured["flags"] == [True, False]


@pytest.mark.asyncio
async def test_worker_uses_the_native_encoder_when_compel_is_off(monkeypatch, tmp_path):
    """The CFG-null choice must not depend on Compel (diffusers-ui-gs7): with
    use_compel off the worker precomputes via pipeline.encode_prompt instead, so
    the trained null still applies and the prompt semantics stay uncompelled."""
    captured = {}

    def fake_native(pipeline, prompts, neg_prompts, use_trained_null=None, **kw):
        captured["flags"] = use_trained_null
        captured["guidance_scale"] = kw.get("guidance_scale")
        return {"prompt": None, "negative_prompt": None, "prompt_embeds": "e",
                "negative_prompt_embeds": "n", "prompt_attention_mask": "m",
                "negative_prompt_attention_mask": "nm"}

    pipe = _FakeSanaPipeline()
    pipe._sana_null_embed = torch.zeros(300, 16)   # a sidecar IS attached
    worker = _bare_sana_worker(monkeypatch, tmp_path, pipe)
    monkeypatch.setattr("backend.pipeline.worker.build_sana_prompt_embeds_native", fake_native)
    monkeypatch.setattr("backend.pipeline.worker.latents_to_preview_image", lambda *a, **k: None)
    worker._registry.get("sana-key").use_compel = False

    batch = [_sana_item(null_conditioning="trained", cfg=6.0),
             _sana_item(null_conditioning="empty", cfg=6.0)]
    await worker._run_batch(batch)

    assert captured["flags"] == [True, False]
    assert captured["guidance_scale"] == 6.0
    # nothing degrades, so the requested values stand
    assert [i.params.null_conditioning for i in batch] == ["trained", "empty"]


@pytest.mark.asyncio
async def test_worker_records_empty_when_no_sidecar_is_attached(monkeypatch, tmp_path):
    """Metadata must describe the render: without a recovered y_embedding the
    trained rows used the encoded empty string, whatever was requested."""
    worker = _bare_sana_worker(monkeypatch, tmp_path, _FakeSanaPipeline())  # no _sana_null_embed
    monkeypatch.setattr(
        "backend.pipeline.worker.build_sana_prompt_embeds",
        lambda pipeline, prompts, neg_prompts, use_trained_null=None: {
            "prompt": None, "negative_prompt": None, "prompt_embeds": "e",
            "negative_prompt_embeds": "n", "prompt_attention_mask": "m",
            "negative_prompt_attention_mask": "nm"},
    )
    monkeypatch.setattr("backend.pipeline.worker.latents_to_preview_image", lambda *a, **k: None)

    item = _sana_item(null_conditioning="trained")
    typed = _sana_item(null_conditioning="trained", negative_prompt="blurry")
    await worker._run_batch([item, typed])

    assert item.params.null_conditioning == "empty"
    # a typed negative makes the choice inert — recording "empty" there would
    # misdescribe a render that used the prompt as written
    assert typed.params.null_conditioning == "trained"
