"""Unit and integration tests for video inference, MP4 export, poster thumbnails & zero-copy TI2V (diffusers-ui-dok.5)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from PIL import Image as PILImage

from backend.config import settings
from backend.domain import ModelEntry, QueueItem, make_params
from backend.pipeline.worker import PipelineWorker, _save_video
from backend.render_backend.local import (
    LocalRenderBackend,
    _build_zero_copy_wan_i2v,
    _extract_middle_frame_pil,
    _filter_call_kwargs,
    _staged_cpu_post_cleanup,
)
from backend.render_backend.protocol import BatchCompletedEvent, CompletedGeneration


class _StrictWanPipeline:
    """Fake WanPipeline with a strict __call__ signature (no **kwargs)."""

    def __init__(self, *, expand_timesteps: bool = True):
        self.transformer = object()
        self.text_encoder = object()
        self.tokenizer = object()
        self.vae = MagicMock()
        self.scheduler = MagicMock()
        self.config = SimpleNamespace(expand_timesteps=expand_timesteps)
        self.last_kwargs: dict = {}

    def __call__(
        self,
        prompt=None,
        negative_prompt=None,
        height=480,
        width=832,
        num_frames=49,
        num_inference_steps=40,
        guidance_scale=5.0,
        generator=None,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=None,
    ):
        self.last_kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
        }
        # Return float32 [0.0, 1.0] frames: frame 0 red, frame 1 green (middle), frame 2 blue
        f0 = np.zeros((32, 48, 3), dtype=np.float32)
        f0[:, :, 0] = 1.0
        f1 = np.zeros((32, 48, 3), dtype=np.float32)
        f1[:, :, 1] = 1.0
        f2 = np.zeros((32, 48, 3), dtype=np.float32)
        f2[:, :, 2] = 1.0
        return SimpleNamespace(frames=[np.stack([f0, f1, f2], axis=0)])


def _wan_entry() -> ModelEntry:
    return ModelEntry(
        key="wan22-1",
        name="Wan 2.2 5B",
        base="wan22_5b",
        source="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        source_type="hf_repo_id",
    )


@pytest.mark.asyncio
async def test_local_backend_max_batch_size_is_1_for_video():
    loader = MagicMock()
    backend = LocalRenderBackend(loader=loader)
    backend._mem_advisor._probe_batch_size = 8
    assert await backend.get_max_batch_size(704 * 480, model_entry=_wan_entry()) == 1


def test_filter_call_kwargs_strips_unknown_and_keeps_var_kwargs():
    pipe = _StrictWanPipeline()
    filtered = _filter_call_kwargs(
        pipe,
        {
            "prompt": "hi",
            "num_frames": 49,
            "use_resolution_binning": False,
            "guidance_rescale": 0.5,
            "frames": 999,
        },
    )
    assert filtered == {"prompt": "hi", "num_frames": 49}

    class _FlexiblePipe:
        def __call__(self, prompt, **kwargs):
            pass

    flex = _filter_call_kwargs(_FlexiblePipe(), {"prompt": "hi", "extra": 1})
    assert flex == {"prompt": "hi", "extra": 1}


def test_extract_middle_frame_handles_float32_0_1():
    f0 = np.zeros((16, 16, 3), dtype=np.float32)
    f1 = np.full((16, 16, 3), 0.5, dtype=np.float32)
    f2 = np.ones((16, 16, 3), dtype=np.float32)
    poster = _extract_middle_frame_pil(np.stack([f0, f1, f2], axis=0))
    assert isinstance(poster, PILImage.Image)
    assert poster.mode == "RGB"
    px = poster.getpixel((8, 8))
    assert px == (128, 128, 128)


@pytest.mark.asyncio
async def test_local_backend_t2v_and_zero_copy_i2v(tmp_path, monkeypatch):
    import diffusers

    fake_mp4 = b"\x00\x00\x00\x18ftypmp42fake_video_bytes"

    def fake_export_to_video(frames, output_video_path, fps=24):
        Path(output_video_path).write_bytes(fake_mp4)
        return output_video_path

    monkeypatch.setattr("diffusers.utils.export_to_video", fake_export_to_video)
    monkeypatch.setattr(settings, "device", "cpu")

    t2v_pipe = _StrictWanPipeline(expand_timesteps=True)
    loader = MagicMock()
    loader.load.return_value = t2v_pipe
    backend = LocalRenderBackend(loader=loader, images_dir_getter=lambda: tmp_path)

    # 1. T2V
    item_t2v = QueueItem(
        params=make_params(
            model_key="wan22-1",
            width=704,
            height=480,
            steps=10,
            cfg=5.0,
            sampler="euler_flowmatch_dynshift",
            num_frames=17,
            fps=24,
        )
    )
    events = [ev async for ev in backend.render_batch([item_t2v], _wan_entry())]
    done_ev = next(ev for ev in events if isinstance(ev, BatchCompletedEvent))
    assert len(done_ev.images) == 1
    comp = done_ev.images[0]
    assert comp.media_type == "video"
    assert comp.video_bytes == fake_mp4
    assert comp.num_frames == 17
    assert comp.fps == 24
    # Middle frame (f1) is pure green -> (0, 255, 0)
    assert comp.pil_image.getpixel((10, 10)) == (0, 255, 0)
    assert t2v_pipe.last_kwargs["num_frames"] == 17
    assert "frames" not in t2v_pipe.last_kwargs

    # 2. Zero-copy TI2V / I2V
    init_img_name = "first_frame.png"
    PILImage.new("RGB", (704, 480), "red").save(tmp_path / init_img_name)

    constructed_i2v: dict = {}

    class _FakeWanI2V:
        def __init__(self, **kwargs):
            constructed_i2v["init"] = kwargs
            self.scheduler = kwargs["scheduler"]
            self.vae = kwargs["vae"]
            self.transformer = kwargs["transformer"]
            self.text_encoder = kwargs["text_encoder"]

        def __call__(
            self,
            image=None,
            prompt=None,
            negative_prompt=None,
            height=480,
            width=704,
            num_frames=17,
            num_inference_steps=10,
            guidance_scale=5.0,
            generator=None,
            callback_on_step_end=None,
            callback_on_step_end_tensor_inputs=None,
        ):
            constructed_i2v["call"] = {
                "image": image,
                "num_frames": num_frames,
                "width": width,
                "height": height,
            }
            frame = np.full((32, 48, 3), 200, dtype=np.uint8)
            return SimpleNamespace(frames=[[frame, frame, frame]])

    monkeypatch.setattr(diffusers, "WanImageToVideoPipeline", _FakeWanI2V)

    item_i2v = QueueItem(
        params=make_params(
            model_key="wan22-1",
            width=704,
            height=480,
            steps=10,
            cfg=5.0,
            sampler="euler_flowmatch_dynshift",
            init_image=init_img_name,
            num_frames=17,
            fps=24,
        )
    )
    events_i2v = [ev async for ev in backend.render_batch([item_i2v], _wan_entry())]
    done_i2v = next(ev for ev in events_i2v if isinstance(ev, BatchCompletedEvent))
    assert done_i2v.images[0].media_type == "video"
    # Zero-copy: exact same component instances + expand_timesteps=True
    assert constructed_i2v["init"]["transformer"] is t2v_pipe.transformer
    assert constructed_i2v["init"]["text_encoder"] is t2v_pipe.text_encoder
    assert constructed_i2v["init"]["vae"] is t2v_pipe.vae
    assert constructed_i2v["init"]["expand_timesteps"] is True
    assert isinstance(constructed_i2v["call"]["image"], PILImage.Image)
    assert "strength" not in constructed_i2v["call"]


@pytest.mark.asyncio
async def test_worker_saves_video_and_records_gallery_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(settings, "thumbnails_dir", tmp_path / "thumbs")

    poster = PILImage.new("RGB", (704, 480), "green")
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42worker_test"
    saved_name = _save_video(mp4_bytes, poster)
    assert saved_name.endswith(".mp4")
    assert (settings.images_dir / saved_name).read_bytes() == mp4_bytes
    thumb_path = settings.thumbnails_dir / f"{Path(saved_name).stem}.jpg"
    assert thumb_path.is_file()

    # Verify PipelineWorker._run_batch dispatches to _save_video and broadcasts metadata
    class _StubVideoBackend:
        loaded_model_key = "wan22-1"
        max_batch_size = 1
        probe_batch_size = 1
        vae_slicing = False

        async def render_batch(self, batch, model_entry):
            yield BatchCompletedEvent(
                images=[
                    CompletedGeneration(
                        item_id=batch[0].item_id,
                        media_type="video",
                        video_bytes=mp4_bytes,
                        pil_image=poster,
                        width=704,
                        height=480,
                        num_frames=49,
                        fps=24,
                    )
                ],
                elapsed_seconds=1.5,
            )

    queue = MagicMock()
    queue.mark_completed = AsyncMock()
    registry = MagicMock()
    registry.get.return_value = _wan_entry()
    broadcaster = MagicMock()
    broadcaster.broadcast_event = AsyncMock()

    worker = PipelineWorker(
        queue=queue,
        registry=registry,
        broadcaster=broadcaster,
        render_backend=_StubVideoBackend(),
    )
    recorded_calls: list[dict] = []

    async def fake_record(item, image_name, model_name, **kwargs):
        recorded_calls.append({"image_name": image_name, **kwargs})

    worker._record_in_gallery = fake_record

    item = QueueItem(params=make_params(model_key="wan22-1", num_frames=49, fps=24))
    assert await worker._run_batch([item]) is False
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["image_name"].endswith(".mp4")
    assert recorded_calls[0]["media_type"] == "video"
    assert recorded_calls[0]["num_frames"] == 49
    assert recorded_calls[0]["fps"] == 24


def test_zero_copy_wan_i2v_preserves_cpu_offload_hooks(monkeypatch):
    import diffusers

    class _FakeI2V:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    monkeypatch.setattr(diffusers, "WanImageToVideoPipeline", _FakeI2V)
    src = _StrictWanPipeline(expand_timesteps=True)
    sentinel_hook = object()
    src._all_hooks = [sentinel_hook]

    i2v = _build_zero_copy_wan_i2v(src)
    assert i2v._all_hooks == [sentinel_hook]
    assert i2v._all_hooks is not src._all_hooks


def test_staged_cpu_post_cleanup_offloads_hooked_and_unhooked_components(monkeypatch):
    monkeypatch.setattr(settings, "device", "cuda")

    calls: list[str] = []

    class _Hook:
        def __init__(self, name: str):
            self.name = name

        def offload(self, mod):
            calls.append(f"offload:{self.name}")

    class _Mod:
        def __init__(self, name: str, hooked: bool):
            self.name = name
            if hooked:
                self._hf_hook = _Hook(name)

        def to(self, device):
            calls.append(f"to:{self.name}:{device}")

    pipe = SimpleNamespace(
        text_encoder=_Mod("text_encoder", hooked=True),
        transformer=_Mod("transformer", hooked=True),
        vae=_Mod("vae", hooked=False),
        maybe_free_model_hooks=lambda: calls.append("maybe_free_model_hooks"),
    )

    _staged_cpu_post_cleanup(pipe)
    assert calls[0] == "maybe_free_model_hooks"
    assert "offload:transformer" in calls
    assert "offload:text_encoder" in calls
    assert "to:vae:cpu" in calls


def test_loader_unload_frees_model_hooks_before_stripping(monkeypatch):
    from backend.model_registry.loader import PipelineLoader

    monkeypatch.setattr(settings, "device", "cuda")
    order: list[str] = []

    class _FakePipe:
        components = {}

        def maybe_free_model_hooks(self):
            order.append("maybe_free_model_hooks")

    loader = PipelineLoader()
    loader._pipeline = _FakePipe()
    loader._loaded_key = "wan22-1"

    loader.unload()
    assert "maybe_free_model_hooks" in order
    assert loader.loaded_key is None
