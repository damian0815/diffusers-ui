"""
Shared test fixtures used across unit and integration tests.
"""
from __future__ import annotations

import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock
from PIL import Image as PILImage


# ---------------------------------------------------------------------------
# Helpers (importable from conftest or domain)
# ---------------------------------------------------------------------------

def make_params(**overrides):
    """Build a valid ImageGenerationParams with sensible defaults."""
    from backend.domain import ImageGenerationParams
    defaults = dict(
        prompt="test prompt",
        negative_prompt="",
        seed=42,
        width=512,
        height=512,
        steps=20,
        cfg=7.5,
        cfg_rescale_multiplier=0.0,
        sampler="euler_a",
        model_key="test_model",
    )
    return ImageGenerationParams(**{**defaults, **overrides})


def make_fake_sana_dir(root: Path, name: str, keys: list[str], dtype=None) -> Path:
    """Create root/<name>/transformer/diffusion_pytorch_model.safetensors
    with one small random tensor per key. Returns the model dir."""
    import torch
    from safetensors.torch import save_file
    model_dir = root / name
    tdir = model_dir / "transformer"
    tdir.mkdir(parents=True, exist_ok=True)
    tensors = {k: torch.randn(2, 4, dtype=dtype) for k in keys}
    save_file(tensors, str(tdir / "diffusion_pytorch_model.safetensors"))
    return model_dir


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_pipeline():
    """A fake DiffusionPipeline that returns a white image instantly."""
    pipeline = MagicMock()
    pipeline.return_value.images = [PILImage.new("RGB", (512, 512), "white")]
    pipeline.scheduler = MagicMock()
    pipeline.scheduler.config = {}
    return pipeline


# ---------------------------------------------------------------------------
# Fake MOSS-Image (openmoss) pipeline — mimics the remote-code contract of
# pipeline_moss_image.MOSSImagePipeline.__call__ (bead diffusers-ui-2e7.4):
#   * fixed kwarg allow-list: callback_on_step_end / guidance_rescale /
#     prediction_type and any other unknown kwarg raise TypeError
#   * width/height hard-validated as multiples of 16 (ValueError)
#   * denoise loop calls scheduler.step exactly once per timestep — which is
#     the ONLY hook point the worker's cancel wrapper can ride on
# ---------------------------------------------------------------------------

class FakeMOSSScheduler:
    def __init__(self, num_steps: int = 4):
        self.num_steps = num_steps
        self.timesteps = list(range(num_steps))
        self.config = {"class_name": "FakeMOSSScheduler", "shift": 5.0}
        self.step_count = 0
        self.mid_run = None      # callable(step_count) — test hook
        self.explode_at = None   # raise RuntimeError from this step index on

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(int(config.get("num_steps", 4)))

    def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
        self.num_steps = num_inference_steps or self.num_steps
        self.timesteps = list(range(self.num_steps))

    def step(self, model_output, timestep, sample, **kwargs):
        self.step_count += 1
        if self.mid_run is not None:
            self.mid_run(self.step_count)
        if self.explode_at is not None and self.step_count >= self.explode_at:
            raise RuntimeError("upstream scheduler failure")
        return SimpleNamespace(prev_sample=sample)


class FakeMOSSPipeline:
    _ALLOWED_KWARGS = frozenset({
        "prompt", "negative_prompt", "width", "height", "num_inference_steps",
        "guidance_scale", "generator", "timesteps", "max_sequence_length",
        "uncond_skip_layers", "slg_layers", "slg_scale", "slg_start", "slg_stop",
    })

    def __init__(self, num_steps: int = 4):
        self.scheduler = FakeMOSSScheduler(num_steps)
        self.last_kwargs: dict | None = None

    def __call__(self, **kwargs):
        extra = set(kwargs) - self._ALLOWED_KWARGS
        if extra:
            raise TypeError(
                "__call__() got unexpected keyword arguments: "
                f"{sorted(extra)}"
            )
        for dim in ("width", "height"):
            if kwargs.get(dim, 0) % 16:
                raise ValueError(f"{dim} must be a multiple of 16")
        self.last_kwargs = kwargs
        self.scheduler.set_timesteps(kwargs.get("num_inference_steps"))
        sample = None
        for t in self.scheduler.timesteps:
            sample = self.scheduler.step(None, t, sample).prev_sample
        gen = kwargs.get("generator")
        n_images = len(gen) if isinstance(gen, list) else 1
        images = [
            PILImage.new("RGB", (kwargs["width"], kwargs["height"]), "white")
            for _ in range(n_images)
        ]
        return SimpleNamespace(images=images)


@pytest.fixture
def moss_pipeline():
    """A fresh fake MOSS-Image pipeline (no GPU, no remote code)."""
    return FakeMOSSPipeline()


@pytest.fixture
async def client(mock_pipeline, tmp_path, monkeypatch):
    """
    Integration test client:
    - In-memory SQLite database
    - Mock pipeline loader (no GPU required)
    - Temporary images/thumbs directories
    """
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
    from sqlalchemy.pool import StaticPool
    from backend.gallery.db import Base
    import backend.gallery.models  # noqa: F401 — register ORM models

    # Patch settings paths
    from backend import config as cfg_mod
    monkeypatch.setattr(cfg_mod.settings, "images_dir", tmp_path / "images")
    monkeypatch.setattr(cfg_mod.settings, "thumbnails_dir", tmp_path / "images" / "thumbs")
    monkeypatch.setattr(cfg_mod.settings, "models_json", tmp_path / "models.json")
    monkeypatch.setattr(cfg_mod.settings, "loras_json", tmp_path / "loras.json")
    monkeypatch.setattr(cfg_mod.settings, "loras_dir", tmp_path / "loras")
    monkeypatch.setattr(cfg_mod.settings, "bsf_dir", tmp_path / "bsf")

    # Use a file-based SQLite in tmp_path — avoids multi-connection in-memory isolation issues
    db_path = tmp_path / "test.db"
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    test_session_factory = async_sessionmaker(test_engine, expire_on_commit=False)

    monkeypatch.setattr("backend.gallery.db.engine", test_engine)
    monkeypatch.setattr("backend.gallery.db.AsyncSessionLocal", test_session_factory)

    # Patch pipeline loader so no real model is loaded
    monkeypatch.setattr(
        "backend.model_registry.loader.PipelineLoader.load",
        lambda self, entry, vae_slicing=False: mock_pipeline,
    )

    # Build a fresh FastAPI app (bypasses module-level singletons)
    from contextlib import asynccontextmanager
    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles
    from backend.queue.manager import QueueManager
    from backend.model_registry.registry import ModelRegistry
    from backend.model_registry.lora_registry import LoraRegistry
    from backend.model_registry.loader import PipelineLoader
    from backend.pipeline.preview import PreviewBroadcaster
    from backend.pipeline.worker import PipelineWorker
    from backend.api import queue, images, boards, models, websocket, loras, bsf, render_backends
    from backend.render_backend.pool import RemotePoolBackend, RenderBackendRegistry
    from backend.bsf.service import BSFService
    from backend.gallery.db import init_db
    import asyncio

    _queue = QueueManager()
    _registry = ModelRegistry(tmp_path / "models.json")
    _lora_registry = LoraRegistry(tmp_path / "loras.json", legacy_dir=tmp_path / "loras")
    _rb_registry = RenderBackendRegistry(tmp_path / "render_backends.json")
    _loader = PipelineLoader()
    _broadcaster = PreviewBroadcaster()
    _remote_pool = RemotePoolBackend(
        registry=_rb_registry,
        broadcaster=_broadcaster,
        lora_registry=_lora_registry,
    )
    _worker = PipelineWorker(
        queue=_queue,
        registry=_registry,
        loader=_loader,
        broadcaster=_broadcaster,
        session_factory=test_session_factory,
        default_board_id=None,
        lora_registry=_lora_registry,
    )

    @asynccontextmanager
    async def test_lifespan(app: FastAPI):
        (tmp_path / "images").mkdir(parents=True, exist_ok=True)
        (tmp_path / "images" / "thumbs").mkdir(parents=True, exist_ok=True)
        # init_db is already done above, but call it to stay consistent
        async with test_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        # Create default gallery
        from backend.gallery.service import GalleryService
        async with test_session_factory() as session:
            svc = GalleryService(session)
            galleries = await svc.list_galleries()
            if galleries:
                _worker._default_board_id = galleries[0].board_id
            else:
                g = await svc.create_gallery("Default")
                await session.commit()
                _worker._default_board_id = g.board_id
        task = asyncio.create_task(_worker.run())
        yield
        await _worker.stop()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    test_app = FastAPI(title="diffusers-ui-test", lifespan=test_lifespan)
    test_app.state.queue = _queue
    test_app.state.registry = _registry
    test_app.state.lora_registry = _lora_registry
    test_app.state.render_backend_registry = _rb_registry
    test_app.state.remote_pool = _remote_pool
    test_app.state.broadcaster = _broadcaster
    test_app.state.worker = _worker
    test_app.state.loader = _loader
    test_app.state.bsf_service = BSFService(_loader, _registry, _queue, _worker, _broadcaster)

    test_app.include_router(queue.router)
    test_app.include_router(images.router)
    test_app.include_router(boards.router)
    test_app.include_router(models.router)
    test_app.include_router(loras.router)
    test_app.include_router(websocket.router)
    test_app.include_router(bsf.router)
    test_app.include_router(render_backends.router)

    from httpx import AsyncClient, ASGITransport
    async with AsyncClient(
        transport=ASGITransport(app=test_app), base_url="http://test"
    ) as c:
        yield c

    await test_engine.dispose()


def make_enqueue_body(**overrides) -> dict:
    """Build a valid enqueue_batch request body."""
    defaults = dict(
        batch=dict(
            prompt="a beautiful landscape",
            negative_prompt="",
            seed=42,
            width=512,
            height=512,
            steps=20,
            cfg=7.5,
            cfg_rescale_multiplier=0.0,
            sampler="euler_a",
            model_key="test_model",
            board_id="test_board",
        ),
    )
    defaults.update(overrides)
    return defaults




