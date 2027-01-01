from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.config import resolve_runtime_mode, settings, torch_available
from backend import resources
from backend.domain import _init_counter
from backend.gallery.db import init_db, AsyncSessionLocal
from backend.gallery.models import Gallery
from backend.queue.manager import QueueManager
from backend.queue.listing import sort_queue
from backend.queue.store import QueueStore
from backend.model_registry.registry import ModelRegistry
from backend.model_registry.lora_registry import LoraRegistry
from backend.pipeline.preview import PreviewBroadcaster
from backend.pipeline.worker import PipelineWorker
from backend.render_backend.pool import RemotePoolBackend, RenderBackendRegistry
from backend.sync.service import SyncService
from backend.training.embeddings import EmbeddingService
from backend.workspaces import WorkspaceManager, WorkspaceStore
from backend.api import queue, images, boards, models, websocket, loras, training, bsf, render_backends, sync, workspaces

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application-level singletons (shared across requests via app.state)
# ---------------------------------------------------------------------------
queue_store   = QueueStore(session_factory=AsyncSessionLocal)
queue_manager = QueueManager(store=queue_store)
model_registry = ModelRegistry(settings.models_json)
lora_registry = LoraRegistry(settings.loras_json, legacy_dir=settings.loras_dir)
render_backend_registry = RenderBackendRegistry(settings.render_backends_json)
broadcaster = PreviewBroadcaster()
sync_service = SyncService(
    session_factory=AsyncSessionLocal,
    broadcaster=broadcaster,
    sources_path=settings.sync_sources_json,
    images_dir=settings.images_dir,
    thumbnails_dir=settings.thumbnails_dir,
    images_dir_getter=lambda: settings.images_dir,
    thumbnails_dir_getter=lambda: settings.thumbnails_dir,
    thumb_size=settings.thumbnail_size,
    jpeg_quality=settings.jpeg_quality,
    model_registry=model_registry,
)
embedding_service = EmbeddingService()
embedding_service.scan()

runtime_mode = resolve_runtime_mode(settings.mode)
if runtime_mode == "local" and not torch_available():
    raise RuntimeError(
        "PyTorch is not installed; restart with --mode remote "
        "(or set DIFFUSERS_UI_MODE=remote) to use remote GPUs."
    )

remote_pool = RemotePoolBackend(
    registry=render_backend_registry,
    broadcaster=broadcaster,
    lora_registry=lora_registry,
    embedding_service=embedding_service,
)

if runtime_mode == "local":
    from backend.model_registry.loader import PipelineLoader
    from backend.render_backend.local import LocalRenderBackend
    from backend.training.trainer import TITrainer
    from backend.bsf.service import BSFService

    pipeline_loader = PipelineLoader(model_registry)
    render_backend = LocalRenderBackend(
        loader=pipeline_loader,
        embedding_service=embedding_service,
        lora_registry=lora_registry,
    )
    worker = PipelineWorker(
        queue=queue_manager,
        registry=model_registry,
        loader=pipeline_loader,
        broadcaster=broadcaster,
        session_factory=AsyncSessionLocal,
        default_board_id=None,  # set during lifespan startup
        embedding_service=embedding_service,
        lora_registry=lora_registry,
        render_backend=render_backend,
    )
    ti_trainer = TITrainer(
        pipeline_loader, model_registry, broadcaster,
        embedding_service=embedding_service,
    )
    bsf_service = BSFService(
        pipeline_loader, model_registry, queue_manager, worker, broadcaster
    )
else:
    logger.info(
        "Starting in thin-client (remote) mode (DIFFUSERS_UI_MODE=%s, enabled_remote=%d).",
        settings.mode,
        len(render_backend_registry.enabled()),
    )
    pipeline_loader = None
    render_backend = remote_pool
    worker = PipelineWorker(
        queue=queue_manager,
        registry=model_registry,
        loader=None,
        broadcaster=broadcaster,
        session_factory=AsyncSessionLocal,
        default_board_id=None,  # set during lifespan startup
        embedding_service=embedding_service,
        lora_registry=lora_registry,
        render_backend=render_backend,
    )
    ti_trainer = None
    bsf_service = None

workspace_manager = WorkspaceManager(
    store=WorkspaceStore(settings.workspaces_json),
    queue_manager=queue_manager,
    queue_store=queue_store,
    worker=worker,
    sync_service=sync_service,
    broadcaster=broadcaster,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown sequence."""
    # Restore last active workspace (if available) before DB / dir init
    await workspace_manager.restore_on_startup()

    # Ensure required directories exist
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    settings.thumbnails_dir.mkdir(parents=True, exist_ok=True)

    # Set up database (creates tables if they don't exist)
    await init_db()

    await _cleanup_broken_images()

    # Create default gallery if none exist
    default_board_id = await _ensure_default_gallery()
    worker._default_board_id = default_board_id

    # Ensure the img2img source-image board exists (created lazily by
    # record_image too, but eager creation documents the intent).
    from backend.gallery.service import GalleryService, IMG2IMG_BOARD_NAME
    img2img_board_id = await GalleryService.ensure_img2img_board()
    logger.info("Img2img source board (%r) id: %s", IMG2IMG_BOARD_NAME, img2img_board_id)

    logger.info("Detected device: %s", settings.device)
    logger.info("Default gallery board_id: %s", default_board_id)

    # Restore persisted queue state ------------------------------------------
    await _restore_queue()

    # Ensure the submission serial (QueueItem.item_id) never collides with an
    # existing gallery request_serial_number, even after the queue has been
    # fully pruned and the process restarted (which resets the id counter).
    await _init_submission_serial()

    # Restore batch-size settings so the UI doesn't reset to "auto".
    worker.load_batch_state()

    # Start background worker
    task = asyncio.create_task(worker.run())

    # Optionally start paused (set START_PAUSED=1)
    if os.environ.get("START_PAUSED", "0") == "1":
        worker.pause()
        logger.info("Worker started in paused state (START_PAUSED is set).")

    yield

    # ── Graceful shutdown ──────────────────────────────────────────────────
    logger.info("Shutdown requested — waiting for current generation to finish…")

    # 0. Stop any active gallery sync job cleanly.
    await sync_service.shutdown()

    # 1. Tell the worker to stop accepting new items and unblock its queue wait.
    await worker.stop()

    # 2. Wait for any in-flight generation to complete (up to 10 minutes).
    try:
        await asyncio.wait_for(worker.wait_idle(), timeout=600.0)
        logger.info("Current generation finished cleanly.")
    except asyncio.TimeoutError:
        logger.warning("Shutdown timeout exceeded — forcing exit.")

    # 3. Cancel the now-idle worker task.
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    logger.info("Shutdown complete.")


async def _restore_queue() -> None:
    """Load persisted queue items from the DB and repopulate the in-memory queue."""
    try:
        # Any item left in 'processing' state means the server was killed mid-run;
        # reset it to 'pending' so it will be re-generated on this run.
        await queue_store.reset_interrupted()

        items = await queue_store.load_all()
        if not items:
            return

        pending_count = 0
        pending_items = [i for i in items if i.status.value == "pending"]
        # Restore the deque in render order (priority rank descending, then
        # serial) so the worker picks items up in that order too.
        for item in sort_queue(pending_items):
            queue_manager._queue.append(item)
            pending_count += 1
        for item in items:
            queue_manager._all_items[item.item_id] = item

        # Prevent future IDs from colliding with restored IDs.
        max_id = max(i.item_id for i in items)
        _init_counter(max_id)

        # Wake the worker if there are pending items to process.
        if pending_count:
            queue_manager._new_item_event.set()

        logger.info(
            "Restored %d queue items from DB (%d pending).",
            len(items),
            pending_count,
        )
    except Exception:
        logger.exception("Failed to restore queue from DB — starting with empty queue.")


async def _init_submission_serial() -> None:
    """Raise the QueueItem id counter so new submission serials exceed every
    ``request_serial_number`` already stored in the gallery.

    ``_init_counter`` only ever raises the counter (never lowers it), so this
    composes safely with ``_restore_queue``'s own raise to the max restored
    queue item id.  Without this, a fresh process after a full prune would
    restart the id counter at 0 and new submissions could reuse serials that
    already exist in the gallery, breaking submission-order sorting.
    """
    from sqlalchemy import func, select
    from backend.gallery.models import ImageRecord
    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(func.max(ImageRecord.request_serial_number)))
            max_serial = result.scalar()
            if max_serial is not None:
                _init_counter(int(max_serial))
    except Exception:
        logger.exception("Failed to initialize submission serial counter from gallery DB")


async def _ensure_default_gallery() -> str:
    """Create the 'Default' gallery if it does not exist. Return its board_id."""
    from backend.gallery.service import GalleryService
    async with AsyncSessionLocal() as session:
        service = GalleryService(session)
        galleries = await service.list_galleries()
        if galleries:
            await session.commit()
            return galleries[0].board_id
        gallery = await service.create_gallery("Default")
        await session.commit()
        return gallery.board_id


async def _cleanup_broken_images():
    """ Remove all files that are not known to any galleries """
    logger.warning("Cleaning up broken images...")
    from sqlalchemy import select
    from backend.gallery.models import ImageRecord
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(ImageRecord.image_name))
        all_known_images = {row[0] for row in result.all()}

        num_removed = 0
        known_suffixes = {".png", ".jpg", ".jpeg", ".mp4"}
        for image_path in sorted(settings.images_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in known_suffixes:
                continue
            if image_path.name not in all_known_images:
                logger.warning(f"Removing broken image file: {image_path}")
                try:
                    image_path.unlink()
                    if image_path.suffix.lower() == ".mp4":
                        for ext in (".jpg", ".png"):
                            thumb_path = settings.thumbnails_dir / f"{image_path.stem}{ext}"
                            if thumb_path.exists():
                                thumb_path.unlink()
                    else:
                        thumbnail_path = settings.thumbnails_dir / image_path.name
                        if thumbnail_path.exists():
                            thumbnail_path.unlink()
                    num_removed += 1
                except Exception as e:
                    logger.warning(f"Failed to remove broken image file {image_path}: {e}")
        logger.warning(f"Removed {num_removed} broken images out of {len(all_known_images)} total.")

# ---------------------------------------------------------------------------
# App construction
# ---------------------------------------------------------------------------
app = FastAPI(title="diffusers-ui", lifespan=lifespan)

app.state.mode = runtime_mode
app.state.queue = queue_manager
app.state.registry = model_registry
app.state.lora_registry = lora_registry
app.state.render_backend_registry = render_backend_registry
app.state.remote_pool = remote_pool
app.state.broadcaster = broadcaster
app.state.loader = pipeline_loader
app.state.render_backend = render_backend
app.state.worker = worker
app.state.ti_trainer = ti_trainer
app.state.embeddings = embedding_service
app.state.bsf_service = bsf_service
app.state.sync_service = sync_service
app.state.workspace_manager = workspace_manager

app.include_router(queue.router)
app.include_router(images.router)
app.include_router(boards.router)
app.include_router(models.router)
app.include_router(websocket.router)
app.include_router(loras.router)
app.include_router(training.router)
app.include_router(bsf.router)
app.include_router(render_backends.router)
app.include_router(sync.router)
app.include_router(workspaces.router)

# Serve the frontend as static files (must be last — catch-all)
_frontend_dir = resources.frontend_dir()
if _frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend")
