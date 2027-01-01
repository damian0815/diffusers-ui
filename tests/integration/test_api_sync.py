from __future__ import annotations

import asyncio
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
import httpx
from httpx import ASGITransport, AsyncClient
from PIL import Image as PILImage
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import selectinload

from backend import config as cfg_mod
from backend.api import boards, images, queue, sync
from backend.gallery.db import Base, get_session
from backend.gallery.models import Gallery, ImageRecord, Tag
from backend.gallery.service import IMG2IMG_BOARD_NAME
from backend.pipeline.preview import PreviewBroadcaster
from backend.queue.manager import QueueManager
from backend.sync.service import SyncService

SOURCE_URL = "http://source-b.local:8766"


def _make_image_bytes(fmt: str = "PNG", color: str = "green", size=(256, 256)) -> bytes:
    buf = BytesIO()
    PILImage.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


async def _add_image(
    session_factory,
    images_dir: Path,
    gallery_id: int,
    image_name: str,
    *,
    write_file: bool = True,
    tags: list[str] | None = None,
    **fields,
) -> None:
    if write_file:
        images_dir.mkdir(parents=True, exist_ok=True)
        fmt = "JPEG" if image_name.lower().endswith((".jpg", ".jpeg")) else "PNG"
        (images_dir / image_name).write_bytes(_make_image_bytes(fmt=fmt))

    async with session_factory() as session:
        rec = ImageRecord(image_name=image_name, gallery_id=gallery_id, **fields)
        if tags:
            tag_objs = []
            for name in tags:
                res = await session.execute(select(Tag).where(Tag.name == name))
                t = res.scalar_one_or_none()
                if t is None:
                    t = Tag(name=name)
                    session.add(t)
                    await session.flush()
                tag_objs.append(t)
            rec.tags = tag_objs
        session.add(rec)
        await session.commit()


async def _wait_for_terminal_state(client: AsyncClient, timeout: float = 5.0) -> dict:
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        resp = await client.get("/api/v1/sync/status")
        assert resp.status_code == 200
        data = resp.json()
        if data["state"] in ("completed", "stopped", "failed"):
            return data
        await asyncio.sleep(0.02)
    raise AssertionError("Sync did not reach a terminal state before timeout.")


@pytest.fixture
async def sync_env(tmp_path, monkeypatch):
    """Build two isolated FastAPI apps: Source B and Target A."""
    source_images_dir = tmp_path / "source_images"
    source_thumbs_dir = tmp_path / "source_images" / "thumbs"
    target_images_dir = tmp_path / "target_images"
    target_thumbs_dir = tmp_path / "target_images" / "thumbs"
    for d in (source_images_dir, source_thumbs_dir, target_images_dir, target_thumbs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Source B's images.router serves /full from settings.images_dir.
    monkeypatch.setattr(cfg_mod.settings, "images_dir", source_images_dir)
    monkeypatch.setattr(cfg_mod.settings, "thumbnails_dir", source_thumbs_dir)

    source_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'source.db'}")
    target_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'target.db'}")
    async with source_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with target_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    source_sf = async_sessionmaker(source_engine, expire_on_commit=False)
    target_sf = async_sessionmaker(target_engine, expire_on_commit=False)

    async def _source_session():
        async with source_sf() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def _target_session():
        async with target_sf() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    # Source B app (uses real boards & images routers, untouched)
    source_app = FastAPI(title="source-b")
    source_app.state.broadcaster = PreviewBroadcaster()
    source_app.dependency_overrides[get_session] = _source_session
    source_app.include_router(boards.router)
    source_app.include_router(images.router)

    # Target A app
    target_broadcaster = PreviewBroadcaster()
    target_queue = QueueManager()
    target_sync = SyncService(
        session_factory=target_sf,
        broadcaster=target_broadcaster,
        sources_path=tmp_path / "sync_sources.json",
        images_dir=target_images_dir,
        thumbnails_dir=target_thumbs_dir,
        http_client_factory=lambda: AsyncClient(transport=ASGITransport(app=source_app)),
    )

    target_app = FastAPI(title="target-a")
    target_app.state.broadcaster = target_broadcaster
    target_app.state.queue = target_queue
    target_app.state.sync_service = target_sync
    target_app.state.registry = SimpleNamespace(get=lambda key: None)
    target_app.dependency_overrides[get_session] = _target_session
    target_app.include_router(boards.router)
    target_app.include_router(images.router)
    target_app.include_router(queue.router)
    target_app.include_router(sync.router)

    async with AsyncClient(
        transport=ASGITransport(app=target_app), base_url="http://target-a"
    ) as target_client:
        yield SimpleNamespace(
            client=target_client,
            source_app=source_app,
            target_app=target_app,
            source_sf=source_sf,
            target_sf=target_sf,
            source_images_dir=source_images_dir,
            target_images_dir=target_images_dir,
            target_thumbs_dir=target_thumbs_dir,
            sync_service=target_sync,
        )

    await target_sync.shutdown()
    await source_engine.dispose()
    await target_engine.dispose()


async def _seed_gallery(session_factory, board_id: str, name: str, created_at=None) -> Gallery:
    async with session_factory() as session:
        g = Gallery(
            board_id=board_id,
            name=name,
            created_at=created_at or datetime(2026, 1, 1, 12, 0, 0),
        )
        session.add(g)
        await session.commit()
        await session.refresh(g)
        return g


# ---------------------------------------------------------------------------
# 1. Preview accuracy & unreachable remote
# ---------------------------------------------------------------------------

async def test_preview_accuracy_and_errors(sync_env):
    src_default = await _seed_gallery(sync_env.source_sf, "src-def", "Default")
    src_new = await _seed_gallery(sync_env.source_sf, "src-new", "Landscapes")
    tgt_default = await _seed_gallery(sync_env.target_sf, "tgt-def", "Default")

    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_default.id, "shared.png")
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_default.id, "only_b_1.png")
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_new.id, "only_b_2.png")
    await _add_image(sync_env.target_sf, sync_env.target_images_dir, tgt_default.id, "shared.png")

    events: list[tuple[str, dict]] = []
    orig_broadcast = sync_env.target_app.state.broadcaster.broadcast_event

    async def _capture(event: str, data: dict) -> None:
        events.append((event, dict(data)))
        await orig_broadcast(event, data)

    sync_env.target_app.state.broadcaster.broadcast_event = _capture

    resp = await sync_env.client.post("/api/v1/sync/preview", json={"source_url": SOURCE_URL})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_boards"] == 2
    assert body["new_boards"] == 1
    assert body["total_images"] == 3
    assert body["new_images"] == 2
    assert body["existing_images"] == 1

    check_events = [data for ev, data in events if ev == "sync_check_progress"]
    assert len(check_events) >= 3
    assert check_events[0]["phase"] == "listing_boards"
    assert any(
        ev["phase"] == "checking_boards"
        and ev["total_boards"] == 2
        and ev["total_images"] == 3
        for ev in check_events
    )
    assert check_events[-1]["phase"] == "comparing"
    assert check_events[-1]["completed_boards"] == 2
    assert check_events[-1]["checked_images"] == 3

    by_name = {b["board_name"]: b for b in body["boards"]}
    assert by_name["Default"]["will_create"] is False
    assert by_name["Default"]["local_board_id"] == "tgt-def"
    assert by_name["Default"]["existing_images"] == 1
    assert by_name["Default"]["new_images"] == 1
    assert by_name["Landscapes"]["will_create"] is True
    assert by_name["Landscapes"]["new_images"] == 1

    # Invalid URL -> 422
    bad = await sync_env.client.post("/api/v1/sync/preview", json={"source_url": "ftp://bad"})
    assert bad.status_code == 422

    # Unreachable remote -> 502
    def _failing_transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    sync_env.sync_service._http_client_factory = lambda: AsyncClient(
        transport=httpx.MockTransport(_failing_transport)
    )
    unreachable = await sync_env.client.post(
        "/api/v1/sync/preview", json={"source_url": "http://127.0.0.1:19999"}
    )
    assert unreachable.status_code == 502


# ---------------------------------------------------------------------------
# 2, 3, 4. Full additive sync, additive-only invariant, idempotency
# ---------------------------------------------------------------------------

async def test_full_additive_sync_invariant_and_idempotency(sync_env):
    src_img2img = await _seed_gallery(sync_env.source_sf, "src-i2i", IMG2IMG_BOARD_NAME)
    src_art = await _seed_gallery(sync_env.source_sf, "src-art", "Art")
    tgt_only = await _seed_gallery(sync_env.target_sf, "tgt-only", "Local Only")
    tgt_art = await _seed_gallery(sync_env.target_sf, "tgt-art", "Art")

    # Source B has img2img source + reference, plus a rich generated image, plus a shared image
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_img2img.id, "source_main.png")
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_img2img.id, "source_ref.png")
    await _add_image(
        sync_env.source_sf,
        sync_env.source_images_dir,
        src_art.id,
        "rich_gen.jpg",
        prompt="cyberpunk city",
        negative_prompt="fog",
        seed=777,
        starred=True,
        bookmarked=True,
        source_image="source_main.png",
        reference_images=json.dumps(["source_ref.png"]),
        lora_keys=json.dumps(["neon.safetensors"]),
        lora_strengths=json.dumps([0.75]),
        tags=["scifi", "neon"],
    )
    await _add_image(
        sync_env.source_sf,
        sync_env.source_images_dir,
        src_art.id,
        "shared_conflict.png",
        prompt="remote version",
        starred=False,
    )

    # Target A already has "Local Only" board + image, and "shared_conflict.png" with starred=True
    await _add_image(sync_env.target_sf, sync_env.target_images_dir, tgt_only.id, "local_only.png")
    await _add_image(
        sync_env.target_sf,
        sync_env.target_images_dir,
        tgt_art.id,
        "shared_conflict.png",
        prompt="local version",
        starred=True,
    )

    start_resp = await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    assert start_resp.status_code == 202
    final = await _wait_for_terminal_state(sync_env.client)
    assert final["state"] == "completed"
    assert final["copied_images"] == 3
    assert final["skipped_images"] == 1
    assert final["failed_images"] == 0

    # Verify files & thumbnails created
    for name in ("source_main.png", "source_ref.png", "rich_gen.jpg"):
        assert (sync_env.target_images_dir / name).exists()
        assert (sync_env.target_thumbs_dir / name).exists()

    # Verify full metadata + additive-only invariant
    async with sync_env.target_sf() as session:
        rich = (
            await session.execute(
                select(ImageRecord)
                .where(ImageRecord.image_name == "rich_gen.jpg")
                .options(selectinload(ImageRecord.tags))
            )
        ).scalar_one()
        assert rich.prompt == "cyberpunk city"
        assert rich.starred is True
        assert rich.bookmarked is True
        assert rich.source_image == "source_main.png"
        assert json.loads(rich.reference_images) == ["source_ref.png"]
        assert json.loads(rich.lora_keys) == ["neon.safetensors"]
        assert sorted(t.name for t in rich.tags) == ["neon", "scifi"]

        conflict = (
            await session.execute(
                select(ImageRecord).where(ImageRecord.image_name == "shared_conflict.png")
            )
        ).scalar_one()
        assert conflict.prompt == "local version"
        assert conflict.starred is True

        local_only = (
            await session.execute(
                select(ImageRecord).where(ImageRecord.image_name == "local_only.png")
            )
        ).scalar_one_or_none()
        assert local_only is not None

    # Idempotency: second sync copies 0 and skips all 4
    second = await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    assert second.status_code == 202
    final2 = await _wait_for_terminal_state(sync_env.client)
    assert final2["state"] == "completed"
    assert final2["copied_images"] == 0
    assert final2["skipped_images"] == 4


# ---------------------------------------------------------------------------
# 5. Special boards deduplication
# ---------------------------------------------------------------------------

async def test_special_boards_deduplication(sync_env):
    src_def = await _seed_gallery(sync_env.source_sf, "src-default-uuid", "Default")
    src_i2i = await _seed_gallery(sync_env.source_sf, "src-i2i-uuid", IMG2IMG_BOARD_NAME)
    tgt_def = await _seed_gallery(sync_env.target_sf, "tgt-default-uuid", "Default")
    tgt_i2i = await _seed_gallery(sync_env.target_sf, "tgt-i2i-uuid", IMG2IMG_BOARD_NAME)

    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_def.id, "from_b_def.png")
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_i2i.id, "from_b_i2i.png")
    await _add_image(sync_env.target_sf, sync_env.target_images_dir, tgt_def.id, "from_a_def.png")
    await _add_image(sync_env.target_sf, sync_env.target_images_dir, tgt_i2i.id, "from_a_i2i.png")

    await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    final = await _wait_for_terminal_state(sync_env.client)
    assert final["state"] == "completed"

    async with sync_env.target_sf() as session:
        all_galleries = (await session.execute(select(Gallery))).scalars().all()
        assert [g.name for g in all_galleries].count("Default") == 1
        assert [g.name for g in all_galleries].count(IMG2IMG_BOARD_NAME) == 1

        def_imgs = (
            await session.execute(
                select(ImageRecord.image_name).where(ImageRecord.gallery_id == tgt_def.id)
            )
        ).scalars().all()
        assert set(def_imgs) == {"from_a_def.png", "from_b_def.png"}

        i2i_imgs = (
            await session.execute(
                select(ImageRecord.image_name).where(ImageRecord.gallery_id == tgt_i2i.id)
            )
        ).scalars().all()
        assert set(i2i_imgs) == {"from_a_i2i.png", "from_b_i2i.png"}


# ---------------------------------------------------------------------------
# 6. Selective board sync
# ---------------------------------------------------------------------------

async def test_selective_board_sync(sync_env):
    b1 = await _seed_gallery(sync_env.source_sf, "b-keep", "Keep")
    b2 = await _seed_gallery(sync_env.source_sf, "b-skip", "Skip")
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, b1.id, "keep.png")
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, b2.id, "skip.png")

    resp = await sync_env.client.post(
        "/api/v1/sync/start",
        json={"source_url": SOURCE_URL, "board_ids": ["b-keep"]},
    )
    assert resp.status_code == 202
    final = await _wait_for_terminal_state(sync_env.client)
    assert final["state"] == "completed"
    assert final["copied_images"] == 1

    assert (sync_env.target_images_dir / "keep.png").exists()
    assert not (sync_env.target_images_dir / "skip.png").exists()


# ---------------------------------------------------------------------------
# 7. Serial counter update
# ---------------------------------------------------------------------------

async def test_serial_counter_updated_after_sync(sync_env):
    src_b = await _seed_gallery(sync_env.source_sf, "src-serial", "Serials")
    await _add_image(
        sync_env.source_sf,
        sync_env.source_images_dir,
        src_b.id,
        "high_serial.png",
        request_serial_number=500,
    )

    await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    final = await _wait_for_terminal_state(sync_env.client)
    assert final["state"] == "completed"

    enq = await sync_env.client.post(
        "/api/v1/queue/default/enqueue_batch",
        json={
            "batch": {
                "prompt": "after sync",
                "negative_prompt": "",
                "seed": 1,
                "width": 512,
                "height": 512,
                "steps": 10,
                "cfg": 7.0,
                "sampler": "euler_a",
                "model_key": "test_model",
                "board_id": "src-serial",
            }
        },
    )
    assert enq.status_code == 200
    assert enq.json()["items"][0]["item_id"] > 500


# ---------------------------------------------------------------------------
# 8. Per-image failure resilience
# ---------------------------------------------------------------------------

async def test_per_image_failure_resilience(sync_env):
    src_b = await _seed_gallery(sync_env.source_sf, "src-resilient", "Resilient")
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_b.id, "good1.png")
    await _add_image(
        sync_env.source_sf,
        sync_env.source_images_dir,
        src_b.id,
        "missing_on_disk.png",
        write_file=False,
    )
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_b.id, "good2.png")

    await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    final = await _wait_for_terminal_state(sync_env.client)
    assert final["state"] == "completed"
    assert final["copied_images"] == 2
    assert final["failed_images"] == 1
    assert len(final["errors"]) == 1
    assert final["errors"][0]["image_name"] == "missing_on_disk.png"


# ---------------------------------------------------------------------------
# 9 & 10. Concurrency guard, pause, resume, and stop
# ---------------------------------------------------------------------------

async def test_pause_resume_concurrency_guard_and_stop(sync_env):
    src_b = await _seed_gallery(sync_env.source_sf, "src-ctrl", "Controlled")
    for idx in range(6):
        await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_b.id, f"img_{idx}.png")

    # Use concurrency=1 and a gate on the first image download so pause/stop are deterministic
    sync_env.sync_service._max_concurrency = 1
    first_download_started = asyncio.Event()
    release_first_download = asyncio.Event()
    base_transport = ASGITransport(app=sync_env.source_app)

    class _GatedTransport(httpx.AsyncBaseTransport):
        def __init__(self):
            self._gated_once = False

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if not self._gated_once and "/full" in request.url.path:
                self._gated_once = True
                first_download_started.set()
                await release_first_download.wait()
            return await base_transport.handle_async_request(request)

    sync_env.sync_service._http_client_factory = lambda: AsyncClient(transport=_GatedTransport())

    # Start sync
    resp = await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    assert resp.status_code == 202
    await asyncio.wait_for(first_download_started.wait(), timeout=2.0)

    # Concurrency guard while running -> 409
    dup = await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    assert dup.status_code == 409

    # Pause while first download is in-flight
    pause_resp = await sync_env.client.post("/api/v1/sync/pause")
    assert pause_resp.status_code == 200
    assert pause_resp.json()["state"] == "paused"

    # Concurrency guard while paused -> 409
    dup_paused = await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    assert dup_paused.status_code == 409

    # Release first download; worker should finish img_0 and pause before img_1
    release_first_download.set()
    await asyncio.sleep(0.1)
    st = (await sync_env.client.get("/api/v1/sync/status")).json()
    assert st["state"] == "paused"
    assert st["copied_images"] == 1

    # Resume and verify remaining 5 images complete
    res_resp = await sync_env.client.post("/api/v1/sync/resume")
    assert res_resp.status_code == 200
    assert res_resp.json()["state"] == "running"
    final = await _wait_for_terminal_state(sync_env.client)
    assert final["state"] == "completed"
    assert final["copied_images"] == 6


async def test_stop_while_paused_leaves_clean_state_and_allows_continuation(sync_env):
    src_b = await _seed_gallery(sync_env.source_sf, "src-stop", "Stoppable")
    for idx in range(5):
        await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_b.id, f"stop_{idx}.png")

    sync_env.sync_service._max_concurrency = 1
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    base_transport = ASGITransport(app=sync_env.source_app)

    class _GatedTransport(httpx.AsyncBaseTransport):
        def __init__(self):
            self._gated_once = False

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if not self._gated_once and "/full" in request.url.path:
                self._gated_once = True
                first_started.set()
                await release_first.wait()
            return await base_transport.handle_async_request(request)

    sync_env.sync_service._http_client_factory = lambda: AsyncClient(transport=_GatedTransport())

    await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    await asyncio.wait_for(first_started.wait(), timeout=2.0)
    await sync_env.client.post("/api/v1/sync/pause")
    release_first.set()
    await asyncio.sleep(0.1)

    # Stop while paused — must not hang and must transition cleanly to "stopped"
    stop_resp = await sync_env.client.post("/api/v1/sync/stop")
    assert stop_resp.status_code == 200
    stopped = stop_resp.json()
    assert stopped["state"] == "stopped"
    assert stopped["copied_images"] == 1
    assert not list(sync_env.target_images_dir.glob("*.sync.tmp"))
    assert not list(sync_env.target_thumbs_dir.glob("*.sync.tmp"))

    # Stopping again when already stopped -> 409
    assert (await sync_env.client.post("/api/v1/sync/stop")).status_code == 409

    # Subsequent sync copies only the remaining 4 images
    sync_env.sync_service._http_client_factory = lambda: AsyncClient(
        transport=ASGITransport(app=sync_env.source_app)
    )
    await sync_env.client.post("/api/v1/sync/start", json={"source_url": SOURCE_URL})
    final = await _wait_for_terminal_state(sync_env.client)
    assert final["state"] == "completed"
    assert final["copied_images"] == 4
    assert final["skipped_images"] == 1


# ---------------------------------------------------------------------------
# 11. Saved sources endpoints
# ---------------------------------------------------------------------------

async def test_saved_sources_endpoints(sync_env):
    await _seed_gallery(sync_env.source_sf, "src-s", "Saved")
    await sync_env.client.post("/api/v1/sync/start", json={"source_url": f"{SOURCE_URL}/"})
    await _wait_for_terminal_state(sync_env.client)

    list_resp = await sync_env.client.get("/api/v1/sync/sources")
    assert list_resp.status_code == 200
    sources = list_resp.json()["sources"]
    assert len(sources) == 1
    assert sources[0]["url"] == SOURCE_URL
    assert sources[0]["last_synced_at"] is not None

    del_resp = await sync_env.client.delete("/api/v1/sync/sources", params={"url": SOURCE_URL})
    assert del_resp.status_code == 200
    assert (await sync_env.client.get("/api/v1/sync/sources")).json()["sources"] == []

    missing = await sync_env.client.delete("/api/v1/sync/sources", params={"url": SOURCE_URL})
    assert missing.status_code == 404


# ---------------------------------------------------------------------------
# 12. Additive starred-state sync
# ---------------------------------------------------------------------------

async def test_remote_sync_starred_state_is_additive_and_toggleable(sync_env):
    src_b = await _seed_gallery(sync_env.source_sf, "board-star", "Favorites")
    tgt_b = await _seed_gallery(sync_env.target_sf, "board-star", "Favorites")

    # 1. Remote starred=True, local starred=False -> should become True
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_b.id, "newly_starred.png", starred=True)
    await _add_image(sync_env.target_sf, sync_env.target_images_dir, tgt_b.id, "newly_starred.png", starred=False)

    # 2. Remote starred=False, local starred=True -> MUST stay True (additive only!)
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_b.id, "local_star_kept.png", starred=False)
    await _add_image(sync_env.target_sf, sync_env.target_images_dir, tgt_b.id, "local_star_kept.png", starred=True)

    # 3. Both starred=True -> no-op
    await _add_image(sync_env.source_sf, sync_env.source_images_dir, src_b.id, "both_starred.png", starred=True)
    await _add_image(sync_env.target_sf, sync_env.target_images_dir, tgt_b.id, "both_starred.png", starred=True)

    # Preview reports exact star_updates count
    prev_resp = await sync_env.client.post("/api/v1/sync/preview", json={"source_url": SOURCE_URL})
    assert prev_resp.status_code == 200
    prev = prev_resp.json()
    assert prev["new_images"] == 0
    assert prev["existing_images"] == 3
    assert prev["star_updates"] == 1
    assert prev["boards"][0]["star_updates"] == 1

    # With sync_starred=False, nothing is starred
    resp_off = await sync_env.client.post(
        "/api/v1/sync/start",
        json={"source_url": SOURCE_URL, "sync_starred": False},
    )
    assert resp_off.status_code == 202
    final_off = await _wait_for_terminal_state(sync_env.client)
    assert final_off["state"] == "completed"
    assert final_off["starred_images"] == 0
    assert final_off["skipped_images"] == 3

    async with sync_env.target_sf() as session:
        states = {
            r.image_name: r.starred
            for r in (await session.execute(select(ImageRecord))).scalars().all()
        }
        assert states == {
            "newly_starred.png": False,
            "local_star_kept.png": True,
            "both_starred.png": True,
        }

    # With sync_starred=True (default), newly_starred flips False->True, local_star_kept stays True
    resp_on = await sync_env.client.post(
        "/api/v1/sync/start",
        json={"source_url": SOURCE_URL},
    )
    assert resp_on.status_code == 202
    final_on = await _wait_for_terminal_state(sync_env.client)
    assert final_on["state"] == "completed"
    assert final_on["copied_images"] == 0
    assert final_on["starred_images"] == 1
    assert final_on["skipped_images"] == 2

    async with sync_env.target_sf() as session:
        states = {
            r.image_name: r.starred
            for r in (await session.execute(select(ImageRecord))).scalars().all()
        }
        assert states == {
            "newly_starred.png": True,
            "local_star_kept.png": True,
            "both_starred.png": True,
        }

    # Second preview now shows 0 star_updates
    prev2 = (
        await sync_env.client.post("/api/v1/sync/preview", json={"source_url": SOURCE_URL})
    ).json()
    assert prev2["star_updates"] == 0
