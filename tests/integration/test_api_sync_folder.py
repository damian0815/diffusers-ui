from __future__ import annotations

import asyncio
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from PIL import Image as PILImage
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import selectinload

from backend.api import boards, images, sync
from backend.gallery.db import Base, get_session
from backend.gallery.models import Gallery, ImageRecord
from backend.pipeline.preview import PreviewBroadcaster
from backend.sync.service import SyncService


def _make_image_bytes(fmt: str = "PNG", color: str = "blue", size=(128, 128)) -> bytes:
    buf = BytesIO()
    PILImage.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def _write_export_item(
    root: Path,
    model_dir: str,
    gallery: str,
    image_name: str,
    metadata: dict | None = None,
    *,
    raw_json: str | None = None,
) -> Path:
    gdir = root / model_dir / gallery
    gdir.mkdir(parents=True, exist_ok=True)
    fmt = "JPEG" if image_name.lower().endswith((".jpg", ".jpeg")) else "PNG"
    img_path = gdir / image_name
    img_path.write_bytes(_make_image_bytes(fmt=fmt))
    if raw_json is not None:
        (gdir / f"{img_path.stem}.json").write_text(raw_json, encoding="utf-8")
    elif metadata is not None:
        (gdir / f"{img_path.stem}.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
    return img_path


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
async def folder_sync_env(tmp_path):
    target_images_dir = tmp_path / "target_images"
    target_thumbs_dir = tmp_path / "target_images" / "thumbs"
    target_images_dir.mkdir(parents=True, exist_ok=True)
    target_thumbs_dir.mkdir(parents=True, exist_ok=True)

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'target.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, expire_on_commit=False)

    async def _session_dep():
        async with sf() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    broadcaster = PreviewBroadcaster()
    sync_service = SyncService(
        session_factory=sf,
        broadcaster=broadcaster,
        sources_path=tmp_path / "sync_sources.json",
        images_dir=target_images_dir,
        thumbnails_dir=target_thumbs_dir,
    )

    app = FastAPI(title="folder-sync-test")
    app.state.broadcaster = broadcaster
    app.state.sync_service = sync_service
    app.dependency_overrides[get_session] = _session_dep
    app.include_router(boards.router)
    app.include_router(images.router)
    app.include_router(sync.router)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield SimpleNamespace(
            client=client,
            sf=sf,
            broadcaster=broadcaster,
            sync_service=sync_service,
            target_images_dir=target_images_dir,
            target_thumbs_dir=target_thumbs_dir,
            export_root=tmp_path / "export_root",
        )

    await sync_service.shutdown()
    await engine.dispose()


async def test_folder_preview_validation_and_counts(folder_sync_env):
    env = folder_sync_env

    # Non-existent folder -> 422
    resp = await env.client.post(
        "/api/v1/sync/preview",
        json={"source_url": str(env.export_root / "missing"), "source_type": "folder"},
    )
    assert resp.status_code == 422

    # Seed existing local gallery & image
    async with env.sf() as session:
        existing_gallery = Gallery(
            board_id="local-landscapes-uuid",
            name="Landscapes",
            created_at=datetime(2026, 1, 1, 12, 0, 0),
        )
        session.add(existing_gallery)
        await session.flush()
        session.add(
            ImageRecord(
                image_name="already_here.png",
                gallery_id=existing_gallery.id,
                prompt="original prompt",
            )
        )
        await session.commit()

    # Create folder layout across two models
    _write_export_item(env.export_root, "SDXL", "Landscapes", "already_here.png", {"prompt": "new"})
    _write_export_item(env.export_root, "SDXL", "Landscapes", "mountain.png", {"prompt": "mountain"})
    _write_export_item(env.export_root, "SDXL", "Landscapes", "no_sidecar.png", None)  # skipped
    _write_export_item(env.export_root, "Z-Image", "Landscapes", "valley.jpg", {"prompt": "valley"})
    _write_export_item(env.export_root, "Z-Image", "Portraits", "face.png", {"prompt": "portrait"})

    resp = await env.client.post(
        "/api/v1/sync/preview",
        json={"source_url": str(env.export_root), "source_type": "folder"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source_type"] == "folder"
    assert data["source_url"] == str(env.export_root.resolve())
    assert data["total_boards"] == 2
    assert data["new_boards"] == 1
    assert data["total_images"] == 4
    assert data["new_images"] == 3
    assert data["existing_images"] == 1

    by_name = {b["board_name"]: b for b in data["boards"]}
    assert by_name["Landscapes"]["will_create"] is False
    assert by_name["Landscapes"]["local_board_id"] == "local-landscapes-uuid"
    assert by_name["Landscapes"]["new_images"] == 2
    assert by_name["Landscapes"]["existing_images"] == 1
    assert by_name["Portraits"]["will_create"] is True
    assert by_name["Portraits"]["new_images"] == 1


async def test_folder_import_end_to_end(folder_sync_env):
    env = folder_sync_env

    # Pre-seed an existing gallery & image to verify additive merge + duplicate skip
    async with env.sf() as session:
        existing_gallery = Gallery(board_id="existing-uuid", name="Landscapes")
        session.add(existing_gallery)
        await session.flush()
        session.add(
            ImageRecord(
                image_name="dup.png",
                gallery_id=existing_gallery.id,
                prompt="keep original",
            )
        )
        await session.commit()

    src_dup = _write_export_item(
        env.export_root, "Model One", "Landscapes", "dup.png",
        {"prompt": "should not overwrite"},
    )
    src_a = _write_export_item(
        env.export_root, "Model One", "Landscapes", "img_a.png",
        {
            "image_name": "img_a.png",
            "prompt": "alpine lake",
            "negative_prompt": "blurry",
            "seed": 12345,
            "width": 1024,
            "height": 768,
            "steps": 28,
            "cfg": 5.5,
            "sampler": "euler_a",
            "model_key": "m-key-1",
            "model_name": "Explicit Model Name",
            "starred": True,
            "bookmarked": True,
            "request_serial_number": 77,
            "tags": ["nature", "water"],
            "lora_keys": ["style.safetensors"],
            "lora_strengths": [0.8],
        },
    )
    src_b = _write_export_item(
        env.export_root, "Fallback Model", "Landscapes", "img_b.jpg",
        {
            "prompt": "sunset",
            "seed": 99,
            # model_name intentionally omitted -> falls back to "Fallback Model"
        },
    )
    _write_export_item(
        env.export_root, "Fallback Model", "Portraits", "img_c.png",
        {"prompt": "studio portrait"},
    )

    resp = await env.client.post(
        "/api/v1/sync/start",
        json={"source_url": str(env.export_root), "source_type": "folder"},
    )
    assert resp.status_code == 202
    assert resp.json()["source_type"] == "folder"

    final = await _wait_for_terminal_state(env.client)
    assert final["state"] == "completed"
    assert final["source_type"] == "folder"
    assert final["copied_images"] == 3
    assert final["skipped_images"] == 1
    assert final["failed_images"] == 0
    assert final["completed_boards"] == 2

    # Source files are untouched
    assert src_dup.exists() and src_a.exists() and src_b.exists()

    # Target files + thumbnails exist
    for name in ("img_a.png", "img_b.jpg", "img_c.png"):
        assert (env.target_images_dir / name).is_file()
        assert (env.target_thumbs_dir / name).is_file()

    # Verify DB state
    async with env.sf() as session:
        galleries = (await session.execute(select(Gallery))).scalars().all()
        by_name = {g.name: g for g in galleries}
        assert set(by_name.keys()) == {"Landscapes", "Portraits"}
        assert by_name["Landscapes"].board_id == "existing-uuid"
        # Newly created board gets a UUID, not the gallery name
        assert by_name["Portraits"].board_id != "Portraits"

        recs = (
            await session.execute(
                select(ImageRecord).options(selectinload(ImageRecord.tags))
            )
        ).scalars().all()
        rec_by_name = {r.image_name: r for r in recs}

        # Duplicate was skipped
        assert rec_by_name["dup.png"].prompt == "keep original"

        # Full metadata preserved
        a = rec_by_name["img_a.png"]
        assert a.gallery_id == by_name["Landscapes"].id
        assert a.prompt == "alpine lake"
        assert a.negative_prompt == "blurry"
        assert a.seed == 12345
        assert a.width == 1024 and a.height == 768
        assert a.steps == 28 and a.cfg == 5.5
        assert a.model_key == "m-key-1"
        assert a.model_name == "Explicit Model Name"
        assert a.starred is True and a.bookmarked is True
        assert a.request_serial_number == 77
        assert sorted(t.name for t in a.tags) == ["nature", "water"]
        assert json.loads(a.lora_keys) == ["style.safetensors"]
        assert json.loads(a.lora_strengths) == [0.8]

        # Merged into Landscapes + fallback model_name from folder
        b = rec_by_name["img_b.jpg"]
        assert b.gallery_id == by_name["Landscapes"].id
        assert b.model_name == "Fallback Model"

        # Portraits created and populated
        c = rec_by_name["img_c.png"]
        assert c.gallery_id == by_name["Portraits"].id
        assert c.model_name == "Fallback Model"

    # Saved source is remembered with source_type="folder"
    sources_resp = await env.client.get("/api/v1/sync/sources")
    assert sources_resp.status_code == 200
    sources = sources_resp.json()["sources"]
    assert len(sources) == 1
    assert sources[0]["source_type"] == "folder"
    assert sources[0]["url"] == str(env.export_root.resolve())
    assert sources[0]["last_synced_at"] is not None

    del_resp = await env.client.delete(
        "/api/v1/sync/sources",
        params={"url": sources[0]["url"], "source_type": "folder"},
    )
    assert del_resp.status_code == 200


async def test_folder_import_selective_boards_and_corrupt_json(folder_sync_env):
    env = folder_sync_env

    _write_export_item(env.export_root, "M1", "Selected", "good.png", {"prompt": "ok"})
    _write_export_item(env.export_root, "M1", "Selected", "bad.png", raw_json="{broken")
    _write_export_item(env.export_root, "M1", "SkippedBoard", "other.png", {"prompt": "skip"})

    resp = await env.client.post(
        "/api/v1/sync/start",
        json={
            "source_url": str(env.export_root),
            "source_type": "folder",
            "board_ids": ["Selected"],
        },
    )
    assert resp.status_code == 202

    final = await _wait_for_terminal_state(env.client)
    assert final["state"] == "completed"
    assert final["copied_images"] == 1
    assert final["failed_images"] == 1
    assert len(final["errors"]) == 1
    assert final["errors"][0]["image_name"] == "bad.png"

    assert (env.target_images_dir / "good.png").is_file()
    assert not (env.target_images_dir / "bad.png").exists()
    assert not (env.target_images_dir / "other.png").exists()

    async with env.sf() as session:
        names = [g.name for g in (await session.execute(select(Gallery))).scalars().all()]
        assert names == ["Selected"]


async def test_folder_preview_caches_scan_and_reports_progress_phases(
    folder_sync_env, monkeypatch
):
    env = folder_sync_env
    _write_export_item(env.export_root, "M1", "BoardA", "a1.png", {"prompt": "p1"})
    _write_export_item(env.export_root, "M2", "BoardB", "b1.jpg", {"prompt": "p2"})

    events: list[tuple[str, dict]] = []
    orig_broadcast = env.broadcaster.broadcast_event

    async def _capture(event: str, data: dict):
        events.append((event, dict(data)))
        return await orig_broadcast(event, data)

    monkeypatch.setattr(env.broadcaster, "broadcast_event", _capture)

    # Preview populates the short-lived scan cache and emits sync_scan_progress
    prev = await env.client.post(
        "/api/v1/sync/preview",
        json={"source_url": str(env.export_root), "source_type": "folder"},
    )
    assert prev.status_code == 200
    assert any(ev == "sync_scan_progress" for ev, _ in events)
    assert env.sync_service._folder_scan_cache is not None

    # Starting immediately consumes the cached scan (no second directory walk)
    scan_calls = {"n": 0}
    orig_scan = __import__("backend.sync.folder", fromlist=["_scan_directory"])._scan_directory

    def _counting_scan(*args, **kwargs):
        scan_calls["n"] += 1
        return orig_scan(*args, **kwargs)

    monkeypatch.setattr("backend.sync.folder._scan_directory", _counting_scan)

    start_resp = await env.client.post(
        "/api/v1/sync/start",
        json={"source_url": str(env.export_root), "source_type": "folder"},
    )
    assert start_resp.status_code == 202
    final = await _wait_for_terminal_state(env.client)
    assert final["state"] == "completed"
    assert final["phase"] == "done"
    assert final["current_file"] is None
    assert final["current_board"] is None
    assert final["last_activity_at"] is not None
    assert final["copied_images"] == 2
    assert scan_calls["n"] == 0

    progress_phases = [
        data.get("phase") for ev, data in events if ev == "sync_progress"
    ]
    assert "syncing" in progress_phases
    assert "done" in progress_phases


async def test_folder_match_regex_and_import_selected_folders(folder_sync_env):
    env = folder_sync_env

    _write_export_item(env.export_root, "Z-Image-Turbo", "Portraits", "zt_p.png", {"prompt": "zt p"})
    _write_export_item(env.export_root, "Z-Image-Turbo", "Landscapes", "zt_l.png", {"prompt": "zt l"})
    _write_export_item(env.export_root, "Z-Image-Base", "Portraits", "zb_p.png", {"prompt": "zb p"})
    _write_export_item(env.export_root, "SDXL", "Portraits", "sdxl_p.png", {"prompt": "sdxl p"})

    # 1. Invalid regex -> 422
    bad_resp = await env.client.post(
        "/api/v1/sync/match-folders",
        json={"pattern": f"{env.export_root}/Z-Image-[broken"},
    )
    assert bad_resp.status_code == 422

    # 2. Match regex across Z-Image-* models -> Portraits & Landscapes
    pattern = f"{env.export_root}/Z-Image-.*/(Portraits|Landscapes)"
    match_resp = await env.client.post(
        "/api/v1/sync/match-folders",
        json={"pattern": pattern},
    )
    assert match_resp.status_code == 200
    match_data = match_resp.json()
    assert match_data["is_regex"] is True
    assert [(f["parent_name"], f["name"]) for f in match_data["folders"]] == [
        ("Z-Image-Base", "Portraits"),
        ("Z-Image-Turbo", "Landscapes"),
        ("Z-Image-Turbo", "Portraits"),
    ]

    # 3. User selects only the two Portraits folders (deselecting Landscapes)
    selected_paths = [f["path"] for f in match_data["folders"] if f["name"] == "Portraits"]
    prev_resp = await env.client.post(
        "/api/v1/sync/preview",
        json={
            "source_url": pattern,
            "source_type": "folder",
            "folder_paths": selected_paths,
        },
    )
    assert prev_resp.status_code == 200
    prev_data = prev_resp.json()
    assert prev_data["total_boards"] == 1
    assert prev_data["boards"][0]["board_name"] == "Portraits"
    assert prev_data["new_images"] == 2

    # 4. Start import with selected folders -> recovers gallery & parent model names
    start_resp = await env.client.post(
        "/api/v1/sync/start",
        json={
            "source_url": pattern,
            "source_type": "folder",
            "folder_paths": selected_paths,
        },
    )
    assert start_resp.status_code == 202
    final = await _wait_for_terminal_state(env.client)
    assert final["state"] == "completed"
    assert final["copied_images"] == 2

    async with env.sf() as session:
        recs = (await session.execute(select(ImageRecord))).scalars().all()
        by_name = {r.image_name: r for r in recs}
        assert set(by_name.keys()) == {"zt_p.png", "zb_p.png"}
        assert by_name["zt_p.png"].model_name == "Z-Image-Turbo"
        assert by_name["zb_p.png"].model_name == "Z-Image-Base"
