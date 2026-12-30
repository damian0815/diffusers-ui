from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from PIL import Image as PILImage
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from backend.api import boards, images, workspaces
from backend.config import Settings
from backend.gallery import db as gallery_db
from backend.gallery.models import Gallery, ImageRecord
from backend.pipeline.preview import PreviewBroadcaster
from backend.queue.manager import QueueManager
from backend.queue.store import QueueStore
from backend.sync.models import SyncJobStatus
from backend.workspaces import WorkspaceManager, WorkspaceStore


def _make_png_bytes(color: str = "red") -> bytes:
    buf = BytesIO()
    PILImage.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeWorker:
    def __init__(self):
        self._default_board_id: str | None = None
        self._idle = True
        self._paused = False
        self.batch_state_reloads = 0

    @property
    def is_idle(self) -> bool:
        return self._idle

    @property
    def is_paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def load_batch_state(self) -> None:
        self.batch_state_reloads += 1


class _FakeSyncService:
    def __init__(self):
        self._state = "idle"
        self.cache_invalidations = 0

    def status(self) -> SyncJobStatus:
        return SyncJobStatus(state=self._state)

    def invalidate_scan_cache(self) -> None:
        self.cache_invalidations += 1


@pytest.fixture
async def ws_env(tmp_path, monkeypatch):
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()

    # Isolated engine + sessionmaker that swaps cleanly without touching global app DB
    holder = {"engine": gallery_db._create_engine(f"sqlite+aiosqlite:///{ws_a / 'gallery.db'}")}
    sf = async_sessionmaker(holder["engine"], expire_on_commit=False)
    await gallery_db._init_engine(holder["engine"])

    async def _switch_db(new_url: str) -> None:
        old = holder["engine"]
        new = gallery_db._create_engine(new_url)
        try:
            await gallery_db._init_engine(new)
        except Exception:
            await new.dispose()
            raise
        holder["engine"] = new
        sf.configure(bind=new)
        await old.dispose()

    local_settings = Settings(
        db_url=f"sqlite+aiosqlite:///{ws_a / 'gallery.db'}",
        images_dir=ws_a / "images",
        thumbnails_dir=ws_a / "images" / "thumbs",
        workspaces_json=tmp_path / "workspaces.json",
    )
    local_settings.images_dir.mkdir(parents=True, exist_ok=True)
    local_settings.thumbnails_dir.mkdir(parents=True, exist_ok=True)

    # Point api/images.py at our test settings object so /full serves from active workspace
    monkeypatch.setattr("backend.api.images.settings", local_settings)

    broadcaster = PreviewBroadcaster()
    worker = _FakeWorker()
    sync_service = _FakeSyncService()
    q_store = QueueStore(session_factory=sf)
    q_mgr = QueueManager(store=q_store)

    store = WorkspaceStore(local_settings.workspaces_json)
    manager = WorkspaceManager(
        store=store,
        default_path=ws_a,
        settings_obj=local_settings,
        queue_manager=q_mgr,
        queue_store=q_store,
        worker=worker,
        sync_service=sync_service,
        broadcaster=broadcaster,
        session_factory=sf,
        switch_db_fn=_switch_db,
    )
    await manager.restore_on_startup()

    async def _session_dep():
        async with sf() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app = FastAPI(title="workspace-test")
    app.state.broadcaster = broadcaster
    app.state.workspace_manager = manager
    app.dependency_overrides[gallery_db.get_session] = _session_dep
    app.include_router(boards.router)
    app.include_router(images.router)
    app.include_router(workspaces.router)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield SimpleNamespace(
            client=client,
            manager=manager,
            store=store,
            settings=local_settings,
            sf=sf,
            worker=worker,
            sync_service=sync_service,
            broadcaster=broadcaster,
            ws_a=ws_a,
            ws_b=ws_b,
            switch_db=_switch_db,
        )

    await holder["engine"].dispose()


async def test_workspace_hotswap_needs_init_and_roundtrip(ws_env, monkeypatch):
    env = ws_env
    events: list[tuple[str, dict]] = []
    orig_broadcast = env.broadcaster.broadcast_event

    async def _capture(event: str, data: dict):
        events.append((event, dict(data)))
        return await orig_broadcast(event, data)

    monkeypatch.setattr(env.broadcaster, "broadcast_event", _capture)

    # Seed ws_a with a gallery and image
    async with env.sf() as session:
        g = Gallery(board_id="alpha-uuid", name="Alpha Board")
        session.add(g)
        await session.flush()
        session.add(ImageRecord(image_name="alpha.png", gallery_id=g.id, prompt="alpha"))
        await session.commit()
    (env.ws_a / "images" / "alpha.png").write_bytes(_make_png_bytes("red"))

    # 1. Switching to uninitialized ws_b without create_if_missing -> 409 needs_init
    resp = await env.client.post(
        "/api/v1/workspaces/switch",
        json={"path": str(env.ws_b), "create_if_missing": False},
    )
    assert resp.status_code == 409
    assert resp.json()["code"] == "needs_init"
    assert not (env.ws_b / "gallery.db").exists()
    assert env.manager.active_path == str(env.ws_a.resolve())

    # 2. Confirm initialization -> creates gallery.db + images/ + Default board and switches
    resp = await env.client.post(
        "/api/v1/workspaces/switch",
        json={"path": str(env.ws_b), "name": "Beta WS", "create_if_missing": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["changed"] is True
    assert body["active_path"] == str(env.ws_b.resolve())
    assert (env.ws_b / "gallery.db").is_file()
    assert (env.ws_b / "images").is_dir()
    assert (env.ws_b / "images" / "thumbs").is_dir()
    assert env.worker.batch_state_reloads == 1
    assert env.sync_service.cache_invalidations == 1

    # Boards now come from ws_b (not ws_a)
    b_resp = await env.client.get("/api/v1/boards/")
    board_names = {b["board_name"] for b in b_resp.json()}
    assert "Alpha Board" not in board_names
    assert "Default" in board_names

    # Create a board in ws_b
    c_resp = await env.client.post("/api/v1/boards/", params={"board_name": "Beta Board"})
    assert c_resp.status_code == 200

    # 3. Switch back to ws_a (already initialized, create_if_missing=False succeeds)
    back = await env.client.post(
        "/api/v1/workspaces/switch",
        json={"path": str(env.ws_a), "create_if_missing": False},
    )
    assert back.status_code == 200
    assert back.json()["changed"] is True

    # ws_a's board and image are immediately back
    a_boards = {b["board_name"] for b in (await env.client.get("/api/v1/boards/")).json()}
    assert "Alpha Board" in a_boards
    assert "Beta Board" not in a_boards
    img_resp = await env.client.get("/api/v1/images/i/alpha.png/full")
    assert img_resp.status_code == 200

    # Both switches emitted workspace_switched WS events
    switched = [data for ev, data in events if ev == "workspace_switched"]
    assert len(switched) == 2
    assert switched[0]["path"] == str(env.ws_b.resolve())
    assert switched[1]["path"] == str(env.ws_a.resolve())


async def test_workspace_busy_guards_and_manage_endpoints(ws_env):
    env = ws_env
    # Pre-initialize ws_b so we hit busy guards rather than needs_init
    (env.ws_b / "gallery.db").write_bytes(b"")

    # Worker generating -> 409 busy
    env.worker._idle = False
    r1 = await env.client.post(
        "/api/v1/workspaces/switch",
        json={"path": str(env.ws_b), "create_if_missing": False},
    )
    assert r1.status_code == 409
    assert r1.json()["code"] == "busy"
    env.worker._idle = True

    # Sync running -> 409 busy
    env.sync_service._state = "running"
    r2 = await env.client.post(
        "/api/v1/workspaces/switch",
        json={"path": str(env.ws_b), "create_if_missing": False},
    )
    assert r2.status_code == 409
    assert r2.json()["code"] == "busy"
    env.sync_service._state = "idle"

    # Non-existent folder -> 422
    r3 = await env.client.post(
        "/api/v1/workspaces/switch",
        json={"path": str(env.ws_a / "does_not_exist"), "create_if_missing": True},
    )
    assert r3.status_code == 422

    # Save ws_b, rename it, cannot delete active ws_a, can delete inactive ws_b
    env.store.upsert(str(env.ws_b), name="Temp")
    ren = await env.client.patch(
        "/api/v1/workspaces/",
        json={"path": str(env.ws_b), "name": "Renamed WS"},
    )
    assert ren.status_code == 200
    assert ren.json()["name"] == "Renamed WS"

    del_active = await env.client.delete(
        "/api/v1/workspaces/", params={"path": str(env.ws_a)}
    )
    assert del_active.status_code == 409

    del_inactive = await env.client.delete(
        "/api/v1/workspaces/", params={"path": str(env.ws_b)}
    )
    assert del_inactive.status_code == 200
    # Removing from list never deletes files on disk
    assert env.ws_b.is_dir()


async def test_workspace_restore_on_startup_and_missing_fallback(ws_env, tmp_path):
    env = ws_env

    # Switch to ws_b so workspaces.json remembers ws_b as active
    resp = await env.client.post(
        "/api/v1/workspaces/switch",
        json={"path": str(env.ws_b), "name": "Beta", "create_if_missing": True},
    )
    assert resp.status_code == 200

    # Simulate a fresh process restart: default_path is ws_a, but store remembers ws_b
    restarted = WorkspaceManager(
        store=WorkspaceStore(env.settings.workspaces_json),
        default_path=env.ws_a,
        settings_obj=env.settings,
        session_factory=env.sf,
        switch_db_fn=env.switch_db,
    )
    restored_path = await restarted.restore_on_startup()
    assert restored_path == str(env.ws_b.resolve())
    assert env.settings.images_dir == env.ws_b.resolve() / "images"

    # Simulate an unmounted/missing saved workspace at startup -> falls back to default ws_a
    ghost = tmp_path / "unmounted_nas"
    env.store.upsert(str(ghost), name="NAS", set_active=True)
    restarted2 = WorkspaceManager(
        store=WorkspaceStore(env.settings.workspaces_json),
        default_path=env.ws_a,
        settings_obj=env.settings,
        session_factory=env.sf,
        switch_db_fn=env.switch_db,
    )
    fallback_path = await restarted2.restore_on_startup()
    assert fallback_path == str(env.ws_a.resolve())


async def test_workspace_switch_unexpected_error_returns_json_traceback(ws_env, monkeypatch):
    env = ws_env

    async def _boom(*args, **kwargs):
        raise RuntimeError("disk exploded")

    monkeypatch.setattr(env.manager, "_apply_db_and_paths", _boom)
    resp = await env.client.post(
        "/api/v1/workspaces/switch",
        json={"path": str(env.ws_b), "create_if_missing": True},
    )
    assert resp.status_code == 500
    body = resp.json()
    assert "RuntimeError: disk exploded" in body["detail"]
    assert "Traceback" in body["traceback"]
    assert "_boom" in body["traceback"]


async def test_workspace_special_chars_in_path(ws_env, tmp_path):
    env = ws_env
    tricky = tmp_path / "ws #1 (test? %20)"
    tricky.mkdir()

    resp = await env.client.post(
        "/api/v1/workspaces/switch",
        json={"path": str(tricky), "create_if_missing": True},
    )
    assert resp.status_code == 200
    assert (tricky / "gallery.db").is_file()
    assert env.manager.active_path == str(tricky.resolve())


def test_convert_wal_to_delete_rewrites_header_without_shm(tmp_path):
    import sqlite3

    db_path = tmp_path / "wal.db"
    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE t (x INTEGER)")
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()
    con.close()

    # Confirm header is in WAL mode (bytes 18..19 == 2, 2)
    hdr = db_path.read_bytes()[:20]
    assert (hdr[18], hdr[19]) == (2, 2)

    gallery_db._convert_wal_to_delete_sync(str(db_path))

    # Header is now legacy rollback mode (1, 1) and data is intact
    hdr_after = db_path.read_bytes()[:20]
    assert (hdr_after[18], hdr_after[19]) == (1, 1)
    con = sqlite3.connect(str(db_path))
    assert con.execute("SELECT x FROM t").fetchall() == [(1,)]
    con.close()
