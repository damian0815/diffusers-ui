from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Awaitable, Callable

from sqlalchemy import func, select
from sqlalchemy.engine import URL

from backend.config import Settings, settings as default_settings
from backend.domain import _init_counter
from backend.gallery import db as gallery_db
from backend.gallery.models import ImageRecord
from backend.gallery.service import GalleryService
from backend.queue.listing import sort_queue
from backend.workspaces.store import (
    WorkspaceEntry,
    WorkspaceStore,
    default_workspace_name,
    normalize_workspace_path,
)

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_S = 3.0


class WorkspaceNeedsInitError(Exception):
    """Raised when switching to a folder that has no gallery.db and create_if_missing=False."""

    def __init__(self, path: str):
        super().__init__(
            f"Folder {path!r} does not contain a gallery.db yet. "
            "Pass create_if_missing=true to initialize a new workspace there."
        )
        self.path = path


class WorkspaceBusyError(Exception):
    """Raised when a workspace switch cannot proceed because work is in flight."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sqlite_url_for_dir(folder: Path) -> URL:
    db_path = (folder / "gallery.db").resolve()
    return URL.create("sqlite+aiosqlite", database=str(db_path))


def _probe_dir_sync(path_str: str) -> dict:
    p = Path(path_str)
    try:
        exists = p.exists() and p.is_dir()
    except OSError:
        exists = False
    if not exists:
        return {
            "exists": False,
            "db_exists": False,
            "images_dir_exists": False,
            "initialized": False,
        }
    try:
        db_exists = (p / "gallery.db").is_file()
        images_dir_exists = (p / "images").is_dir()
    except OSError:
        db_exists = False
        images_dir_exists = False
    return {
        "exists": True,
        "db_exists": db_exists,
        "images_dir_exists": images_dir_exists,
        "initialized": db_exists,
    }


async def _probe_dir(path_str: str) -> dict:
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_probe_dir_sync, path_str),
            timeout=_PROBE_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        return {
            "exists": False,
            "db_exists": False,
            "images_dir_exists": False,
            "initialized": False,
        }


class WorkspaceManager:
    """Coordinates hot-swapping the active gallery DB + images workspace."""

    def __init__(
        self,
        *,
        store: WorkspaceStore,
        default_path: Path | None = None,
        settings_obj: Settings = default_settings,
        queue_manager=None,
        queue_store=None,
        worker=None,
        sync_service=None,
        broadcaster=None,
        session_factory=None,
        switch_db_fn: Callable[[str], Awaitable[None]] | None = None,
    ):
        self._store = store
        self._settings = settings_obj
        self._queue_manager = queue_manager
        self._queue_store = queue_store
        self._worker = worker
        self._sync_service = sync_service
        self._broadcaster = broadcaster
        self._session_factory = session_factory or gallery_db.AsyncSessionLocal
        self._switch_db_fn = switch_db_fn or gallery_db.switch_database
        self._lock = asyncio.Lock()

        base = (default_path or Path.cwd()).resolve()
        self._active_path = str(base)

    @property
    def active_path(self) -> str:
        return self._active_path

    # ------------------------------------------------------------------
    # Startup restore
    # ------------------------------------------------------------------

    async def restore_on_startup(self) -> str:
        """Restore the last active workspace if available, else keep the default.

        Called at startup before ``init_db()`` so startup initialization runs
        against the remembered workspace. Never crashes if a previously used
        network-drive workspace is currently unmounted.
        """
        saved_active = self._store.get_active_path()
        if saved_active and saved_active != self._active_path:
            probe = await _probe_dir(saved_active)
            if probe["exists"] and probe["initialized"]:
                try:
                    await self._apply_db_and_paths(Path(saved_active))
                    self._active_path = saved_active
                    self._store.upsert(
                        saved_active, set_active=True, last_used_at=_utc_now_iso()
                    )
                    logger.info("Restored active workspace: %s", saved_active)
                    return self._active_path
                except Exception:
                    logger.exception(
                        "Failed to restore saved workspace %s — falling back to default %s",
                        saved_active,
                        self._active_path,
                    )
            else:
                logger.warning(
                    "Saved workspace %s is unavailable or uninitialized — using default %s",
                    saved_active,
                    self._active_path,
                )

        # Ensure the default workspace is recorded in the list (without clobbering
        # an unreachable saved active_path if the user wants it back once mounted).
        if self._store.get(self._active_path) is None:
            self._store.upsert(
                self._active_path,
                name="Default" if not self._store.list() else None,
                set_active=(saved_active is None),
                last_used_at=_utc_now_iso(),
            )
        elif saved_active == self._active_path:
            self._store.upsert(
                self._active_path, set_active=True, last_used_at=_utc_now_iso()
            )
        return self._active_path

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def list_workspaces(self) -> dict:
        """Return the active workspace path and all saved workspaces with live status."""
        entries = self._store.list()
        if not any(e.path == self._active_path for e in entries):
            entries.insert(
                0,
                WorkspaceEntry(
                    path=self._active_path,
                    name=default_workspace_name(self._active_path),
                    last_used_at=None,
                ),
            )

        probes = await asyncio.gather(*(_probe_dir(e.path) for e in entries))
        items = []
        active_entry: dict | None = None
        for entry, probe in zip(entries, probes):
            is_active = entry.path == self._active_path
            item = {
                **entry.to_dict(),
                **probe,
                "active": is_active,
            }
            items.append(item)
            if is_active:
                active_entry = item

        # Always show the active workspace first, then most recently used.
        items.sort(
            key=lambda w: (w["active"], w["last_used_at"] is not None, w["last_used_at"] or ""),
            reverse=True,
        )
        return {
            "active_path": self._active_path,
            "active_workspace": active_entry,
            "workspaces": items,
        }

    async def inspect(self, raw_path: str) -> dict:
        """Check whether *raw_path* exists and whether it is already initialized."""
        normalized = normalize_workspace_path(raw_path, require_exists=True)
        probe = await _probe_dir(normalized)
        existing = self._store.get(normalized)
        return {
            "path": normalized,
            "name": existing.name if existing else default_workspace_name(normalized),
            "active": normalized == self._active_path,
            **probe,
        }

    async def switch(
        self,
        raw_path: str,
        *,
        name: str | None = None,
        create_if_missing: bool = False,
    ) -> dict:
        """Hot-swap the active gallery DB + images folder to *raw_path*."""
        normalized = normalize_workspace_path(raw_path, require_exists=True)
        target_dir = Path(normalized)

        async with self._lock:
            if normalized == self._active_path:
                entry = self._store.upsert(
                    normalized,
                    name=name,
                    set_active=True,
                    last_used_at=_utc_now_iso(),
                )
                return {
                    "active_path": self._active_path,
                    "workspace": {
                        **entry.to_dict(),
                        **(await _probe_dir(normalized)),
                        "active": True,
                    },
                    "default_board_id": (
                        self._worker._default_board_id if self._worker is not None else None
                    ),
                    "changed": False,
                }

            probe = await _probe_dir(normalized)
            if not probe["initialized"] and not create_if_missing:
                raise WorkspaceNeedsInitError(normalized)

            self._assert_not_busy()

            was_paused = self._worker.is_paused if self._worker is not None else True
            if self._worker is not None and not was_paused:
                self._worker.pause()

            try:
                await self._apply_db_and_paths(target_dir)
                default_board_id = await self._initialize_workspace_state()
                self._active_path = normalized
                entry = self._store.upsert(
                    normalized,
                    name=name,
                    set_active=True,
                    last_used_at=_utc_now_iso(),
                )
            finally:
                if self._worker is not None and not was_paused:
                    self._worker.resume()

        if self._broadcaster is not None:
            await self._broadcaster.broadcast_event(
                "workspace_switched",
                {
                    "path": normalized,
                    "name": entry.name,
                    "default_board_id": default_board_id,
                },
            )

        logger.info("Switched active workspace to %s (%s)", entry.name, normalized)
        return {
            "active_path": self._active_path,
            "workspace": {
                **entry.to_dict(),
                **(await _probe_dir(normalized)),
                "active": True,
            },
            "default_board_id": default_board_id,
            "changed": True,
        }

    def rename(self, raw_path: str, new_name: str) -> WorkspaceEntry | None:
        return self._store.rename(raw_path, new_name)

    def remove(self, raw_path: str) -> bool:
        try:
            normalized = normalize_workspace_path(raw_path, require_exists=False)
        except ValueError:
            normalized = raw_path.strip()
        if normalized == self._active_path:
            raise WorkspaceBusyError("Cannot remove the currently active workspace.")
        return self._store.remove(normalized)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _assert_not_busy(self) -> None:
        if self._worker is not None and not self._worker.is_idle:
            raise WorkspaceBusyError(
                "Cannot switch workspace while an image generation is in progress."
            )
        if (
            self._sync_service is not None
            and self._sync_service.status().state in ("running", "paused")
        ):
            raise WorkspaceBusyError(
                "Cannot switch workspace while a sync or folder import job is active."
            )

    async def _apply_db_and_paths(self, target_dir: Path) -> None:
        new_db_url = _sqlite_url_for_dir(target_dir)
        await self._switch_db_fn(new_db_url)
        self._settings.db_url = str(new_db_url)
        self._settings.images_dir = target_dir / "images"
        self._settings.thumbnails_dir = target_dir / "images" / "thumbs"
        self._settings.images_dir.mkdir(parents=True, exist_ok=True)
        self._settings.thumbnails_dir.mkdir(parents=True, exist_ok=True)

    async def _initialize_workspace_state(self) -> str:
        default_board_id = await self._ensure_default_gallery()
        await self._ensure_img2img_board()
        if self._worker is not None:
            self._worker._default_board_id = default_board_id
            self._worker.load_batch_state()
        await self._reload_queue()
        await self._refresh_submission_serial()
        if self._sync_service is not None:
            self._sync_service.invalidate_scan_cache()
        return default_board_id

    async def _ensure_default_gallery(self) -> str:
        async with self._session_factory() as session:
            service = GalleryService(session)
            galleries = await service.list_galleries()
            if galleries:
                await session.commit()
                return galleries[0].board_id
            gallery = await service.create_gallery("Default")
            await session.commit()
            return gallery.board_id

    async def _ensure_img2img_board(self) -> str:
        async with self._session_factory() as session:
            service = GalleryService(session)
            board_id = await service._ensure_img2img_board_same_session()
            await session.commit()
            return board_id

    async def _reload_queue(self) -> None:
        if self._queue_manager is None:
            return
        async with self._queue_manager._lock:
            self._queue_manager._queue.clear()
            self._queue_manager._all_items.clear()
            self._queue_manager._new_item_event.clear()

        if self._queue_store is None:
            return

        await self._queue_store.reset_interrupted()
        items = await self._queue_store.load_all()
        if not items:
            return

        pending_items = [i for i in items if i.status.value == "pending"]
        async with self._queue_manager._lock:
            for item in sort_queue(pending_items):
                self._queue_manager._queue.append(item)
            for item in items:
                self._queue_manager._all_items[item.item_id] = item
        _init_counter(max(i.item_id for i in items))
        if pending_items:
            self._queue_manager._new_item_event.set()

    async def _refresh_submission_serial(self) -> None:
        async with self._session_factory() as session:
            result = await session.execute(
                select(func.max(ImageRecord.request_serial_number))
            )
            max_serial = result.scalar()
            if max_serial is not None:
                _init_counter(int(max_serial))
