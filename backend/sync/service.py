from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Callable

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend.domain import _init_counter
from backend.gallery.models import Gallery, ImageRecord
from backend.gallery.service import IMG2IMG_BOARD_NAME
from backend.sync.client import RemoteInstanceClient, SyncRemoteError, normalize_source_url
from backend.sync.folder import (
    FolderImageEntry,
    FolderMatchResult,
    FolderScanCancelled,
    FolderSyncClient,
    match_folder_pattern,
    normalize_folder_path,
    normalize_folder_source,
)
from backend.sync.models import (
    BoardPreview,
    SyncErrorEntry,
    SyncJobStatus,
    SyncPreview,
    SyncSource,
)
from backend.sync.storage import (
    SyncSourceStore,
    import_image_record,
    parse_remote_datetime,
    resolve_or_create_gallery,
    star_existing_images,
    validate_image_name,
    write_image_and_thumbnail,
)

logger = logging.getLogger(__name__)

_MAX_STORED_ERRORS = 100
_PROGRESS_THROTTLE_S = 0.25
_SCAN_CACHE_TTL_S = 60.0
_DB_COMMIT_BATCH_SIZE = 64


class SyncConflictError(Exception):
    """Raised when a sync state transition is invalid for the current job state."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_source(source_url: str, source_type: str) -> str:
    if source_type == "folder":
        return normalize_folder_source(source_url, require_exists=True)
    if source_type == "url":
        return normalize_source_url(source_url)
    raise ValueError(f"Unsupported source_type {source_type!r}: expected 'url' or 'folder'.")


def _normalize_folder_paths(folder_paths: list[str] | None) -> list[str] | None:
    if folder_paths is None:
        return None
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in folder_paths:
        p = normalize_folder_path(raw, require_exists=True)
        if p not in seen:
            seen.add(p)
            normalized.append(p)
    return normalized


def _board_selection_id(board: dict) -> str:
    return str(
        board.get("board_id")
        or board.get("selection_id")
        or board.get("board_name")
        or ""
    )


def _sum_remote_board_images(boards: list[dict]) -> int:
    """Return total image count across boards when every board reports an integer image_count."""
    if not boards:
        return 0
    total = 0
    for board in boards:
        count = board.get("image_count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return 0
        total += count
    return total


def _order_remote_boards(boards: list[dict]) -> list[dict]:
    """Place IMG2IMG_BOARD_NAME first, followed by remaining boards by created_at asc."""
    def _sort_key(board: dict):
        is_img2img = board.get("board_name") == IMG2IMG_BOARD_NAME
        created = parse_remote_datetime(board.get("created_at"))
        return (0 if is_img2img else 1, created, str(board.get("board_id") or ""))

    return sorted(boards, key=_sort_key)


class SyncService:
    """Orchestrates additive instance-to-instance gallery & image sync."""

    def __init__(
        self,
        *,
        session_factory,
        broadcaster,
        sources_path: Path,
        images_dir: Path,
        thumbnails_dir: Path,
        images_dir_getter: Callable[[], Path] | None = None,
        thumbnails_dir_getter: Callable[[], Path] | None = None,
        thumb_size: tuple[int, int] = (256, 256),
        jpeg_quality: int = 95,
        max_concurrency: int = 4,
        http_client_factory: Callable[[], httpx.AsyncClient] | None = None,
        model_registry=None,
    ):
        self._session_factory = session_factory
        self._broadcaster = broadcaster
        self._source_store = SyncSourceStore(sources_path)
        _default_images_dir = Path(images_dir)
        _default_thumbnails_dir = Path(thumbnails_dir)
        self._images_dir_getter = images_dir_getter or (lambda: _default_images_dir)
        self._thumbnails_dir_getter = thumbnails_dir_getter or (lambda: _default_thumbnails_dir)
        self._thumb_size = thumb_size
        self._jpeg_quality = jpeg_quality
        self._max_concurrency = max(1, max_concurrency)
        self._http_client_factory = http_client_factory
        self._model_registry = model_registry

        self._status = SyncJobStatus()
        self._task: asyncio.Task | None = None
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._stop_event = asyncio.Event()
        self._stop_thread_event = threading.Event()
        self._last_broadcast_ts = 0.0
        self._folder_scan_cache: tuple[tuple[str, tuple[str, ...]], float, dict[str, list[FolderImageEntry]]] | None = None

    @property
    def _images_dir(self) -> Path:
        return Path(self._images_dir_getter())

    @property
    def _thumbnails_dir(self) -> Path:
        return Path(self._thumbnails_dir_getter())

    def invalidate_scan_cache(self) -> None:
        self._folder_scan_cache = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def match_folders(self, pattern: str) -> FolderMatchResult:
        """Resolve a literal folder path or regex pattern to matching directories."""
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(match_folder_pattern, pattern),
                timeout=30.0,
            )
        except asyncio.TimeoutError as exc:
            raise SyncRemoteError(
                "Timed out matching folders after 30s (network drive may be unresponsive)."
            ) from exc

    async def preview(
        self,
        source_url: str,
        *,
        source_type: str = "url",
        folder_paths: list[str] | None = None,
    ) -> SyncPreview:
        """Inspect a remote instance or local folder and compute an additive diff."""
        normalized = _normalize_source(source_url, source_type)
        norm_folders = _normalize_folder_paths(folder_paths) if source_type == "folder" else None
        last_scan_broadcast = [0.0]

        async def _on_preview_scan(dirs: int, imgs: int, current_dir: str) -> None:
            now = time.monotonic()
            if (now - last_scan_broadcast[0]) < _PROGRESS_THROTTLE_S:
                return
            last_scan_broadcast[0] = now
            await self._broadcaster.broadcast_event(
                "sync_scan_progress",
                {
                    "source_url": normalized,
                    "source_type": source_type,
                    "scanned_dirs": dirs,
                    "scanned_images": imgs,
                    "current_dir": current_dir,
                },
            )

        async with self._open_source_client(
            normalized,
            source_type,
            folder_paths=norm_folders,
            on_scan_progress=_on_preview_scan if source_type == "folder" else None,
        ) as source:
            remote_items_by_board = await self._fetch_preview_items(
                source, normalized, source_type
            )
            if isinstance(source, FolderSyncClient) and source.scanned_galleries is not None:
                cache_key = (normalized, tuple(norm_folders or ()))
                self._folder_scan_cache = (
                    cache_key,
                    time.monotonic(),
                    source.scanned_galleries,
                )

        local_by_id, local_by_name, existing_starred = await self._load_local_snapshot()

        board_previews: list[BoardPreview] = []
        new_boards = 0
        total_images = 0
        new_images = 0
        existing_images = 0
        star_updates = 0

        for board, items in remote_items_by_board:
            remote_id = str(board.get("board_id") or "")
            selection_id = _board_selection_id(board)
            remote_name = str(board.get("board_name") or "").strip() or "Unnamed"
            matched = (local_by_id.get(remote_id) if remote_id else None) or local_by_name.get(remote_name)
            will_create = matched is None
            if will_create:
                new_boards += 1

            board_existing = 0
            board_star_updates = 0
            for item in items:
                name = item.get("image_name")
                if name in existing_starred:
                    board_existing += 1
                    if (
                        source_type == "url"
                        and bool(item.get("starred"))
                        and not existing_starred[name]
                    ):
                        board_star_updates += 1
            board_total = len(items)
            board_new = board_total - board_existing

            total_images += board_total
            new_images += board_new
            existing_images += board_existing
            star_updates += board_star_updates

            board_previews.append(
                BoardPreview(
                    remote_board_id=selection_id,
                    board_name=remote_name,
                    local_board_id=matched.board_id if matched else None,
                    will_create=will_create,
                    total_images=board_total,
                    new_images=board_new,
                    existing_images=board_existing,
                    star_updates=board_star_updates,
                )
            )

        return SyncPreview(
            source_url=normalized,
            source_type=source_type,
            total_boards=len(board_previews),
            new_boards=new_boards,
            total_images=total_images,
            new_images=new_images,
            existing_images=existing_images,
            star_updates=star_updates,
            boards=board_previews,
        )

    async def _fetch_preview_items(
        self,
        source: RemoteInstanceClient | FolderSyncClient,
        normalized_url: str,
        source_type: str,
    ) -> list[tuple[dict, list[dict]]]:
        """List boards and fetch their items, emitting check progress for URL sources."""
        if source_type != "url":
            remote_boards = _order_remote_boards(await source.list_boards())
            result: list[tuple[dict, list[dict]]] = []
            for board in remote_boards:
                selection_id = _board_selection_id(board)
                items = await source.iter_board_images(selection_id) if selection_id else []
                result.append((board, items))
            return result

        last_emit = [0.0]

        async def _emit(
            *,
            phase: str,
            total_boards: int = 0,
            completed_boards: int = 0,
            current_board: str | None = None,
            checked_images: int = 0,
            total_images: int = 0,
            force: bool = False,
        ) -> None:
            now = time.monotonic()
            if not force and (now - last_emit[0]) < _PROGRESS_THROTTLE_S:
                return
            last_emit[0] = now
            await self._broadcaster.broadcast_event(
                "sync_check_progress",
                {
                    "source_url": normalized_url,
                    "source_type": "url",
                    "phase": phase,
                    "total_boards": total_boards,
                    "completed_boards": completed_boards,
                    "current_board": current_board,
                    "checked_images": checked_images,
                    "total_images": total_images,
                },
            )

        await _emit(phase="listing_boards", force=True)
        remote_boards = _order_remote_boards(await source.list_boards())
        total_boards = len(remote_boards)
        total_images = _sum_remote_board_images(remote_boards)
        first_name = (
            str(remote_boards[0].get("board_name") or "").strip() or "Unnamed"
            if remote_boards
            else None
        )
        await _emit(
            phase="checking_boards",
            total_boards=total_boards,
            completed_boards=0,
            current_board=first_name,
            checked_images=0,
            total_images=total_images,
            force=True,
        )

        remote_items_by_board: list[tuple[dict, list[dict]]] = []
        completed_boards = 0
        checked_images = 0

        for board in remote_boards:
            board_name = str(board.get("board_name") or "").strip() or "Unnamed"
            selection_id = _board_selection_id(board)
            base_images = checked_images

            async def _on_page(
                fetched_in_board: int,
                _board_total: int,
                *,
                _board_name: str = board_name,
                _base: int = base_images,
                _done: int = completed_boards,
            ) -> None:
                current_checked = _base + fetched_in_board
                await _emit(
                    phase="checking_boards",
                    total_boards=total_boards,
                    completed_boards=_done,
                    current_board=_board_name,
                    checked_images=current_checked,
                    total_images=max(total_images, current_checked) if total_images > 0 else 0,
                )

            if selection_id and isinstance(source, RemoteInstanceClient):
                items = await source.iter_board_images(selection_id, on_page=_on_page)
            elif selection_id:
                items = await source.iter_board_images(selection_id)
            else:
                items = []

            remote_items_by_board.append((board, items))
            completed_boards += 1
            checked_images += len(items)
            effective_total = max(total_images, checked_images) if total_images > 0 else 0
            await _emit(
                phase="checking_boards",
                total_boards=total_boards,
                completed_boards=completed_boards,
                current_board=board_name,
                checked_images=checked_images,
                total_images=effective_total,
                force=(completed_boards == total_boards),
            )

        await _emit(
            phase="comparing",
            total_boards=total_boards,
            completed_boards=total_boards,
            current_board=None,
            checked_images=checked_images,
            total_images=max(total_images, checked_images),
            force=True,
        )
        return remote_items_by_board

    async def start(
        self,
        source_url: str,
        board_ids: list[str] | None = None,
        *,
        source_type: str = "url",
        folder_paths: list[str] | None = None,
        sync_starred: bool = True,
    ) -> SyncJobStatus:
        """Start a background additive sync/import job."""
        normalized = _normalize_source(source_url, source_type)
        norm_folders = _normalize_folder_paths(folder_paths) if source_type == "folder" else None
        if self._status.state in ("running", "paused"):
            raise SyncConflictError(
                f"Cannot start sync while current job is {self._status.state!r}."
            )

        self._stop_event.clear()
        self._stop_thread_event.clear()
        self._resume_event.set()
        self._last_broadcast_ts = 0.0
        now_iso = _utc_now_iso()
        self._status = SyncJobStatus(
            state="running",
            phase="scanning",
            source_url=normalized,
            source_type=source_type,
            started_at=now_iso,
            last_activity_at=now_iso,
        )
        self._source_store.upsert(normalized, source_type=source_type)
        self._task = asyncio.create_task(
            self._run_sync(
                normalized,
                board_ids,
                source_type=source_type,
                folder_paths=norm_folders,
                sync_starred=sync_starred,
            )
        )
        return self.status()

    async def pause(self) -> SyncJobStatus:
        """Pause a running sync job after in-flight downloads finish."""
        if self._status.state != "running":
            raise SyncConflictError(
                f"Cannot pause sync in state {self._status.state!r}."
            )
        self._resume_event.clear()
        self._status.state = "paused"
        await self._broadcast_progress(force=True)
        return self.status()

    async def resume(self) -> SyncJobStatus:
        """Resume a paused sync job from its exact next image."""
        if self._status.state != "paused":
            raise SyncConflictError(
                f"Cannot resume sync in state {self._status.state!r}."
            )
        self._status.state = "running"
        self._resume_event.set()
        await self._broadcast_progress(force=True)
        return self.status()

    async def stop(self) -> SyncJobStatus:
        """Stop a running or paused sync job cleanly."""
        if self._status.state not in ("running", "paused"):
            raise SyncConflictError(
                f"Cannot stop sync in state {self._status.state!r}."
            )
        self._stop_event.set()
        self._stop_thread_event.set()
        self._resume_event.set()
        task = self._task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=30.0)
            except asyncio.TimeoutError:
                logger.warning("Timed out waiting for sync task to stop.")
            except asyncio.CancelledError:
                pass
        return self.status()

    async def shutdown(self) -> None:
        """Cancel any active sync job during application shutdown."""
        if self._status.state in ("running", "paused"):
            self._stop_event.set()
            self._stop_thread_event.set()
            self._resume_event.set()
        task = self._task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(task, timeout=15.0)
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            except asyncio.CancelledError:
                pass

    def status(self) -> SyncJobStatus:
        """Return a shallow snapshot copy of the current sync job status."""
        return replace(self._status, errors=list(self._status.errors))

    def list_sources(self) -> list[SyncSource]:
        return self._source_store.list()

    def remove_source(self, url: str, source_type: str | None = None) -> bool:
        return self._source_store.remove(url, source_type=source_type)

    # ------------------------------------------------------------------
    # Private orchestration (step-down order)
    # ------------------------------------------------------------------

    async def _run_sync(
        self,
        source_url: str,
        board_ids: list[str] | None,
        *,
        source_type: str = "url",
        folder_paths: list[str] | None = None,
        sync_starred: bool = True,
    ) -> None:
        max_serial: list[int | None] = [None]
        any_changes = False
        fatal_error: str | None = None

        async def _on_sync_scan(dirs: int, imgs: int, current_dir: str) -> None:
            self._status.scanned_dirs = dirs
            self._status.scanned_images = imgs
            self._status.current_file = current_dir
            self._status.last_activity_at = _utc_now_iso()
            await self._broadcast_progress()

        pre_scanned = (
            self._consume_cached_folder_scan(source_url, folder_paths)
            if source_type == "folder"
            else None
        )

        try:
            await self._broadcast_progress(force=True)
            async with self._open_source_client(
                source_url,
                source_type,
                folder_paths=folder_paths,
                pre_scanned=pre_scanned,
                on_scan_progress=_on_sync_scan if source_type == "folder" else None,
                stop_event=self._stop_thread_event,
            ) as source:
                board_plans = await self._fetch_board_plans(source, board_ids)
                if not await self._wait_if_paused_or_stopped():
                    return

                self._status.phase = "syncing"
                self._status.current_file = None
                self._status.total_boards = len(board_plans)
                self._status.total_images = sum(len(items) for _, items in board_plans)
                self._status.last_activity_at = _utc_now_iso()
                await self._broadcast_progress(force=True)

                existing_starred = await self._load_existing_image_states()

                for remote_board, items in board_plans:
                    if not await self._wait_if_paused_or_stopped():
                        break
                    board_changed, completed = await self._sync_board(
                        source,
                        remote_board,
                        items,
                        existing_starred,
                        max_serial,
                        source_type=source_type,
                        sync_starred=sync_starred,
                    )
                    if board_changed:
                        any_changes = True
                    if completed:
                        self._status.completed_boards += 1
                        self._status.last_activity_at = _utc_now_iso()
                        await self._broadcast_progress(force=True)
        except FolderScanCancelled:
            self._stop_event.set()
        except SyncRemoteError as exc:
            fatal_error = str(exc)
            logger.error("Sync from %s failed: %s", source_url, exc)
        except asyncio.CancelledError:
            self._stop_event.set()
            self._stop_thread_event.set()
            raise
        except Exception as exc:
            fatal_error = str(exc)
            logger.exception("Unexpected error during sync from %s", source_url)
        finally:
            if max_serial[0] is not None:
                _init_counter(max_serial[0])

            now_iso = _utc_now_iso()
            self._status.current_board = None
            self._status.current_file = None
            self._status.phase = "done"
            self._status.finished_at = now_iso
            self._status.last_activity_at = now_iso

            if fatal_error is not None:
                self._status.state = "failed"
                self._status.error = fatal_error
            elif self._stop_event.is_set():
                self._status.state = "stopped"
            else:
                self._status.state = "completed"
                self._source_store.upsert(
                    source_url,
                    last_synced_at=self._status.finished_at,
                    source_type=source_type,
                )

            await self._broadcast_progress(force=True)
            if self._status.state == "completed" or (
                self._status.state == "stopped" and any_changes
            ):
                await self._broadcaster.broadcast_event(
                    "sync_completed", self._status.to_dict()
                )

    async def _fetch_board_plans(
        self, remote: RemoteInstanceClient | FolderSyncClient, board_ids: list[str] | None
    ) -> list[tuple[dict, list[dict]]]:
        remote_boards = await remote.list_boards()
        if board_ids is not None:
            selected_set = set(board_ids)
            remote_boards = [
                b for b in remote_boards if _board_selection_id(b) in selected_set
            ]
        ordered_boards = _order_remote_boards(remote_boards)

        plans: list[tuple[dict, list[dict]]] = []
        for board in ordered_boards:
            if not await self._wait_if_paused_or_stopped():
                break
            selection_id = _board_selection_id(board)
            items = await remote.iter_board_images(selection_id) if selection_id else []
            plans.append((board, items))
        return plans

    async def _sync_board(
        self,
        remote: RemoteInstanceClient | FolderSyncClient,
        remote_board: dict,
        items: list[dict],
        existing_starred: dict[str, bool],
        max_serial: list[int | None],
        *,
        source_type: str = "url",
        sync_starred: bool = True,
    ) -> tuple[bool, bool]:
        """Sync one remote board. Returns ``(any_changes, board_completed)``."""
        board_name = str(remote_board.get("board_name") or "").strip() or "Unnamed"
        self._status.current_board = board_name
        await self._broadcast_progress(force=True)

        async with self._session_factory() as session:
            gallery, created = await resolve_or_create_gallery(session, remote_board)
            await session.commit()

        any_changes = created
        if created:
            await self._broadcaster.broadcast_event(
                "board_created",
                {
                    "board_id": gallery.board_id,
                    "board_name": gallery.name,
                    "created_at": (
                        gallery.created_at.strftime("%Y-%m-%d %H:%M:%S.%f")
                        if gallery.created_at
                        else None
                    ),
                },
            )

        missing_items: list[dict] = []
        to_star: list[str] = []
        for item in items:
            image_name = item.get("image_name")
            if image_name in existing_starred:
                if (
                    sync_starred
                    and source_type == "url"
                    and bool(item.get("starred"))
                    and not existing_starred[image_name]
                ):
                    to_star.append(image_name)
                else:
                    self._status.skipped_images += 1
            else:
                missing_items.append(item)

        if to_star:
            async with self._session_factory() as session:
                updated = await star_existing_images(session, to_star)
                await session.commit()
            for name in to_star:
                existing_starred[name] = True
            self._status.starred_images += updated
            self._status.skipped_images += len(to_star) - updated
            if updated > 0:
                any_changes = True
                self._status.last_activity_at = _utc_now_iso()

        if not missing_items:
            await self._broadcast_progress()
            return any_changes, True

        # Ensure target directories exist once per board instead of per image (avoids SMB stat RPCs).
        await asyncio.to_thread(self._images_dir.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(self._thumbnails_dir.mkdir, parents=True, exist_ok=True)

        item_iter = iter(missing_items)
        copied_in_board = [False]
        pending_db: list[tuple[str, dict, int]] = []
        db_lock = asyncio.Lock()

        async def _flush_pending_db() -> None:
            async with db_lock:
                if not pending_db:
                    return
                batch = list(pending_db)
                pending_db.clear()
                flushed = await self._commit_image_batch(
                    gallery.id, board_name, batch, existing_starred, max_serial
                )
                if flushed:
                    copied_in_board[0] = True

        async def _worker() -> None:
            while True:
                if not await self._wait_if_paused_or_stopped():
                    return
                try:
                    remote_item = next(item_iter)
                except StopIteration:
                    return
                prepared = await self._prepare_one_image(
                    remote, board_name, remote_item
                )
                if prepared is None:
                    continue
                should_flush = False
                async with db_lock:
                    pending_db.append(prepared)
                    if len(pending_db) >= _DB_COMMIT_BATCH_SIZE or not self._resume_event.is_set():
                        should_flush = True
                if should_flush:
                    await _flush_pending_db()

        worker_count = min(self._max_concurrency, len(missing_items))
        try:
            await asyncio.gather(*(_worker() for _ in range(worker_count)))
        finally:
            await _flush_pending_db()

        if copied_in_board[0]:
            any_changes = True
        return any_changes, not self._stop_event.is_set()

    async def _prepare_one_image(
        self,
        remote: RemoteInstanceClient | FolderSyncClient,
        board_name: str,
        remote_item: dict,
    ) -> tuple[str, dict, int] | None:
        """Read/download one image and write its full + thumbnail files to disk."""
        image_name = str(remote_item.get("image_name") or "")
        self._status.current_file = image_name
        self._status.last_activity_at = _utc_now_iso()
        await self._broadcast_progress()

        try:
            validate_image_name(image_name)
        except ValueError as exc:
            self._record_image_error(image_name, board_name, str(exc))
            await self._broadcast_progress()
            return None

        try:
            metadata = await remote.load_image_metadata(remote_item)
        except FolderScanCancelled:
            self._stop_event.set()
            return None
        except (SyncRemoteError, ValueError) as exc:
            self._record_image_error(image_name, board_name, str(exc))
            await self._broadcast_progress()
            return None

        try:
            data = await remote.download_image(image_name)
        except FolderScanCancelled:
            self._stop_event.set()
            return None
        except SyncRemoteError as exc:
            self._record_image_error(image_name, board_name, str(exc))
            await self._broadcast_progress()
            return None

        try:
            await asyncio.to_thread(
                write_image_and_thumbnail,
                image_name,
                data,
                self._images_dir,
                self._thumbnails_dir,
                self._thumb_size,
                self._jpeg_quality,
                ensure_dirs=False,
            )
        except Exception as exc:
            self._record_image_error(image_name, board_name, f"Disk write failed: {exc}")
            await self._broadcast_progress()
            return None

        return (image_name, metadata, len(data))

    async def _commit_image_batch(
        self,
        gallery_id: int,
        board_name: str,
        batch: list[tuple[str, dict, int]],
        existing_starred: dict[str, bool],
        max_serial: list[int | None],
    ) -> bool:
        """Insert a batch of already-written images in one SQLite transaction.

        Falls back to per-item transactions if the batch hits an error so one
        bad or duplicate row never drops the rest of the batch.
        """
        any_copied = False
        try:
            inserted_flags: list[bool] = []
            async with self._session_factory() as session:
                for _image_name, metadata, _size in batch:
                    inserted_flags.append(
                        await import_image_record(
                            session, gallery_id, metadata, model_registry=self._model_registry
                        )
                    )
                await session.commit()
        except Exception:
            for image_name, metadata, size in batch:
                if await self._commit_one_image_fallback(
                    gallery_id, board_name, image_name, metadata, size, existing_starred, max_serial
                ):
                    any_copied = True
            await self._broadcast_progress()
            return any_copied

        for (image_name, metadata, size), inserted in zip(batch, inserted_flags):
            existing_starred[image_name] = bool(metadata.get("starred", False))
            if not inserted:
                self._status.skipped_images += 1
                continue
            self._record_copied_image(metadata, size, max_serial)
            any_copied = True

        await self._broadcast_progress()
        return any_copied

    async def _commit_one_image_fallback(
        self,
        gallery_id: int,
        board_name: str,
        image_name: str,
        metadata: dict,
        size: int,
        existing_starred: dict[str, bool],
        max_serial: list[int | None],
    ) -> bool:
        try:
            async with self._session_factory() as session:
                inserted = await import_image_record(
                    session, gallery_id, metadata, model_registry=self._model_registry
                )
                await session.commit()
        except IntegrityError:
            existing_starred[image_name] = bool(metadata.get("starred", False))
            self._status.skipped_images += 1
            return False
        except Exception as exc:
            self._remove_written_files(image_name)
            self._record_image_error(image_name, board_name, f"DB insert failed: {exc}")
            return False

        existing_starred[image_name] = bool(metadata.get("starred", False))
        if not inserted:
            self._status.skipped_images += 1
            return False

        self._record_copied_image(metadata, size, max_serial)
        return True

    def _record_copied_image(
        self, metadata: dict, size: int, max_serial: list[int | None]
    ) -> None:
        self._status.copied_images += 1
        self._status.bytes_transferred += size
        self._status.last_activity_at = _utc_now_iso()
        serial = metadata.get("request_serial_number")
        if serial is None:
            serial = metadata.get("gen_seq")
        if serial is not None:
            serial_int = int(serial)
            if max_serial[0] is None or serial_int > max_serial[0]:
                max_serial[0] = serial_int

    async def _wait_if_paused_or_stopped(self) -> bool:
        """Return False if stopped, otherwise wait until resumed and return True."""
        if self._stop_event.is_set():
            return False
        if not self._resume_event.is_set():
            await self._resume_event.wait()
        return not self._stop_event.is_set()

    def _record_image_error(self, image_name: str, board_name: str, message: str) -> None:
        self._status.failed_images += 1
        if len(self._status.errors) < _MAX_STORED_ERRORS:
            self._status.errors.append(
                SyncErrorEntry(
                    image_name=image_name,
                    board_name=board_name,
                    error=message,
                )
            )
        logger.warning(
            "Sync error for image %r on board %r: %s", image_name, board_name, message
        )

    def _remove_written_files(self, image_name: str) -> None:
        for path in (self._images_dir / image_name, self._thumbnails_dir / image_name):
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass

    async def _broadcast_progress(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_broadcast_ts) < _PROGRESS_THROTTLE_S:
            return
        self._last_broadcast_ts = now
        await self._broadcaster.broadcast_event("sync_progress", self._status.to_dict())

    async def _load_existing_image_states(self) -> dict[str, bool]:
        async with self._session_factory() as session:
            res = await session.execute(select(ImageRecord.image_name, ImageRecord.starred))
            return {row[0]: bool(row[1]) for row in res.all()}

    async def _load_local_snapshot(
        self,
    ) -> tuple[dict[str, Gallery], dict[str, Gallery], dict[str, bool]]:
        async with self._session_factory() as session:
            galleries_res = await session.execute(
                select(Gallery).order_by(Gallery.created_at)
            )
            galleries = list(galleries_res.scalars().all())
            names_res = await session.execute(
                select(ImageRecord.image_name, ImageRecord.starred)
            )
            existing_starred = {row[0]: bool(row[1]) for row in names_res.all()}

        by_id: dict[str, Gallery] = {}
        by_name: dict[str, Gallery] = {}
        for g in galleries:
            by_id[g.board_id] = g
            by_name.setdefault(g.name, g)
        return by_id, by_name, existing_starred

    def _consume_cached_folder_scan(
        self, folder_path: str, folder_paths: list[str] | None = None
    ) -> dict[str, list[FolderImageEntry]] | None:
        cached = self._folder_scan_cache
        if cached is None:
            return None
        cached_key, cached_ts, galleries = cached
        expected_key = (folder_path, tuple(folder_paths or ()))
        if cached_key == expected_key and (time.monotonic() - cached_ts) <= _SCAN_CACHE_TTL_S:
            self._folder_scan_cache = None
            return galleries
        return None

    @asynccontextmanager
    async def _open_source_client(
        self,
        source_url: str,
        source_type: str = "url",
        *,
        folder_paths: list[str] | None = None,
        pre_scanned: dict[str, list[FolderImageEntry]] | None = None,
        on_scan_progress=None,
        stop_event: threading.Event | None = None,
    ):
        if source_type == "folder":
            async with FolderSyncClient(
                source_url,
                folder_paths=folder_paths,
                pre_scanned=pre_scanned,
                on_scan_progress=on_scan_progress,
                stop_event=stop_event,
            ) as folder_client:
                yield folder_client
        elif self._http_client_factory is not None:
            async with self._http_client_factory() as http_client:
                yield RemoteInstanceClient(source_url, client=http_client)
        else:
            async with RemoteInstanceClient(source_url) as remote:
                yield remote
