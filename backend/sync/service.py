from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from typing import Callable

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend.domain import _init_counter
from backend.gallery.models import Gallery, ImageRecord
from backend.gallery.service import IMG2IMG_BOARD_NAME
from backend.sync.client import RemoteInstanceClient, SyncRemoteError, normalize_source_url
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
    validate_image_name,
    write_image_and_thumbnail,
)

logger = logging.getLogger(__name__)

_MAX_STORED_ERRORS = 100
_PROGRESS_THROTTLE_S = 0.25


class SyncConflictError(Exception):
    """Raised when a sync state transition is invalid for the current job state."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        thumb_size: tuple[int, int] = (256, 256),
        jpeg_quality: int = 95,
        max_concurrency: int = 4,
        http_client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ):
        self._session_factory = session_factory
        self._broadcaster = broadcaster
        self._source_store = SyncSourceStore(sources_path)
        self._images_dir = Path(images_dir)
        self._thumbnails_dir = Path(thumbnails_dir)
        self._thumb_size = thumb_size
        self._jpeg_quality = jpeg_quality
        self._max_concurrency = max(1, max_concurrency)
        self._http_client_factory = http_client_factory

        self._status = SyncJobStatus()
        self._task: asyncio.Task | None = None
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._stop_event = asyncio.Event()
        self._last_broadcast_ts = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def preview(self, source_url: str) -> SyncPreview:
        """Inspect Source B and compute an additive diff against Target A."""
        normalized = normalize_source_url(source_url)
        async with self._open_remote_client(normalized) as remote:
            remote_boards = _order_remote_boards(await remote.list_boards())
            remote_items_by_board: list[tuple[dict, list[dict]]] = []
            for board in remote_boards:
                board_id = str(board.get("board_id") or "")
                items = await remote.iter_board_images(board_id) if board_id else []
                remote_items_by_board.append((board, items))

        local_by_id, local_by_name, existing_names = await self._load_local_snapshot()

        board_previews: list[BoardPreview] = []
        new_boards = 0
        total_images = 0
        new_images = 0
        existing_images = 0

        for board, items in remote_items_by_board:
            remote_id = str(board.get("board_id") or "")
            remote_name = str(board.get("board_name") or "").strip() or "Unnamed"
            matched = local_by_id.get(remote_id) or local_by_name.get(remote_name)
            will_create = matched is None
            if will_create:
                new_boards += 1

            board_existing = sum(
                1 for item in items if item.get("image_name") in existing_names
            )
            board_total = len(items)
            board_new = board_total - board_existing

            total_images += board_total
            new_images += board_new
            existing_images += board_existing

            board_previews.append(
                BoardPreview(
                    remote_board_id=remote_id,
                    board_name=remote_name,
                    local_board_id=matched.board_id if matched else None,
                    will_create=will_create,
                    total_images=board_total,
                    new_images=board_new,
                    existing_images=board_existing,
                )
            )

        return SyncPreview(
            source_url=normalized,
            total_boards=len(board_previews),
            new_boards=new_boards,
            total_images=total_images,
            new_images=new_images,
            existing_images=existing_images,
            boards=board_previews,
        )

    async def start(
        self, source_url: str, board_ids: list[str] | None = None
    ) -> SyncJobStatus:
        """Start a background additive sync job from Source B."""
        normalized = normalize_source_url(source_url)
        if self._status.state in ("running", "paused"):
            raise SyncConflictError(
                f"Cannot start sync while current job is {self._status.state!r}."
            )

        self._stop_event.clear()
        self._resume_event.set()
        self._last_broadcast_ts = 0.0
        self._status = SyncJobStatus(
            state="running",
            source_url=normalized,
            started_at=_utc_now_iso(),
        )
        self._source_store.upsert(normalized)
        self._task = asyncio.create_task(self._run_sync(normalized, board_ids))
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

    def remove_source(self, url: str) -> bool:
        return self._source_store.remove(url)

    # ------------------------------------------------------------------
    # Private orchestration (step-down order)
    # ------------------------------------------------------------------

    async def _run_sync(
        self, source_url: str, board_ids: list[str] | None
    ) -> None:
        max_serial: list[int | None] = [None]
        any_changes = False
        fatal_error: str | None = None

        try:
            async with self._open_remote_client(source_url) as remote:
                board_plans = await self._fetch_board_plans(remote, board_ids)
                if not await self._wait_if_paused_or_stopped():
                    return

                self._status.total_boards = len(board_plans)
                self._status.total_images = sum(len(items) for _, items in board_plans)
                await self._broadcast_progress(force=True)

                existing_names = await self._load_existing_image_names()

                for remote_board, items in board_plans:
                    if not await self._wait_if_paused_or_stopped():
                        break
                    board_changed, completed = await self._sync_board(
                        remote, remote_board, items, existing_names, max_serial
                    )
                    if board_changed:
                        any_changes = True
                    if completed:
                        self._status.completed_boards += 1
                        await self._broadcast_progress(force=True)
        except SyncRemoteError as exc:
            fatal_error = str(exc)
            logger.error("Sync from %s failed: %s", source_url, exc)
        except asyncio.CancelledError:
            self._stop_event.set()
            raise
        except Exception as exc:
            fatal_error = str(exc)
            logger.exception("Unexpected error during sync from %s", source_url)
        finally:
            if max_serial[0] is not None:
                _init_counter(max_serial[0])

            self._status.current_board = None
            self._status.finished_at = _utc_now_iso()

            if fatal_error is not None:
                self._status.state = "failed"
                self._status.error = fatal_error
            elif self._stop_event.is_set():
                self._status.state = "stopped"
            else:
                self._status.state = "completed"
                self._source_store.upsert(
                    source_url, last_synced_at=self._status.finished_at
                )

            await self._broadcast_progress(force=True)
            if self._status.state == "completed" or (
                self._status.state == "stopped" and any_changes
            ):
                await self._broadcaster.broadcast_event(
                    "sync_completed", self._status.to_dict()
                )

    async def _fetch_board_plans(
        self, remote: RemoteInstanceClient, board_ids: list[str] | None
    ) -> list[tuple[dict, list[dict]]]:
        remote_boards = await remote.list_boards()
        if board_ids is not None:
            selected_set = set(board_ids)
            remote_boards = [
                b for b in remote_boards if b.get("board_id") in selected_set
            ]
        ordered_boards = _order_remote_boards(remote_boards)

        plans: list[tuple[dict, list[dict]]] = []
        for board in ordered_boards:
            if not await self._wait_if_paused_or_stopped():
                break
            board_id = str(board.get("board_id") or "")
            items = await remote.iter_board_images(board_id) if board_id else []
            plans.append((board, items))
        return plans

    async def _sync_board(
        self,
        remote: RemoteInstanceClient,
        remote_board: dict,
        items: list[dict],
        existing_names: set[str],
        max_serial: list[int | None],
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
        for item in items:
            image_name = item.get("image_name")
            if image_name in existing_names:
                self._status.skipped_images += 1
            else:
                missing_items.append(item)

        if not missing_items:
            await self._broadcast_progress()
            return any_changes, True

        item_iter = iter(missing_items)
        copied_in_board = [False]

        async def _worker() -> None:
            while True:
                if not await self._wait_if_paused_or_stopped():
                    return
                try:
                    remote_item = next(item_iter)
                except StopIteration:
                    return
                copied = await self._sync_one_image(
                    remote, gallery.id, board_name, remote_item, existing_names, max_serial
                )
                if copied:
                    copied_in_board[0] = True

        worker_count = min(self._max_concurrency, len(missing_items))
        await asyncio.gather(*(_worker() for _ in range(worker_count)))

        if copied_in_board[0]:
            any_changes = True
        return any_changes, not self._stop_event.is_set()

    async def _sync_one_image(
        self,
        remote: RemoteInstanceClient,
        gallery_id: int,
        board_name: str,
        remote_item: dict,
        existing_names: set[str],
        max_serial: list[int | None],
    ) -> bool:
        """Download, write atomically, and insert a single image. Returns True if copied."""
        image_name = str(remote_item.get("image_name") or "")
        try:
            validate_image_name(image_name, self._images_dir)
        except ValueError as exc:
            self._record_image_error(image_name, board_name, str(exc))
            await self._broadcast_progress()
            return False

        try:
            data = await remote.download_image(image_name)
        except SyncRemoteError as exc:
            self._record_image_error(image_name, board_name, str(exc))
            await self._broadcast_progress()
            return False

        try:
            await asyncio.to_thread(
                write_image_and_thumbnail,
                image_name,
                data,
                self._images_dir,
                self._thumbnails_dir,
                self._thumb_size,
                self._jpeg_quality,
            )
        except Exception as exc:
            self._record_image_error(image_name, board_name, f"Disk write failed: {exc}")
            await self._broadcast_progress()
            return False

        try:
            async with self._session_factory() as session:
                inserted = await import_image_record(session, gallery_id, remote_item)
                await session.commit()
        except IntegrityError:
            existing_names.add(image_name)
            self._status.skipped_images += 1
            await self._broadcast_progress()
            return False
        except Exception as exc:
            self._remove_written_files(image_name)
            self._record_image_error(image_name, board_name, f"DB insert failed: {exc}")
            await self._broadcast_progress()
            return False

        existing_names.add(image_name)
        if not inserted:
            self._status.skipped_images += 1
            await self._broadcast_progress()
            return False

        self._status.copied_images += 1
        self._status.bytes_transferred += len(data)
        serial = remote_item.get("request_serial_number")
        if serial is None:
            serial = remote_item.get("gen_seq")
        if serial is not None:
            serial_int = int(serial)
            if max_serial[0] is None or serial_int > max_serial[0]:
                max_serial[0] = serial_int

        await self._broadcast_progress()
        return True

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

    async def _load_existing_image_names(self) -> set[str]:
        async with self._session_factory() as session:
            res = await session.execute(select(ImageRecord.image_name))
            return {row[0] for row in res.all()}

    async def _load_local_snapshot(
        self,
    ) -> tuple[dict[str, Gallery], dict[str, Gallery], set[str]]:
        async with self._session_factory() as session:
            galleries_res = await session.execute(
                select(Gallery).order_by(Gallery.created_at)
            )
            galleries = list(galleries_res.scalars().all())
            names_res = await session.execute(select(ImageRecord.image_name))
            existing_names = {row[0] for row in names_res.all()}

        by_id: dict[str, Gallery] = {}
        by_name: dict[str, Gallery] = {}
        for g in galleries:
            by_id[g.board_id] = g
            by_name.setdefault(g.name, g)
        return by_id, by_name, existing_names

    @asynccontextmanager
    async def _open_remote_client(self, source_url: str):
        if self._http_client_factory is not None:
            async with self._http_client_factory() as http_client:
                yield RemoteInstanceClient(source_url, client=http_client)
        else:
            async with RemoteInstanceClient(source_url) as remote:
                yield remote
