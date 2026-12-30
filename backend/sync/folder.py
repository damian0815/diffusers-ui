from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time
from typing import Awaitable, Callable

from backend.sync.client import SyncRemoteError

_SUPPORTED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
_DEFAULT_RETRY_DELAYS_S = (0.5, 1.5)
_DEFAULT_DIR_TIMEOUT_S = 30.0
_DEFAULT_READ_TIMEOUT_S = 60.0
_READ_CHUNK_BYTES = 262_144  # 256 KiB chunks for cooperative cancellation

_NON_RETRYABLE_OS_ERRORS = (
    FileNotFoundError,
    PermissionError,
    IsADirectoryError,
    NotADirectoryError,
)

ScanProgressCallback = Callable[[int, int, str], Awaitable[None] | None]


class FolderScanCancelled(Exception):
    """Raised internally when a folder scan or read is aborted via stop_event."""


@dataclass(frozen=True)
class FolderImageEntry:
    image_name: str
    image_path: Path
    json_path: Path
    model_friendly_name: str


def normalize_folder_path(raw: str, *, require_exists: bool = True) -> str:
    """Validate and normalize a local import folder path.

    Expands ``~`` and resolves to an absolute path. When ``require_exists`` is
    True, verifies the path exists and is a directory.
    """
    if not isinstance(raw, str):
        raise ValueError("Folder path must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Folder path must not be empty.")

    path = Path(cleaned).expanduser().resolve()
    if require_exists:
        if not path.exists():
            raise ValueError(f"Folder does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Path is not a directory: {path}")
    return str(path)


def scan_import_folder(root: Path) -> dict[str, list[FolderImageEntry]]:
    """Synchronously scan ``<root>/<model friendly name>/<gallery>/<image_id>.{png|jpg|json}``.

    Returns a mapping ``gallery_name -> [FolderImageEntry, ...]`` merged across
    all model folders. Images without a matching ``.json`` sidecar are skipped.
    If the same ``image_name`` appears more than once, the first occurrence (in
    sorted model/gallery order) wins.
    """
    galleries: dict[str, list[FolderImageEntry]] = {}
    seen_image_names: set[str] = set()

    for model_dir in _iter_child_dirs(root):
        model_friendly_name = model_dir.name
        for gallery_dir in _iter_child_dirs(model_dir):
            gallery_name = gallery_dir.name
            entries = _scan_gallery_dir(
                gallery_dir, model_friendly_name, seen_image_names
            )
            if entries:
                galleries.setdefault(gallery_name, []).extend(entries)

    return galleries


def _entry_is_dir(entry: os.DirEntry) -> bool:
    """Check directory status without extra stat() RPCs on network mounts."""
    if entry.is_dir(follow_symlinks=False):
        return True
    if entry.is_symlink():
        try:
            return entry.is_dir(follow_symlinks=True)
        except OSError:
            return False
    return False


def _entry_is_file(entry: os.DirEntry) -> bool:
    """Check regular-file status without extra stat() RPCs on network mounts."""
    if entry.is_file(follow_symlinks=False):
        return True
    if entry.is_symlink():
        try:
            return entry.is_file(follow_symlinks=True)
        except OSError:
            return False
    return False


def _retry_io(
    fn: Callable[[], object],
    *,
    retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
    stop_event: threading.Event | None = None,
    description: str,
):
    """Run a blocking filesystem call with retries on transient ``OSError``."""
    attempts = len(retry_delays) + 1
    last_exc: OSError | None = None
    for attempt in range(attempts):
        if stop_event is not None and stop_event.is_set():
            raise FolderScanCancelled("Folder operation cancelled.")
        try:
            return fn()
        except _NON_RETRYABLE_OS_ERRORS as exc:
            raise SyncRemoteError(f"{description}: {exc}") from exc
        except OSError as exc:
            last_exc = exc
            if attempt < len(retry_delays):
                delay = retry_delays[attempt]
                if stop_event is not None:
                    if stop_event.wait(timeout=delay):
                        raise FolderScanCancelled("Folder operation cancelled.") from exc
                else:
                    time.sleep(delay)

    assert last_exc is not None
    raise SyncRemoteError(f"{description} (after {attempts} attempts): {last_exc}") from last_exc


def _iter_child_dirs(
    parent: Path,
    *,
    retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
    stop_event: threading.Event | None = None,
) -> list[Path]:
    """Return sorted, non-hidden immediate child directories of *parent*."""
    def _list() -> list[Path]:
        dirs: list[Path] = []
        with os.scandir(parent) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                if _entry_is_dir(entry):
                    dirs.append(Path(entry.path))
        dirs.sort(key=lambda p: p.name)
        return dirs

    return _retry_io(
        _list,
        retry_delays=retry_delays,
        stop_event=stop_event,
        description=f"Failed to list directory {parent}",
    )


def _scan_gallery_dir(
    gallery_dir: Path,
    model_friendly_name: str,
    seen_image_names: set[str],
    *,
    retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
    stop_event: threading.Event | None = None,
) -> list[FolderImageEntry]:
    """Pair image files with their ``.json`` sidecars inside one gallery dir."""
    def _list_files() -> tuple[dict[str, Path], list[Path]]:
        json_by_lower_name: dict[str, Path] = {}
        image_paths: list[Path] = []
        with os.scandir(gallery_dir) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                if not _entry_is_file(entry):
                    continue
                path = Path(entry.path)
                suffix = path.suffix.lower()
                if suffix == ".json":
                    json_by_lower_name[entry.name.lower()] = path
                elif suffix in _SUPPORTED_IMAGE_SUFFIXES:
                    image_paths.append(path)
        image_paths.sort(key=lambda p: p.name)
        return json_by_lower_name, image_paths

    json_by_lower_name, image_paths = _retry_io(
        _list_files,
        retry_delays=retry_delays,
        stop_event=stop_event,
        description=f"Failed to list gallery directory {gallery_dir}",
    )

    entries: list[FolderImageEntry] = []
    for image_path in image_paths:
        json_path = _find_sidecar_json(image_path, json_by_lower_name)
        if json_path is None:
            continue
        image_name = image_path.name
        if image_name in seen_image_names:
            continue
        seen_image_names.add(image_name)
        entries.append(
            FolderImageEntry(
                image_name=image_name,
                image_path=image_path,
                json_path=json_path,
                model_friendly_name=model_friendly_name,
            )
        )
    return entries


def _find_sidecar_json(
    image_path: Path, json_by_lower_name: dict[str, Path]
) -> Path | None:
    """Match ``<stem>.json`` (or ``<filename>.json`` as fallback) case-insensitively."""
    by_stem = json_by_lower_name.get(f"{image_path.stem}.json".lower())
    if by_stem is not None:
        return by_stem
    return json_by_lower_name.get(f"{image_path.name}.json".lower())


def _read_file_bytes_chunked(
    path: Path,
    *,
    retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
    stop_event: threading.Event | None = None,
    chunk_size: int = _READ_CHUNK_BYTES,
) -> bytes:
    """Read a file in chunks with retries on transient ``OSError`` and stop checks."""
    def _read() -> bytes:
        chunks: list[bytes] = []
        with open(path, "rb") as fh:
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise FolderScanCancelled("Folder read cancelled.")
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                chunks.append(chunk)
        return b"".join(chunks)

    return _retry_io(
        _read,
        retry_delays=retry_delays,
        stop_event=stop_event,
        description=f"Failed to read file {path}",
    )


def _read_metadata_file(
    entry: FolderImageEntry,
    *,
    retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
    stop_event: threading.Event | None = None,
) -> dict:
    """Read and normalize one sidecar JSON file for ``import_image_record``."""
    raw_bytes = _read_file_bytes_chunked(
        entry.json_path,
        retry_delays=retry_delays,
        stop_event=stop_event,
    )
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SyncRemoteError(
            f"Metadata file {entry.json_path.name} is not valid UTF-8: {exc}"
        ) from exc

    try:
        parsed = json.loads(raw_text)
    except ValueError as exc:
        raise SyncRemoteError(
            f"Invalid JSON in metadata file {entry.json_path.name}: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise SyncRemoteError(
            f"Metadata file {entry.json_path.name} must contain a JSON object."
        )

    metadata = dict(parsed)
    metadata["image_name"] = entry.image_name
    if not str(metadata.get("model_name") or "").strip():
        metadata["model_name"] = entry.model_friendly_name
    return metadata


class FolderSyncClient:
    """Local/network folder adapter matching the ``RemoteInstanceClient`` interface.

    Designed to be gentle on slow or flaky network mounts (SMB/NFS/SSHFS):
    - Retries transient ``OSError`` with backoff on directory listings and reads.
    - Guards blocking filesystem calls with per-operation timeouts.
    - Reads files in chunks and checks ``stop_event`` cooperatively.
    - Reports incremental directory scan progress via ``on_scan_progress``.
    """

    def __init__(
        self,
        folder_path: str,
        *,
        pre_scanned: dict[str, list[FolderImageEntry]] | None = None,
        on_scan_progress: ScanProgressCallback | None = None,
        stop_event: threading.Event | None = None,
        retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
        dir_timeout_s: float = _DEFAULT_DIR_TIMEOUT_S,
        read_timeout_s: float = _DEFAULT_READ_TIMEOUT_S,
    ):
        self.source_url = normalize_folder_path(folder_path, require_exists=True)
        self._root = Path(self.source_url)
        self._on_scan_progress = on_scan_progress
        self._stop_event = stop_event
        self._retry_delays = retry_delays
        self._dir_timeout_s = dir_timeout_s
        self._read_timeout_s = read_timeout_s

        self._galleries: dict[str, list[FolderImageEntry]] | None = None
        self._entries_by_name: dict[str, FolderImageEntry] = {}
        if pre_scanned is not None:
            self._set_scanned(pre_scanned)

    async def __aenter__(self) -> FolderSyncClient:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    @property
    def scanned_galleries(self) -> dict[str, list[FolderImageEntry]] | None:
        """Return the scanned gallery map once available (for short-term caching)."""
        return self._galleries

    async def list_boards(self) -> list[dict]:
        """Scan the root folder and return board descriptors merged by gallery name."""
        await self._ensure_scanned()
        assert self._galleries is not None
        return [
            {
                "board_id": "",
                "selection_id": gallery_name,
                "board_name": gallery_name,
                "created_at": None,
            }
            for gallery_name in sorted(self._galleries)
        ]

    async def iter_board_images(self, board_id: str) -> list[dict]:
        """Return lightweight item stubs for all valid image+json pairs in a gallery."""
        await self._ensure_scanned()
        assert self._galleries is not None
        return [
            {"image_name": entry.image_name}
            for entry in self._galleries.get(board_id, [])
        ]

    async def load_image_metadata(self, item: dict) -> dict:
        """Read the sidecar JSON for one image and apply folder-level defaults."""
        await self._ensure_scanned()
        image_name = str(item.get("image_name") or "")
        entry = self._entries_by_name.get(image_name)
        if entry is None:
            raise SyncRemoteError(f"Image {image_name!r} not found in scanned folder.")
        return await self._run_with_timeout(
            _read_metadata_file,
            entry,
            retry_delays=self._retry_delays,
            stop_event=self._stop_event,
            timeout_s=self._read_timeout_s,
            description=f"reading metadata {entry.json_path.name}",
        )

    async def download_image(self, image_name: str) -> bytes:
        """Read raw image bytes from disk in chunks with retries and timeout."""
        await self._ensure_scanned()
        entry = self._entries_by_name.get(image_name)
        if entry is None:
            raise SyncRemoteError(f"Image {image_name!r} not found in scanned folder.")
        data = await self._run_with_timeout(
            _read_file_bytes_chunked,
            entry.image_path,
            retry_delays=self._retry_delays,
            stop_event=self._stop_event,
            timeout_s=self._read_timeout_s,
            description=f"reading image {image_name}",
        )
        if not data:
            raise SyncRemoteError(f"Image file {entry.image_path.name} is empty (0 bytes).")
        return data

    def _set_scanned(self, galleries: dict[str, list[FolderImageEntry]]) -> None:
        self._galleries = galleries
        self._entries_by_name = {
            entry.image_name: entry
            for entries in galleries.values()
            for entry in entries
        }

    async def _ensure_scanned(self) -> None:
        if self._galleries is not None:
            return

        galleries: dict[str, list[FolderImageEntry]] = {}
        seen_image_names: set[str] = set()
        dirs_scanned = 0
        images_found = 0

        model_dirs = await self._run_with_timeout(
            _iter_child_dirs,
            self._root,
            retry_delays=self._retry_delays,
            stop_event=self._stop_event,
            timeout_s=self._dir_timeout_s,
            description=f"listing root folder {self._root}",
        )

        for model_dir in model_dirs:
            if self._stop_event is not None and self._stop_event.is_set():
                raise FolderScanCancelled("Folder scan cancelled.")
            model_friendly_name = model_dir.name
            gallery_dirs = await self._run_with_timeout(
                _iter_child_dirs,
                model_dir,
                retry_delays=self._retry_delays,
                stop_event=self._stop_event,
                timeout_s=self._dir_timeout_s,
                description=f"listing model folder {model_friendly_name}",
            )
            for gallery_dir in gallery_dirs:
                if self._stop_event is not None and self._stop_event.is_set():
                    raise FolderScanCancelled("Folder scan cancelled.")
                gallery_name = gallery_dir.name
                label = f"{model_friendly_name} / {gallery_name}"
                entries = await self._run_with_timeout(
                    _scan_gallery_dir,
                    gallery_dir,
                    model_friendly_name,
                    seen_image_names,
                    retry_delays=self._retry_delays,
                    stop_event=self._stop_event,
                    timeout_s=self._dir_timeout_s,
                    description=f"scanning gallery folder {label}",
                )
                dirs_scanned += 1
                if entries:
                    galleries.setdefault(gallery_name, []).extend(entries)
                    images_found += len(entries)
                await self._emit_scan_progress(dirs_scanned, images_found, label)

        self._set_scanned(galleries)

    async def _emit_scan_progress(
        self, dirs_scanned: int, images_found: int, current_dir: str
    ) -> None:
        if self._on_scan_progress is None:
            return
        res = self._on_scan_progress(dirs_scanned, images_found, current_dir)
        if asyncio.iscoroutine(res):
            await res

    async def _run_with_timeout(
        self,
        fn,
        *args,
        timeout_s: float,
        description: str,
        **kwargs,
    ):
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(fn, *args, **kwargs),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError as exc:
            raise SyncRemoteError(
                f"Timed out {description} after {timeout_s:g}s (network drive may be unresponsive)."
            ) from exc
