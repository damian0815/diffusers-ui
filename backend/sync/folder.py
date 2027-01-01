from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Awaitable, Callable

from backend.sync.client import SyncRemoteError

_SUPPORTED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
_REGEX_META_RE = re.compile(r"[*+?[\](){}|^$\\]")
_DEFAULT_MAX_MATCHED_FOLDERS = 500
_DEFAULT_RETRY_DELAYS_S = (0.5, 1.5)
_DEFAULT_DIR_TIMEOUT_S = 30.0
_DEFAULT_READ_TIMEOUT_S = 60.0
_READ_CHUNK_BYTES = 1_048_576  # 1 MiB chunks for cooperative cancellation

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


@dataclass(frozen=True)
class MatchedFolder:
    path: str
    name: str
    parent_name: str

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "name": self.name,
            "parent_name": self.parent_name,
        }


@dataclass(frozen=True)
class FolderMatchResult:
    pattern: str
    is_regex: bool
    folders: list[MatchedFolder]
    truncated: bool = False

    def to_dict(self) -> dict:
        return {
            "pattern": self.pattern,
            "is_regex": self.is_regex,
            "folders": [f.to_dict() for f in self.folders],
            "truncated": self.truncated,
        }


def is_regex_folder_pattern(raw: str) -> bool:
    """Return True if *raw* should be interpreted as a regex folder pattern.

    An existing literal directory on disk is always treated as a plain path
    even if its name contains characters like ``(v2)`` or ``[1]``.
    """
    if not isinstance(raw, str):
        return False
    cleaned = raw.strip()
    if not cleaned:
        return False
    expanded = Path(cleaned).expanduser()
    try:
        if expanded.is_dir():
            return False
    except OSError:
        pass
    return bool(_REGEX_META_RE.search(cleaned))


def _split_regex_pattern(raw: str) -> tuple[Path, list[str]]:
    """Split a regex folder pattern into ``(static_prefix, regex_segments)``."""
    cleaned = raw.strip()
    expanded_str = os.path.expanduser(cleaned)
    raw_path = Path(expanded_str)
    parts = raw_path.parts
    if not parts:
        raise ValueError("Folder pattern must not be empty.")

    static_parts: list[str] = []
    regex_segments: list[str] = []
    in_regex = False

    for idx, part in enumerate(parts):
        if not in_regex and idx == 0 and part in (os.sep, "/", "\\"):
            static_parts.append(part)
            continue
        if not in_regex and not _REGEX_META_RE.search(part):
            static_parts.append(part)
        else:
            in_regex = True
            regex_segments.append(part)

    static_prefix = Path(*static_parts) if static_parts else Path(".")
    return static_prefix, regex_segments


def normalize_folder_source(raw: str, *, require_exists: bool = True) -> str:
    """Normalize either a literal folder path or a regex folder pattern.

    For literal paths, delegates to :func:`normalize_folder_path`. For regex
    patterns, resolves the static prefix while keeping regex segments intact.
    """
    if not isinstance(raw, str):
        raise ValueError("Folder path must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Folder path must not be empty.")

    if not is_regex_folder_pattern(cleaned):
        return normalize_folder_path(cleaned, require_exists=require_exists)

    static_prefix, regex_segments = _split_regex_pattern(cleaned)
    resolved_prefix = static_prefix.resolve()
    if require_exists:
        if not resolved_prefix.exists():
            raise ValueError(f"Base folder does not exist: {resolved_prefix}")
        if not resolved_prefix.is_dir():
            raise ValueError(f"Base path is not a directory: {resolved_prefix}")
        for seg in regex_segments:
            try:
                re.compile(seg)
            except re.error as exc:
                raise ValueError(f"Invalid regex segment {seg!r}: {exc}") from exc

    return os.path.join(str(resolved_prefix), *regex_segments)


def match_folder_pattern(
    raw: str,
    *,
    retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
    stop_event: threading.Event | None = None,
    max_matches: int = _DEFAULT_MAX_MATCHED_FOLDERS,
) -> FolderMatchResult:
    """Resolve a literal folder path or segment-wise regex pattern to directories.

    Only directory names are inspected (via ``os.scandir``); image files inside
    matched folders are not enumerated during matching.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Folder path must not be empty.")

    cleaned = raw.strip()
    if not is_regex_folder_pattern(cleaned):
        resolved = Path(normalize_folder_path(cleaned, require_exists=True))
        return FolderMatchResult(
            pattern=str(resolved),
            is_regex=False,
            folders=[
                MatchedFolder(
                    path=str(resolved),
                    name=resolved.name,
                    parent_name=resolved.parent.name,
                )
            ],
            truncated=False,
        )

    static_prefix, regex_segments = _split_regex_pattern(cleaned)
    resolved_prefix = static_prefix.resolve()
    if not resolved_prefix.exists():
        raise ValueError(f"Base folder does not exist: {resolved_prefix}")
    if not resolved_prefix.is_dir():
        raise ValueError(f"Base path is not a directory: {resolved_prefix}")

    compiled: list[tuple[str, re.Pattern[str]]] = []
    for seg in regex_segments:
        try:
            compiled.append((seg, re.compile(seg)))
        except re.error as exc:
            raise ValueError(f"Invalid regex segment {seg!r}: {exc}") from exc

    normalized_pattern = os.path.join(str(resolved_prefix), *regex_segments)
    current_dirs: list[Path] = [resolved_prefix]
    truncated = False

    for seg_raw, seg_re in compiled:
        allow_hidden = seg_raw.startswith(r"\.")
        next_dirs: list[Path] = []
        for parent in current_dirs:
            if stop_event is not None and stop_event.is_set():
                raise FolderScanCancelled("Folder match cancelled.")
            matched_children = _match_child_dirs(
                parent,
                seg_re,
                allow_hidden=allow_hidden,
                retry_delays=retry_delays,
                stop_event=stop_event,
            )
            for child in matched_children:
                next_dirs.append(child)
                if len(next_dirs) > max_matches:
                    truncated = True
                    next_dirs = next_dirs[:max_matches]
                    break
            if truncated:
                break
        current_dirs = next_dirs
        if not current_dirs:
            break

    seen: set[str] = set()
    folders: list[MatchedFolder] = []
    for path in sorted(current_dirs, key=lambda p: str(p)):
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        folders.append(
            MatchedFolder(
                path=key,
                name=path.name,
                parent_name=path.parent.name,
            )
        )

    return FolderMatchResult(
        pattern=normalized_pattern,
        is_regex=True,
        folders=folders,
        truncated=truncated,
    )


def _match_child_dirs(
    parent: Path,
    pattern: re.Pattern[str],
    *,
    allow_hidden: bool = False,
    retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
    stop_event: threading.Event | None = None,
) -> list[Path]:
    """Return sorted child directories of *parent* whose names full-match *pattern*."""
    def _list() -> list[Path]:
        matched: list[Path] = []
        with os.scandir(parent) as it:
            for entry in it:
                if not allow_hidden and entry.name.startswith("."):
                    continue
                if _entry_is_dir(entry) and pattern.fullmatch(entry.name):
                    matched.append(Path(entry.path))
        matched.sort(key=lambda p: p.name)
        return matched

    return _retry_io(
        _list,
        retry_delays=retry_delays,
        stop_event=stop_event,
        description=f"Failed to list directory {parent}",
    )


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
    """Synchronously scan *root* recursively for ``<image_id>.{png|jpg|json}`` pairs.

    For every directory containing paired images, the containing directory name
    is used as the gallery name and its parent directory name is used as the
    fallback ``model_friendly_name``. Works regardless of whether *root* is an
    export root, a single model folder, a single gallery folder, or a deeper
    hierarchy. Images without a matching ``.json`` sidecar are skipped. If the
    same ``image_name`` appears more than once, the first occurrence (in sorted
    directory order) wins.
    """
    galleries: dict[str, list[FolderImageEntry]] = {}
    seen_image_names: set[str] = set()
    root_path = root.resolve()
    root_real = os.path.realpath(root_path)
    visited_real_dirs: set[str] = {root_real}
    stack: list[tuple[Path, str]] = [(root_path, root_real)]

    while stack:
        current_dir, current_real = stack.pop()
        child_dirs, json_by_lower_name, image_paths = _scan_directory(current_dir)
        entries = _pair_directory_entries(
            current_dir, json_by_lower_name, image_paths, seen_image_names
        )
        if entries:
            galleries.setdefault(current_dir.name, []).extend(entries)
        _push_unvisited_children(stack, child_dirs, current_real, visited_real_dirs)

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


def _scan_directory(
    directory: Path,
    *,
    retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
    stop_event: threading.Event | None = None,
) -> tuple[list[tuple[Path, bool]], dict[str, Path], list[Path]]:
    """List child directories, ``.json`` files, and image files in one ``scandir`` pass."""
    def _list() -> tuple[list[tuple[Path, bool]], dict[str, Path], list[Path]]:
        child_dirs: list[tuple[Path, bool]] = []
        json_by_lower_name: dict[str, Path] = {}
        image_paths: list[Path] = []
        with os.scandir(directory) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                if _entry_is_dir(entry):
                    child_dirs.append((Path(entry.path), entry.is_symlink()))
                    continue
                if not _entry_is_file(entry):
                    continue
                path = Path(entry.path)
                suffix = path.suffix.lower()
                if suffix == ".json":
                    json_by_lower_name[entry.name.lower()] = path
                elif suffix in _SUPPORTED_IMAGE_SUFFIXES:
                    image_paths.append(path)
        child_dirs.sort(key=lambda item: item[0].name)
        image_paths.sort(key=lambda p: p.name)
        return child_dirs, json_by_lower_name, image_paths

    return _retry_io(
        _list,
        retry_delays=retry_delays,
        stop_event=stop_event,
        description=f"Failed to list directory {directory}",
    )


def _pair_directory_entries(
    directory: Path,
    json_by_lower_name: dict[str, Path],
    image_paths: list[Path],
    seen_image_names: set[str],
) -> list[FolderImageEntry]:
    """Pair image files with their ``.json`` sidecars inside one directory.

    The containing directory is the gallery; its parent directory name is used
    as ``model_friendly_name``.
    """
    model_friendly_name = directory.parent.name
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


def _push_unvisited_children(
    stack: list[tuple[Path, str]],
    child_dirs: list[tuple[Path, bool]],
    parent_real: str,
    visited_real_dirs: set[str],
) -> None:
    """Push unvisited child directories onto *stack* in alphabetical DFS order."""
    for child_dir, is_symlink in reversed(child_dirs):
        child_real = (
            os.path.realpath(child_dir)
            if is_symlink
            else os.path.join(parent_real, child_dir.name)
        )
        if child_real in visited_real_dirs:
            continue
        visited_real_dirs.add(child_real)
        stack.append((child_dir, child_real))


def _format_scan_label(directory: Path) -> str:
    parent_name = directory.parent.name
    return f"{parent_name} / {directory.name}" if parent_name else directory.name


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
        folder_paths: list[str] | None = None,
        pre_scanned: dict[str, list[FolderImageEntry]] | None = None,
        on_scan_progress: ScanProgressCallback | None = None,
        stop_event: threading.Event | None = None,
        retry_delays: tuple[float, ...] = _DEFAULT_RETRY_DELAYS_S,
        dir_timeout_s: float = _DEFAULT_DIR_TIMEOUT_S,
        read_timeout_s: float = _DEFAULT_READ_TIMEOUT_S,
    ):
        self.source_url = normalize_folder_source(folder_path, require_exists=True)
        self._explicit_roots: list[Path] | None = (
            [Path(normalize_folder_path(p, require_exists=True)) for p in folder_paths]
            if folder_paths is not None
            else None
        )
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

    async def _resolve_roots(self) -> list[Path]:
        if self._explicit_roots is not None:
            return list(self._explicit_roots)
        if not is_regex_folder_pattern(self.source_url):
            return [Path(self.source_url)]
        result = await self._run_with_timeout(
            match_folder_pattern,
            self.source_url,
            retry_delays=self._retry_delays,
            stop_event=self._stop_event,
            timeout_s=self._dir_timeout_s,
            description=f"matching folder pattern {self.source_url}",
        )
        return [Path(f.path) for f in result.folders]

    async def _ensure_scanned(self) -> None:
        if self._galleries is not None:
            return

        galleries: dict[str, list[FolderImageEntry]] = {}
        seen_image_names: set[str] = set()
        dirs_scanned = 0
        images_found = 0

        roots = await self._resolve_roots()
        visited_real_dirs: set[str] = set()
        stack: list[tuple[Path, str]] = []
        for root in reversed(roots):
            root_real = os.path.realpath(root)
            if root_real in visited_real_dirs:
                continue
            visited_real_dirs.add(root_real)
            stack.append((root, root_real))

        while stack:
            if self._stop_event is not None and self._stop_event.is_set():
                raise FolderScanCancelled("Folder scan cancelled.")

            current_dir, current_real = stack.pop()
            label = _format_scan_label(current_dir)
            child_dirs, json_by_lower_name, image_paths = await self._run_with_timeout(
                _scan_directory,
                current_dir,
                retry_delays=self._retry_delays,
                stop_event=self._stop_event,
                timeout_s=self._dir_timeout_s,
                description=f"scanning folder {label}",
            )
            entries = _pair_directory_entries(
                current_dir, json_by_lower_name, image_paths, seen_image_names
            )
            dirs_scanned += 1
            if entries:
                galleries.setdefault(current_dir.name, []).extend(entries)
                images_found += len(entries)
            await self._emit_scan_progress(dirs_scanned, images_found, label)
            _push_unvisited_children(stack, child_dirs, current_real, visited_real_dirs)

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
