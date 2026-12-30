from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import uuid


@dataclass
class WorkspaceEntry:
    path: str
    name: str
    last_used_at: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_workspace_path(raw: str, *, require_exists: bool = True) -> str:
    """Validate and normalize a workspace folder path."""
    if not isinstance(raw, str):
        raise ValueError("Workspace path must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Workspace path must not be empty.")

    path = Path(cleaned).expanduser().resolve()
    if require_exists:
        if not path.exists():
            raise ValueError(f"Folder does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Path is not a directory: {path}")
    return str(path)


def default_workspace_name(path_str: str) -> str:
    name = Path(path_str).name
    return name or path_str


class WorkspaceStore:
    """Atomic JSON persistence for saved workspaces and the last active path."""

    def __init__(self, path: Path):
        self._path = Path(path)

    def get_active_path(self) -> str | None:
        active, _ = self._load()
        return active

    def list(self) -> list[WorkspaceEntry]:
        _, entries = self._load()
        entries.sort(
            key=lambda w: (w.last_used_at is not None, w.last_used_at or "", w.name.lower()),
            reverse=True,
        )
        return entries

    def get(self, path: str) -> WorkspaceEntry | None:
        normalized = normalize_workspace_path(path, require_exists=False)
        _, entries = self._load()
        for entry in entries:
            if entry.path == normalized:
                return entry
        return None

    def upsert(
        self,
        path: str,
        name: str | None = None,
        *,
        set_active: bool = False,
        last_used_at: str | None = None,
    ) -> WorkspaceEntry:
        normalized = normalize_workspace_path(path, require_exists=False)
        active, entries = self._load()
        cleaned_name = (name or "").strip()

        target: WorkspaceEntry | None = None
        for existing in entries:
            if existing.path == normalized:
                if cleaned_name:
                    existing.name = cleaned_name
                if last_used_at is not None:
                    existing.last_used_at = last_used_at
                target = existing
                break

        if target is None:
            target = WorkspaceEntry(
                path=normalized,
                name=cleaned_name or default_workspace_name(normalized),
                last_used_at=last_used_at,
            )
            entries.append(target)

        if set_active:
            active = normalized
        self._save(active, entries)
        return target

    def rename(self, path: str, new_name: str) -> WorkspaceEntry | None:
        cleaned = (new_name or "").strip()
        if not cleaned:
            raise ValueError("Workspace name must not be empty.")
        normalized = normalize_workspace_path(path, require_exists=False)
        active, entries = self._load()
        for entry in entries:
            if entry.path == normalized:
                entry.name = cleaned
                self._save(active, entries)
                return entry
        return None

    def remove(self, path: str) -> bool:
        try:
            normalized = normalize_workspace_path(path, require_exists=False)
        except ValueError:
            normalized = path.strip()
        active, entries = self._load()
        remaining = [e for e in entries if e.path != normalized and e.path != path]
        if len(remaining) == len(entries):
            return False
        if active in (normalized, path):
            active = None
        self._save(active, remaining)
        return True

    def _load(self) -> tuple[str | None, list[WorkspaceEntry]]:
        if not self._path.exists():
            return None, []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, []
        if not isinstance(raw, dict):
            return None, []

        active = raw.get("active_path")
        active_str = str(active) if isinstance(active, str) and active.strip() else None

        entries: list[WorkspaceEntry] = []
        raw_list = raw.get("workspaces")
        if isinstance(raw_list, list):
            for item in raw_list:
                if not isinstance(item, dict) or not item.get("path"):
                    continue
                p = str(item["path"])
                entries.append(
                    WorkspaceEntry(
                        path=p,
                        name=str(item.get("name") or default_workspace_name(p)),
                        last_used_at=item.get("last_used_at"),
                    )
                )
        return active_str, entries

    def _save(self, active_path: str | None, entries: list[WorkspaceEntry]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.parent / f".{self._path.name}.{uuid.uuid4().hex}.tmp"
        payload = json.dumps(
            {
                "active_path": active_path,
                "workspaces": [e.to_dict() for e in entries],
            },
            indent=2,
        )
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self._path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
