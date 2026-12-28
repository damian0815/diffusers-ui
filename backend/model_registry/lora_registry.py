"""Persistent registry of installed LoRAs (loras.json).

Mirrors ModelRegistry (models.json): each registered LoRA gets a stable UUID
key, a user-editable display name, and the absolute path to its weight file on
disk. Files are referenced in-place rather than copied into the project tree,
so renaming or deregistering a LoRA never touches files on disk.
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path

from backend.domain import LoRAEntry
from backend.model_registry.bases import BASE_SPECS
from backend.model_registry.scanner import LORA_WEIGHTS_FILENAME, detect_lora_base

LORA_EXTENSIONS = {".safetensors", ".pt"}


class LoraNotFoundError(Exception):
    """Raised when a LoRA key does not exist in the registry."""


class LoraRegistry:
    """Reads and writes loras.json. One entry per registered LoRA."""

    def __init__(self, path: Path, legacy_dir: Path | None = None):
        self._path = path
        self._entries: dict[str, LoRAEntry] = {}
        self._load(legacy_dir=legacy_dir)

    def all(self) -> list[LoRAEntry]:
        return list(self._entries.values())

    def get(self, key: str) -> LoRAEntry | None:
        return self._entries.get(key)

    def find_by_path(self, path: Path | str) -> LoRAEntry | None:
        """Return the registered entry pointing at *path* (realpath-compared), or None."""
        target = os.path.realpath(path)
        for entry in self._entries.values():
            if os.path.realpath(entry.path) == target:
                return entry
        return None

    def resolve_path(self, lora_key: str) -> Path | None:
        """Resolve a queue/gallery *lora_key* to a weight file path on disk.

        Accepts:
        1. A registered LoRA UUID key (the primary format).
        2. A registered LoRA's filename or display name (legacy gallery/queue items).
        3. An explicit existing file path.
        """
        entry = self._entries.get(lora_key)
        if entry is not None:
            return Path(entry.path)

        for candidate in self._entries.values():
            if candidate.filename == lora_key or candidate.name == lora_key:
                return Path(candidate.path)

        direct = Path(lora_key)
        if direct.is_absolute() and direct.is_file():
            return direct
        return None

    def register(
        self,
        source: Path | str,
        name: str | None = None,
        base: str | None = None,
    ) -> LoRAEntry:
        """Register a LoRA weight file or folder in-place (no copy).

        Accepts either a weight file or a folder containing
        ``pytorch_lora_weights.safetensors``. If the resolved file is already
        registered, returns the existing entry unchanged (idempotent).
        When *base* is provided, it overrides automatic base detection.
        """
        source_path = Path(source)
        if source_path.is_dir():
            source_path = source_path / LORA_WEIGHTS_FILENAME
        if not source_path.is_file():
            raise FileNotFoundError(f"LoRA weights not found at {source}")

        cleaned_base = (base or "").strip() or None
        if cleaned_base is not None and cleaned_base not in BASE_SPECS:
            raise ValueError(
                f"Unknown model base {cleaned_base!r} "
                f"(known: {', '.join(BASE_SPECS)})"
            )

        source_resolved = source_path.resolve()
        existing = self.find_by_path(source_resolved)
        if existing is not None:
            return existing

        is_marker_file = source_resolved.name == LORA_WEIGHTS_FILENAME
        default_name = (
            source_resolved.parent.name if is_marker_file else source_resolved.stem
        )
        display_name = (name or "").strip() or default_name
        resolved_base = cleaned_base or detect_lora_base(source_resolved)

        entry = LoRAEntry(
            key=str(uuid.uuid4()),
            name=display_name,
            filename=source_resolved.name,
            path=str(source_resolved),
            base_models=[resolved_base],
        )
        self._entries[entry.key] = entry
        self._save()
        return entry

    def rename(self, key: str, new_name: str) -> LoRAEntry:
        """Rename a registered LoRA's display name without touching disk files."""
        entry = self._entries.get(key)
        if entry is None:
            raise LoraNotFoundError(f"No LoRA with key {key!r}")
        cleaned = new_name.strip()
        if not cleaned:
            raise ValueError("LoRA name must not be empty.")
        entry.name = cleaned
        self._save()
        return entry

    def delete(self, key: str) -> None:
        """Deregister a LoRA from the registry without deleting files on disk."""
        if key not in self._entries:
            raise LoraNotFoundError(f"No LoRA with key {key!r}")
        del self._entries[key]
        self._save()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self, legacy_dir: Path | None = None) -> None:
        if self._path.exists():
            raw = json.loads(self._path.read_text())
            self._entries = {k: LoRAEntry(**v) for k, v in raw.items()}
            return

        if legacy_dir is not None and legacy_dir.is_dir():
            self._import_legacy_dir(legacy_dir)

    def _import_legacy_dir(self, legacy_dir: Path) -> None:
        """One-time migration of files already placed in the legacy loras/ dir."""
        imported = False
        for path in sorted(legacy_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in LORA_EXTENSIONS:
                resolved = path.resolve()
                entry = LoRAEntry(
                    key=str(uuid.uuid4()),
                    name=resolved.stem,
                    filename=resolved.name,
                    path=str(resolved),
                    base_models=[detect_lora_base(resolved)],
                )
                self._entries[entry.key] = entry
                imported = True
        if imported:
            self._save()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps({k: asdict(v) for k, v in self._entries.items()}, indent=2)
        )
