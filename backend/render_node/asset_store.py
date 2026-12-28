"""Atomic content-addressed asset cache for the remote render node."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import AsyncIterator

ALLOWED_ASSET_KINDS = frozenset({"lora", "embedding", "image"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_DEFAULT_EXT_FOR_KIND: dict[str, str] = {
    "lora": ".safetensors",
    "embedding": ".safetensors",
    "image": ".png",
}


class AssetValidationError(ValueError):
    """Raised when an asset kind, hash, or uploaded digest is invalid."""


class AssetStore:
    """Stores synced LoRAs, TI embeddings, and init/reference images by SHA-256.

    Writes stream into a temporary file in the target directory, verify the
    SHA-256 digest matches the URL parameter, and atomically rename into place
    via ``os.replace``.
    """

    def __init__(self, root_dir: Path) -> None:
        self._root = Path(root_dir)
        for kind in ALLOWED_ASSET_KINDS:
            (self._root / kind).mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._root

    @staticmethod
    def validate_kind_and_hash(kind: str, sha256: str) -> tuple[str, str]:
        if kind not in ALLOWED_ASSET_KINDS:
            raise AssetValidationError(
                f"Unsupported asset kind {kind!r}; expected one of {sorted(ALLOWED_ASSET_KINDS)}"
            )
        digest = sha256.strip().lower()
        if not _SHA256_RE.match(digest):
            raise AssetValidationError(f"Invalid SHA-256 hex digest: {sha256!r}")
        return kind, digest

    def _kind_dir(self, kind: str) -> Path:
        d = self._root / kind
        d.mkdir(parents=True, exist_ok=True)
        return d

    def path_for(self, kind: str, sha256: str) -> Path | None:
        """Return the cached file path if present on disk, else None."""
        kind, digest = self.validate_kind_and_hash(kind, sha256)
        kind_dir = self._kind_dir(kind)
        default_path = kind_dir / f"{digest}{_DEFAULT_EXT_FOR_KIND[kind]}"
        if default_path.is_file():
            return default_path
        for candidate in kind_dir.glob(f"{digest}.*"):
            if candidate.is_file() and not candidate.name.endswith(".tmp"):
                return candidate
        return None

    def has(self, kind: str, sha256: str) -> bool:
        return self.path_for(kind, sha256) is not None

    def check_many(
        self, assets: list[dict[str, str]]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """Partition *assets* into ``(present, missing)`` lists."""
        present: list[dict[str, str]] = []
        missing: list[dict[str, str]] = []
        for entry in assets:
            kind, digest = self.validate_kind_and_hash(
                entry["kind"], entry["sha256"]
            )
            item = {"kind": kind, "sha256": digest}
            if self.has(kind, digest):
                present.append(item)
            else:
                missing.append(item)
        return present, missing

    async def store_stream(
        self,
        kind: str,
        sha256: str,
        chunks: AsyncIterator[bytes],
        *,
        filename: str | None = None,
    ) -> tuple[Path, int]:
        """Atomically write *chunks* and verify the SHA-256 digest matches."""
        kind, digest = self.validate_kind_and_hash(kind, sha256)
        ext = _DEFAULT_EXT_FOR_KIND[kind]
        if filename:
            suffix = Path(filename).suffix.lower()
            if suffix in {".safetensors", ".pt", ".bin", ".png", ".jpg", ".jpeg", ".webp"}:
                ext = suffix

        kind_dir = self._kind_dir(kind)
        final_path = kind_dir / f"{digest}{ext}"

        fd, tmp_name = tempfile.mkstemp(prefix=f".{digest}.", suffix=".tmp", dir=str(kind_dir))
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        total_size = 0
        try:
            with os.fdopen(fd, "wb") as f:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    hasher.update(chunk)
                    f.write(chunk)
                    total_size += len(chunk)

            actual = hasher.hexdigest()
            if actual != digest:
                raise AssetValidationError(
                    f"SHA-256 mismatch for {kind}/{digest}: got {actual}"
                )

            os.replace(tmp_path, final_path)
            return final_path, total_size
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise
