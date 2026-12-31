"""Content-addressed SHA-256 asset hashing and sync client (thin client -> render node).

Torch-free so the thin client can run without GPU packages installed.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx

from backend.config import settings
from backend.domain import QueueItem
from backend.pipeline.batcher import normalize_lora_pairs
from backend.prompt_utils import EMBEDDING_RE
from backend.render_backend.progress import TransferProgressTracker
from backend.render_backend.protocol import RenderStatusEvent

logger = logging.getLogger(__name__)

_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_UPLOAD_CHUNK_BYTES = 256 * 1024  # 256 KiB


class FileHashCache:
    """In-memory SHA-256 cache keyed by ``(resolved_path, mtime_ns, size)``.

    Overwritten or retrained files (e.g. a LoRA replaced at the same filename)
    change ``mtime_ns`` and/or ``size``, automatically invalidating the cached
    hash and forcing a re-sync to remote render nodes.
    """

    def __init__(self) -> None:
        self._cache: dict[Path, tuple[int, int, str]] = {}

    def sha256_file(self, path: Path) -> str:
        resolved = path.resolve()
        st = resolved.stat()
        key = (st.st_mtime_ns, st.st_size)
        cached = self._cache.get(resolved)
        if cached is not None and cached[0] == key[0] and cached[1] == key[1]:
            return cached[2]

        hasher = hashlib.sha256()
        with open(resolved, "rb") as f:
            while True:
                chunk = f.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
        digest = hasher.hexdigest()
        self._cache[resolved] = (key[0], key[1], digest)
        return digest

    def invalidate(self, path: Path) -> None:
        self._cache.pop(path.resolve(), None)


@dataclass
class BatchAssetManifest:
    """All thin-client-owned assets required to render a batch on a remote node."""

    loras: dict[str, tuple[Path, str]] = field(default_factory=dict)
    embeddings: dict[str, tuple[Path, str, int, str]] = field(default_factory=dict)
    images: dict[str, tuple[Path, str]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not (self.loras or self.embeddings or self.images)

    def to_check_payload(self) -> list[dict[str, str]]:
        seen: set[tuple[str, str]] = set()
        out: list[dict[str, str]] = []
        for _, sha in self.loras.values():
            if ("lora", sha) not in seen:
                seen.add(("lora", sha))
                out.append({"kind": "lora", "sha256": sha})
        for _, sha, _, _ in self.embeddings.values():
            if ("embedding", sha) not in seen:
                seen.add(("embedding", sha))
                out.append({"kind": "embedding", "sha256": sha})
        for _, sha in self.images.values():
            if ("image", sha) not in seen:
                seen.add(("image", sha))
                out.append({"kind": "image", "sha256": sha})
        return out

    def to_render_assets_payload(self) -> dict[str, Any]:
        return {
            "loras": {key: sha for key, (_, sha) in self.loras.items()},
            "embeddings": {
                name: {"sha256": sha, "num_vectors": num_vec, "token": token}
                for name, (_, sha, num_vec, token) in self.embeddings.items()
            },
            "images": {name: sha for name, (_, sha) in self.images.items()},
        }

    def path_for(self, kind: str, sha256: str) -> Path | None:
        digest = sha256.lower()
        if kind == "lora":
            for path, sha in self.loras.values():
                if sha == digest:
                    return path
        elif kind == "embedding":
            for path, sha, _, _ in self.embeddings.values():
                if sha == digest:
                    return path
        elif kind == "image":
            for path, sha in self.images.values():
                if sha == digest:
                    return path
        return None


def _resolve_lora_path(
    lora_key: str, lora_registry=None, loras_dir: Path | None = None
) -> Path:
    if lora_registry is not None:
        resolved = lora_registry.resolve_path(lora_key)
        if resolved is not None:
            return resolved
    base_dir = loras_dir if loras_dir is not None else settings.loras_dir
    return base_dir / lora_key


def collect_batch_assets(
    batch: list[QueueItem],
    *,
    hash_cache: FileHashCache,
    lora_registry=None,
    embedding_service=None,
    images_dir: Path | None = None,
    loras_dir: Path | None = None,
) -> BatchAssetManifest:
    """Resolve and SHA-256 hash all LoRAs, TI embeddings, and init/ref images
    referenced by *batch* on the thin client."""
    manifest = BatchAssetManifest()
    img_dir = images_dir if images_dir is not None else settings.images_dir

    # 1. LoRAs
    for item in batch:
        for key, _ in normalize_lora_pairs(
            item.params.lora_keys, item.params.lora_strengths
        ):
            if key in manifest.loras:
                continue
            path = _resolve_lora_path(key, lora_registry=lora_registry, loras_dir=loras_dir)
            if not path.is_file():
                raise FileNotFoundError(f"LoRA asset {key!r} not found at {path}")
            manifest.loras[key] = (path, hash_cache.sha256_file(path))

    # 2. TI embeddings referenced via <name> in prompts
    if embedding_service is not None:
        all_text = " ".join(
            [item.params.prompt for item in batch]
            + [item.params.negative_prompt for item in batch]
        )
        for name in sorted(set(EMBEDDING_RE.findall(all_text))):
            entry = embedding_service.get(name)
            if entry is None:
                continue
            path = Path(entry.path)
            if not path.is_file():
                continue
            manifest.embeddings[name] = (
                path,
                hash_cache.sha256_file(path),
                entry.num_vectors,
                entry.token,
            )

    # 3. Init image and extra reference images
    params = batch[0].params
    image_names: list[str] = []
    if params.init_image:
        image_names.append(params.init_image)
    if params.reference_images:
        image_names.extend(params.reference_images)

    for img_name in image_names:
        if img_name in manifest.images:
            continue
        path = img_dir / img_name
        if not path.is_file():
            raise FileNotFoundError(
                f"Image asset {img_name!r} not found under {img_dir}"
            )
        manifest.images[img_name] = (path, hash_cache.sha256_file(path))

    return manifest


async def _emit_progress(
    on_progress: Callable[[RenderStatusEvent], Any] | None,
    event: RenderStatusEvent,
) -> None:
    if on_progress is None:
        return
    res = on_progress(event)
    if inspect.isawaitable(res):
        await res


def _asset_kind_label(kinds: set[str], count: int) -> str:
    if kinds == {"lora"}:
        return "LoRA" if count == 1 else "LoRAs"
    if kinds == {"embedding"}:
        return "embedding" if count == 1 else "embeddings"
    if kinds == {"image"}:
        return "image" if count == 1 else "images"
    return "asset" if count == 1 else "assets"


async def _iter_file_chunks(
    path: Path,
    on_chunk: Callable[[int], Any] | None = None,
) -> AsyncIterator[bytes]:
    with open(path, "rb") as f:
        while True:
            chunk = await asyncio.to_thread(f.read, _UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            yield chunk
            if on_chunk is not None:
                res = on_chunk(len(chunk))
                if inspect.isawaitable(res):
                    await res


async def sync_batch_assets(
    client: httpx.AsyncClient,
    base_url: str,
    headers: dict[str, str],
    manifest: BatchAssetManifest,
    *,
    on_progress: Callable[[RenderStatusEvent], Any] | None = None,
) -> int:
    """Preflight ``POST /assets/check`` and stream only missing hashes via
    ``PUT /assets/{kind}/{sha256}``. Returns the number of uploaded files."""
    if manifest.is_empty:
        return 0

    url = base_url.rstrip("/")
    await _emit_progress(
        on_progress,
        RenderStatusEvent(
            stage="checking_assets",
            message="Checking cached assets on render node…",
        ),
    )

    check_resp = await client.post(
        f"{url}/assets/check",
        json={"assets": manifest.to_check_payload()},
        headers=headers,
    )
    check_resp.raise_for_status()
    missing = check_resp.json().get("missing", [])
    if not missing:
        return 0

    to_upload: list[tuple[str, str, Path, int]] = []
    for entry in missing:
        kind = entry["kind"]
        sha = entry["sha256"]
        local_path = manifest.path_for(kind, sha)
        if local_path is None:
            raise FileNotFoundError(f"Manifest missing local path for {kind}/{sha}")
        size = local_path.stat().st_size
        to_upload.append((kind, sha, local_path, size))

    total_bytes = sum(size for _, _, _, size in to_upload)
    kinds = {kind for kind, _, _, _ in to_upload}
    label = _asset_kind_label(kinds, len(to_upload))
    tracker = TransferProgressTracker(
        total_bytes=total_bytes,
        total_items=len(to_upload),
    )

    def _build_event(detail: str) -> RenderStatusEvent:
        tracker.detail = detail
        snap = tracker.snapshot()
        return RenderStatusEvent(
            stage="uploading_assets",
            message=f"Uploading {label} to render node…",
            **snap,
        )

    uploaded = 0
    for kind, sha, local_path, _size in to_upload:
        tracker.should_emit(force=True)
        await _emit_progress(on_progress, _build_event(local_path.name))

        async def _on_chunk(nbytes: int, _name: str = local_path.name) -> None:
            tracker.advance(nbytes, detail=_name)
            if tracker.should_emit():
                await _emit_progress(on_progress, _build_event(_name))

        put_headers = dict(headers)
        put_headers["X-Asset-Filename"] = local_path.name
        put_resp = await client.put(
            f"{url}/assets/{kind}/{sha}",
            content=_iter_file_chunks(local_path, on_chunk=_on_chunk),
            headers=put_headers,
        )
        put_resp.raise_for_status()
        uploaded += 1
        tracker.advance(0, delta_items=1, detail=local_path.name)
        tracker.should_emit(force=True)
        await _emit_progress(on_progress, _build_event(local_path.name))
        logger.info("Synced %s asset %s (%s) to %s", kind, local_path.name, sha[:12], url)

    return uploaded
