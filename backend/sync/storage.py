from __future__ import annotations

from datetime import datetime
from io import BytesIO
import json
import os
from pathlib import Path
import uuid

from PIL import Image as PILImage
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.gallery.models import Gallery, ImageRecord, Tag
from backend.sync.client import normalize_source_url
from backend.sync.folder import normalize_folder_source
from backend.sync.models import SyncSource

_ALLOWED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def validate_image_name(image_name: str, images_dir: Path | None = None) -> None:
    """Validate that an image filename is safe and has an allowed extension."""
    if not isinstance(image_name, str) or not image_name:
        raise ValueError("Image name must be a non-empty string.")
    if any(bad in image_name for bad in ("/", "\\", "\x00", "..")):
        raise ValueError(f"Unsafe image name: {image_name!r}")
    ext = Path(image_name).suffix.lower()
    if ext not in _ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension {ext!r} for {image_name!r}")
    if images_dir is not None:
        resolved_dir = images_dir.resolve()
        resolved_target = (resolved_dir / image_name).resolve()
        if resolved_target.parent != resolved_dir:
            raise ValueError(f"Image path escapes images_dir: {image_name!r}")


def write_image_and_thumbnail(
    image_name: str,
    data: bytes,
    images_dir: Path,
    thumbnails_dir: Path,
    thumb_size: tuple[int, int] = (256, 256),
    jpeg_quality: int = 95,
    *,
    ensure_dirs: bool = True,
) -> None:
    """Atomically write a full image and a locally generated thumbnail.

    Encodes the thumbnail in memory before writing once, and skips per-file
    directory/cleanup stat calls on the happy path so network mounts (SMB/NFS)
    don't pay extra metadata round-trips per image.
    """
    validate_image_name(image_name, images_dir if ensure_dirs else None)
    if ensure_dirs:
        images_dir.mkdir(parents=True, exist_ok=True)
        thumbnails_dir.mkdir(parents=True, exist_ok=True)

    thumb_bytes = _encode_thumbnail_bytes(data, image_name, thumb_size, jpeg_quality)

    token = uuid.uuid4().hex
    tmp_full = images_dir / f".{image_name}.{token}.sync.tmp"
    tmp_thumb = thumbnails_dir / f".{image_name}.{token}.sync.tmp"

    try:
        tmp_full.write_bytes(data)
        tmp_thumb.write_bytes(thumb_bytes)
        os.replace(tmp_full, images_dir / image_name)
        os.replace(tmp_thumb, thumbnails_dir / image_name)
    except Exception:
        for leftover in (tmp_full, tmp_thumb):
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _encode_thumbnail_bytes(
    data: bytes,
    image_name: str,
    thumb_size: tuple[int, int],
    jpeg_quality: int,
) -> bytes:
    ext = Path(image_name).suffix.lower()
    buf = BytesIO()
    with PILImage.open(BytesIO(data)) as img:
        if ext in (".jpg", ".jpeg"):
            img.draft("RGB", thumb_size)
        img.thumbnail(thumb_size, PILImage.Resampling.BILINEAR)
        if ext in (".jpg", ".jpeg"):
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            img.save(buf, format="JPEG", quality=jpeg_quality)
        elif ext == ".webp":
            img.save(buf, format="WEBP", quality=jpeg_quality)
        else:
            img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def parse_remote_datetime(raw: str | None) -> datetime:
    """Parse a timestamp returned by Source B, falling back to utcnow()."""
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        try:
            return datetime.strptime(text, "%Y-%m-%d %H:%M:%S.%f")
        except ValueError:
            pass
        try:
            dt = datetime.fromisoformat(text)
            return dt.replace(tzinfo=None)
        except ValueError:
            pass
    return datetime.utcnow()


async def resolve_or_create_gallery(
    session: AsyncSession, remote_board: dict
) -> tuple[Gallery, bool]:
    """Resolve a remote board to a local Gallery (matching by board_id, then name).

    Returns ``(gallery, created)``.
    """
    remote_board_id = str(remote_board.get("board_id") or "").strip()
    remote_board_name = str(remote_board.get("board_name") or "").strip() or "Unnamed"

    if remote_board_id:
        res = await session.execute(
            select(Gallery).where(Gallery.board_id == remote_board_id)
        )
        existing = res.scalar_one_or_none()
        if existing is not None:
            return existing, False

    res = await session.execute(
        select(Gallery)
        .where(Gallery.name == remote_board_name)
        .order_by(Gallery.created_at)
    )
    existing_by_name = res.scalars().first()
    if existing_by_name is not None:
        return existing_by_name, False

    gallery = Gallery(
        board_id=remote_board_id or str(uuid.uuid4()),
        name=remote_board_name,
        created_at=parse_remote_datetime(remote_board.get("created_at")),
    )
    session.add(gallery)
    await session.flush()
    await session.refresh(gallery)
    return gallery, True


def _encode_json_list(value) -> str | None:
    if isinstance(value, list):
        return json.dumps(value) if value else None
    if isinstance(value, str) and value.strip():
        return value
    return None


async def _get_or_create_tags(session: AsyncSession, raw_tags) -> list[Tag]:
    if not isinstance(raw_tags, list):
        return []
    seen: set[str] = set()
    tags: list[Tag] = []
    for entry in raw_tags:
        if not isinstance(entry, str):
            continue
        name = entry.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        res = await session.execute(select(Tag).where(Tag.name == name))
        tag = res.scalar_one_or_none()
        if tag is None:
            tag = Tag(name=name)
            session.add(tag)
            await session.flush()
        tags.append(tag)
    return tags


async def import_image_record(
    session: AsyncSession,
    gallery_id: int,
    remote_item: dict,
    *,
    model_registry=None,
) -> bool:
    """Insert a remote image metadata dict into SQLite if not already present.

    Returns True if inserted, False if an ImageRecord with the same image_name
    already exists (leaving the existing row untouched).
    """
    image_name = remote_item.get("image_name")
    if not isinstance(image_name, str) or not image_name:
        raise ValueError("Remote item is missing image_name.")

    existing = await session.execute(
        select(ImageRecord.id).where(ImageRecord.image_name == image_name)
    )
    if existing.scalar_one_or_none() is not None:
        return False

    cfg_val = remote_item.get("cfg")
    if cfg_val is None:
        cfg_val = remote_item.get("cfg_scale", 7.5)

    sampler_val = remote_item.get("sampler")
    if sampler_val is None:
        sampler_val = remote_item.get("scheduler", "")

    serial_val = remote_item.get("request_serial_number")
    if serial_val is None:
        serial_val = remote_item.get("gen_seq")

    model_key = remote_item.get("model_key") or ""
    model_name = remote_item.get("model_name") or ""
    if model_registry is not None and hasattr(model_registry, "resolve_any"):
        matched = model_registry.resolve_any(model_key, model_name)
        if matched is not None:
            model_key = matched.key
            model_name = matched.name

    record = ImageRecord(
        image_name=image_name,
        gallery_id=gallery_id,
        prompt=remote_item.get("prompt") or "",
        negative_prompt=remote_item.get("negative_prompt") or "",
        seed=int(remote_item.get("seed", 0) or 0),
        width=int(remote_item.get("width", 512) or 512),
        height=int(remote_item.get("height", 512) or 512),
        steps=int(remote_item.get("steps", 20) or 20),
        cfg=float(cfg_val if cfg_val is not None else 7.5),
        cfg_rescale_multiplier=float(remote_item.get("cfg_rescale_multiplier", 0.0) or 0.0),
        sampler=sampler_val or "",
        prediction_type=remote_item.get("prediction_type") or "default",
        null_conditioning=remote_item.get("null_conditioning") or "trained",
        nag_scale=remote_item.get("nag_scale"),
        nag_tau=remote_item.get("nag_tau"),
        nag_alpha=remote_item.get("nag_alpha"),
        model_key=model_key,
        model_name=model_name,
        request_serial_number=int(serial_val) if serial_val is not None else None,
        source_image=remote_item.get("source_image"),
        source_width=remote_item.get("source_width"),
        source_height=remote_item.get("source_height"),
        strength=float(remote_item.get("strength", 0.75) if remote_item.get("strength") is not None else 0.75),
        crop_left=float(remote_item.get("crop_left", 0.0) or 0.0),
        crop_top=float(remote_item.get("crop_top", 0.0) or 0.0),
        crop_width=float(remote_item.get("crop_width", 0.0) or 0.0),
        crop_height=float(remote_item.get("crop_height", 0.0) or 0.0),
        lora_keys=_encode_json_list(remote_item.get("lora_keys")),
        lora_strengths=_encode_json_list(remote_item.get("lora_strengths")),
        reference_images=_encode_json_list(remote_item.get("reference_images")),
        starred=bool(remote_item.get("starred", False)),
        bookmarked=bool(remote_item.get("bookmarked", False)),
        created_at=parse_remote_datetime(remote_item.get("created_at")),
    )

    tags = await _get_or_create_tags(session, remote_item.get("tags"))
    record.tags = tags
    session.add(record)
    await session.flush()
    return True


async def star_existing_images(
    session: AsyncSession, image_names: list[str], *, chunk_size: int = 500
) -> int:
    """Additively star existing local images (only flips ``False -> True``).

    Never unstars any image. Returns the number of rows updated.
    """
    if not image_names:
        return 0
    unique_names = list(dict.fromkeys(image_names))
    updated = 0
    for i in range(0, len(unique_names), chunk_size):
        chunk = unique_names[i : i + chunk_size]
        res = await session.execute(
            update(ImageRecord)
            .where(
                ImageRecord.image_name.in_(chunk),
                ImageRecord.starred.is_(False),
            )
            .values(starred=True)
        )
        updated += int(res.rowcount or 0)
    return updated


class SyncSourceStore:
    """Atomic JSON persistence for remembered Source B URLs."""

    def __init__(self, path: Path):
        self._path = Path(path)

    def list(self) -> list[SyncSource]:
        sources = self._load()
        sources.sort(
            key=lambda s: (s.last_synced_at is not None, s.last_synced_at or ""),
            reverse=True,
        )
        return sources

    def upsert(
        self,
        url: str,
        label: str = "",
        last_synced_at: str | None = None,
        source_type: str = "url",
    ) -> SyncSource:
        if source_type == "folder":
            normalized = normalize_folder_source(url, require_exists=False)
        else:
            normalized = normalize_source_url(url)
        sources = self._load()
        for existing in sources:
            if existing.url == normalized and existing.source_type == source_type:
                if label:
                    existing.label = label
                if last_synced_at is not None:
                    existing.last_synced_at = last_synced_at
                self._save(sources)
                return existing

        entry = SyncSource(
            url=normalized,
            label=label,
            last_synced_at=last_synced_at,
            source_type=source_type,
        )
        sources.append(entry)
        self._save(sources)
        return entry

    def remove(self, url: str, source_type: str | None = None) -> bool:
        candidates = {url, url.strip().rstrip("/")}
        if source_type in (None, "url"):
            try:
                candidates.add(normalize_source_url(url))
            except ValueError:
                pass
        if source_type in (None, "folder"):
            try:
                candidates.add(normalize_folder_source(url, require_exists=False))
            except ValueError:
                pass
        sources = self._load()
        remaining = [
            s for s in sources
            if not (
                s.url in candidates
                and (source_type is None or s.source_type == source_type)
            )
        ]
        if len(remaining) == len(sources):
            return False
        self._save(remaining)
        return True

    def _load(self) -> list[SyncSource]:
        if not self._path.exists():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(raw, list):
            return []
        result: list[SyncSource] = []
        for item in raw:
            if not isinstance(item, dict) or not item.get("url"):
                continue
            result.append(
                SyncSource(
                    url=str(item["url"]),
                    label=str(item.get("label") or ""),
                    last_synced_at=item.get("last_synced_at"),
                    source_type=str(item.get("source_type") or "url"),
                )
            )
        return result

    def _save(self, sources: list[SyncSource]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.parent / f".{self._path.name}.{uuid.uuid4().hex}.tmp"
        payload = json.dumps([s.to_dict() for s in sources], indent=2)
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self._path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
