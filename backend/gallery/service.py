from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import uuid

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.config import settings
from backend.domain import QueueItem
from backend.gallery.compare import comparison_hash
from backend.gallery.models import Gallery, ImageRecord, Tag

logger = logging.getLogger(__name__)
IMG2IMG_BOARD_NAME = "Image To Image Sources"


class GalleryNotFoundError(Exception):
    """Raised when a gallery (board) does not exist."""


class ImageNotFoundError(Exception):
    """Raised when an image record does not exist."""


class GalleryService:
    """
    All database operations. No SQL in route handlers — use this class.
    """

    def __init__(self, session: AsyncSession):
        self._session = session

    # ------------------------------------------------------------------
    # Galleries / Boards
    # ------------------------------------------------------------------

    async def list_galleries(self) -> list[Gallery]:
        result = await self._session.execute(select(Gallery).order_by(Gallery.created_at))
        return list(result.scalars().all())

    async def list_galleries_with_stats(self) -> list[tuple[Gallery, int, str | None]]:
        """Return ``(gallery, image_count, latest_image_name)`` for every gallery
        in two queries (one single scan of ``images`` instead of 4*N queries)."""
        galleries = await self.list_galleries()
        if not galleries:
            return []

        # SQLite guarantees bare column `image_name` comes from the row achieving
        # MAX(created_at) within each GROUP BY group.
        stats_res = await self._session.execute(
            select(
                ImageRecord.gallery_id,
                func.count().label("cnt"),
                ImageRecord.image_name,
                func.max(ImageRecord.created_at),
            )
            .where(ImageRecord.gallery_id.isnot(None))
            .group_by(ImageRecord.gallery_id)
        )
        stats_by_gid = {
            row[0]: (int(row[1]), row[2])
            for row in stats_res.all()
        }
        return [
            (g, *stats_by_gid.get(g.id, (0, None)))
            for g in galleries
        ]

    async def count_images_in_gallery(self, board_id: str) -> int:
        gallery = await self.get_gallery(board_id)
        if gallery is None:
            return 0
        result = await self._session.execute(
            select(func.count()).select_from(ImageRecord)
            .where(ImageRecord.gallery_id == gallery.id)
        )
        return result.scalar_one()

    async def get_latest_image_in_gallery(self, board_id: str) -> str | None:
        """Return the image_name of the most recently created image in the board."""
        gallery = await self.get_gallery(board_id)
        if gallery is None:
            return None
        result = await self._session.execute(
            select(ImageRecord.image_name)
            .where(ImageRecord.gallery_id == gallery.id)
            .order_by(ImageRecord.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_gallery(self, board_id: str) -> Gallery | None:
        result = await self._session.execute(
            select(Gallery).where(Gallery.board_id == board_id)
        )
        return result.scalar_one_or_none()

    async def create_gallery(self, name: str) -> Gallery:
        gallery = Gallery(board_id=str(uuid.uuid4()), name=name)
        self._session.add(gallery)
        await self._session.flush()
        await self._session.refresh(gallery)
        return gallery

    async def rename_gallery(self, board_id: str, new_name: str) -> Gallery:
        gallery = await self.get_gallery(board_id)
        if gallery is None:
            raise GalleryNotFoundError(f"Gallery {board_id!r} not found")
        gallery.name = new_name  # type: ignore[assignment]
        await self._session.flush()
        return gallery

    async def delete_gallery(
        self, board_id: str, include_images: bool = False
    ) -> list[str]:
        gallery = await self.get_gallery(board_id)
        if gallery is None:
            raise GalleryNotFoundError(f"Gallery {board_id!r} not found")
        deleted_images = []
        if include_images:
            print(f"deleting images for gallery {gallery.id}")
            result = await self._session.execute(
                select(ImageRecord).where(ImageRecord.gallery_id == gallery.id)
            )
            for img in result.scalars().all():
                await self._session.delete(img)
                self._delete_image_files(img.image_name)
                deleted_images.append(img.image_name)
        await self._session.delete(gallery)
        await self._session.flush()
        return deleted_images

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------

    async def record_image(
        self,
        item: QueueItem,
        image_name: str,
        board_id: str,
        model_name: str,
        request_serial_number: int | None = None,
        nag_scale: float | None = None,
        nag_tau: float | None = None,
        nag_alpha: float | None = None,
        width: int | None = None,
        height: int | None = None,
        media_type: str = "image",
        num_frames: int | None = None,
        fps: int | None = None,
    ) -> ImageRecord:
        """Persist a generated image record in the given gallery.

        ``request_serial_number`` is the submission serial (= QueueItem.item_id),
        constant from enqueue through generation so the gallery can be sorted
        by submission order.

        ``nag_*`` record the NAG hyper-parameters of a render where NAG actually
        ran (diffusers-ui-cx3); ``None`` (the default) means NAG did not drive
        this image — the same "metadata describes the render" rule as
        null_conditioning.

        ``width`` / ``height`` override ``item.params.width`` / ``height`` with
        the actual rendered pixel dimensions (e.g. after snapping to the base's
        ``resolution_step``), keeping gallery metadata faithful to the saved
        image.

        If ``item.params.init_image`` is set (img2img), the source image file
        is copied into a dedicated "Image To Image Sources" board so it has a
        gallery DB record and will survive ``_cleanup_broken_images()``.
        """
        gallery = await self.get_gallery(board_id)
        p = item.params
        record = ImageRecord(
            image_name=image_name,
            gallery_id=gallery.id if gallery else None,
            prompt=p.prompt,
            negative_prompt=p.negative_prompt,
            seed=p.seed,
            width=width if width is not None else p.width,
            height=height if height is not None else p.height,
            steps=p.steps,
            cfg=p.cfg,
            cfg_rescale_multiplier=p.cfg_rescale_multiplier,
            sampler=p.sampler,
            null_conditioning=p.null_conditioning,
            # Only set when the worker reports NAG actually ran (cx3).
            nag_scale=nag_scale,
            nag_tau=nag_tau,
            nag_alpha=nag_alpha,
            model_key=p.model_key,
            model_name=model_name,
            request_serial_number=request_serial_number,
            source_width=p.source_width,
            source_height=p.source_height,
            strength=p.strength,
            crop_left=p.crop_left,
            crop_top=p.crop_top,
            crop_width=p.crop_width,
            crop_height=p.crop_height,
            lora_keys=json.dumps(p.lora_keys) if p.lora_keys else None,
            lora_strengths=json.dumps(p.lora_strengths) if p.lora_strengths else None,
            media_type=media_type or "image",
            num_frames=num_frames if num_frames is not None else p.num_frames,
            fps=fps if fps is not None else p.fps,
        )

        # Copy source image into dedicated img2img board for survival
        if p.init_image:
            try:
                source_copy = await self._record_source_image(p.init_image)
                record.source_image = source_copy
            except Exception:
                logger.exception("Failed to copy source image %r for img2img metadata", p.init_image)
                record.source_image = None

        # Extra reference images (diffusers-ui-2xi.5): copy each into the same
        # board so they survive cleanup, and persist the copied names in order.
        # A reference that fails to copy is dropped (the render already used it,
        # so the surviving list is the honest record — same rule as source_image
        # becoming None rather than lying about a lost file).
        if p.reference_images:
            copied: list[str] = []
            for ref_name in p.reference_images:
                try:
                    copied.append(await self._record_source_image(ref_name))
                except Exception:
                    logger.exception("Failed to copy reference image %r", ref_name)
            record.reference_images = json.dumps(copied) if copied else None

        self._session.add(record)
        await self._session.flush()
        await self._session.refresh(record)
        return record

    async def _record_source_image(self, source_name: str) -> str:
        """Copy *source_name* into the img2img board and return the new filename."""
        orig_path = settings.images_dir / source_name
        if not orig_path.exists():
            raise FileNotFoundError(f"Source image {source_name!r} not found at {orig_path}")
        copy_name = f"source_{uuid.uuid4().hex}{orig_path.suffix.lower() or '.png'}"
        shutil.copyfile(str(orig_path), str(settings.images_dir / copy_name))

        board_id = await self._ensure_img2img_board_same_session()
        gallery = await self.get_gallery(board_id)
        record = ImageRecord(
            image_name=copy_name,
            gallery_id=gallery.id if gallery else None,
        )
        self._session.add(record)
        await self._session.flush()
        return copy_name

    async def _ensure_img2img_board_same_session(self) -> str:
        """Return the board_id of the img2img board, creating it if needed,
        using the current session (no separate DB transaction)."""
        galleries = await self.list_galleries()
        for g in galleries:
            if g.name == IMG2IMG_BOARD_NAME:
                return g.board_id
        gallery = await self.create_gallery(IMG2IMG_BOARD_NAME)
        return gallery.board_id

    @staticmethod
    async def ensure_img2img_board() -> str:
        """Return the board_id of the img2img board, creating it if needed.

        Uses a dedicated session.  Intended for startup / one-off calls (e.g.
        from ``lifespan``).  For use within an existing service instance,
        prefer ``_ensure_img2img_board_same_session()``.
        """
        from backend.gallery.db import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            service = GalleryService(session)
            galleries = await service.list_galleries()
            for g in galleries:
                if g.name == IMG2IMG_BOARD_NAME:
                    await session.commit()
                    return g.board_id
            gallery = await service.create_gallery(IMG2IMG_BOARD_NAME)
            await session.commit()
            return gallery.board_id

    async def get_image(self, image_name: str) -> ImageRecord | None:
        result = await self._session.execute(
            select(ImageRecord)
            .where(ImageRecord.image_name == image_name)
            .options(selectinload(ImageRecord.tags))
        )
        return result.scalar_one_or_none()

    async def get_image_with_gallery(self, image_name: str) -> ImageRecord | None:
        result = await self._session.execute(
            select(ImageRecord)
            .where(ImageRecord.image_name == image_name)
            .options(selectinload(ImageRecord.gallery), selectinload(ImageRecord.tags))
        )
        return result.scalar_one_or_none()

    async def count_images(
        self,
        board_id: str,
        search: str | None = None,
        starred_only: bool = False,
    ) -> int:
        """Return the total number of images matching the given filters."""
        gallery = await self.get_gallery(board_id)
        gallery_id = gallery.id if gallery else None

        query = select(func.count()).select_from(ImageRecord)
        if gallery_id is not None:
            query = query.where(ImageRecord.gallery_id == gallery_id)
        if search:
            pattern = f"%{search}%"
            query = query.where(
                or_(
                    ImageRecord.prompt.ilike(pattern),
                    ImageRecord.negative_prompt.ilike(pattern),
                )
            )
        if starred_only:
            query = query.where(ImageRecord.starred == True)  # noqa: E712

        result = await self._session.execute(query)
        return result.scalar_one()

    @staticmethod
    def _image_order_clauses(sort_by: str, sort_dir: str, starred_first: bool) -> list:
        """Build SQLAlchemy ORDER BY clauses shared by board listing and global search."""
        # "gen_seq" kept as a legacy alias for clients that haven't migrated.
        sort_column = {
            "request_serial_number": ImageRecord.request_serial_number,
            "gen_seq": ImageRecord.request_serial_number,
            "created_at": ImageRecord.created_at,
        }.get(sort_by, ImageRecord.request_serial_number)
        order_col = (
            sort_column.desc().nullslast()
            if sort_dir == "desc"
            else sort_column.asc().nullslast()
        )
        return [ImageRecord.starred.desc(), order_col] if starred_first else [order_col]

    async def list_images(
        self,
        board_id: str,
        search: str | None = None,
        starred_only: bool = False,
        offset: int = 0,
        limit: int = 50,
        sort_by: str = "request_serial_number",
        sort_dir: str = "desc",
        starred_first: bool = False,
    ) -> list[ImageRecord]:
        """
        Paginated image list with optional full-text search across
        prompt and negative_prompt columns.
        """
        gallery = await self.get_gallery(board_id)
        gallery_id = gallery.id if gallery else None

        query = (
            select(ImageRecord)
            .options(selectinload(ImageRecord.tags))
            .order_by(*self._image_order_clauses(sort_by, sort_dir, starred_first))
        )

        if gallery_id is not None:
            query = query.where(ImageRecord.gallery_id == gallery_id)
        if search:
            pattern = f"%{search}%"
            query = query.where(
                or_(
                    ImageRecord.prompt.ilike(pattern),
                    ImageRecord.negative_prompt.ilike(pattern),
                )
            )
        if starred_only:
            query = query.where(ImageRecord.starred == True)  # noqa: E712

        query = query.offset(offset).limit(limit)
        result = await self._session.execute(query)
        return list(result.scalars().all())

    async def search_images_by_prompt(
        self,
        query_text: str,
        offset: int = 0,
        limit: int = 50,
        sort_by: str = "request_serial_number",
        sort_dir: str = "desc",
        starred_first: bool = False,
    ) -> tuple[list[ImageRecord], int]:
        """Case-insensitive substring search on ``prompt`` across ALL boards.

        Eager-loads tags and gallery so the API can serialize ``board_id`` and
        ``board_name`` on every item (matching compare-mode results).
        """
        q = (query_text or "").strip()
        if not q:
            return [], 0

        pattern = f"%{q}%"
        predicate = ImageRecord.prompt.ilike(pattern)

        count_res = await self._session.execute(
            select(func.count()).select_from(ImageRecord).where(predicate)
        )
        total = count_res.scalar_one()
        if total == 0:
            return [], 0

        rows_res = await self._session.execute(
            select(ImageRecord)
            .options(selectinload(ImageRecord.tags), selectinload(ImageRecord.gallery))
            .where(predicate)
            .order_by(*self._image_order_clauses(sort_by, sort_dir, starred_first))
            .offset(offset)
            .limit(limit)
        )
        return list(rows_res.scalars().all()), total

    async def list_image_names(self, board_id: str) -> list[str]:
        gallery = await self.get_gallery(board_id)
        if gallery is None:
            return []
        result = await self._session.execute(
            select(ImageRecord.image_name)
            .where(ImageRecord.gallery_id == gallery.id)
            .order_by(ImageRecord.created_at.desc())
        )
        return list(result.scalars().all())

    # ------------------------------------------------------------------
    # Comparison mode (COMPARISON_GALLERY_MODE.md §4.2)
    # ------------------------------------------------------------------

    async def model_image_stats(self) -> dict[str, dict]:
        """Per-model aggregates from the images table (DB side of §3.2).

        SELECT model_key, COUNT(*), MAX(created_at) grouped by model_key.
        The empty/NULL key is the img2img source board's rows and is skipped.
        ``model_name`` resolves per key from that key's newest row — registry
        renames change the value over time, so the latest snapshot wins.
        ``last_used`` uses the same string format as ``_image_record_to_dict``.

        Ordering is NOT this method's concern — the route orders registered
        first / added-order per plan §3.2/§4.3.
        """
        agg = await self._session.execute(
            select(
                ImageRecord.model_key,
                func.count().label("image_count"),
                func.max(ImageRecord.created_at).label("last_used"),
            )
            .where(ImageRecord.model_key.isnot(None), ImageRecord.model_key != "")
            .group_by(ImageRecord.model_key)
        )
        stats = {
            row.model_key: {
                "model_name": "",  # filled from the newest row's snapshot below
                "image_count": row.image_count,
                "last_used": (
                    row.last_used.strftime("%Y-%m-%d %H:%M:%S.%f")
                    if row.last_used
                    else None
                ),
            }
            for row in agg.all()
        }
        if stats:
            # One query for the name snapshots; ascending created_at means the
            # last write per key is the newest row (NULLs first so rows with a
            # real timestamp are processed last and always win).
            name_rows = await self._session.execute(
                select(
                    ImageRecord.model_key,
                    ImageRecord.model_name,
                    ImageRecord.created_at,
                )
                .where(ImageRecord.model_key.in_(list(stats)))
                .order_by(ImageRecord.created_at.asc().nullsfirst())
            )
            for model_key, model_name, _ in name_rows.all():
                stats[model_key]["model_name"] = model_name or ""
        return stats

    async def list_matching_images(
        self,
        reference: ImageRecord,
        fields: list[str],
        model_keys: list[str],
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[ImageRecord], int, str]:
        """Images across ALL boards whose hash of `fields` equals reference's hash.

        Plan §3.5/§4.2: SQL orders by submission serial desc (newest first, same
        as the default browse sort), then a Python pass filters by canonical hash.
        Query-time hashing is deliberate — the metric is user-configurable so no
        stored hash column can serve it (§3.1); single-user DB sizes make the scan
        negligible.

        Eager-loads tags AND gallery: ``_image_record_to_dict`` reads tags and the
        compare route adds board_id/board_name; either would lazy-load in this
        async context otherwise (same pattern as ``list_images``).

        Returns ``(page_items, total_matches, reference_hash)``.
        """
        ref_hash = comparison_hash(reference, fields)

        query = (
            select(ImageRecord)
            .options(selectinload(ImageRecord.tags), selectinload(ImageRecord.gallery))
        )
        if model_keys:
            query = query.where(ImageRecord.model_key.in_(model_keys))
        query = query.order_by(ImageRecord.request_serial_number.desc().nullslast())

        result = await self._session.execute(query)
        rows = list(result.scalars().all())

        matches = [r for r in rows if comparison_hash(r, fields) == ref_hash]
        return matches[offset:offset + limit], len(matches), ref_hash

    async def move_images(self, image_names: list[str], target_board_id: str) -> int:
        """Move images to a different gallery. Returns count of moved images.

        The ``bookmarked`` flag travels with the image row. A source board's
        ``last_image_name`` pointer is cleared when it names a moved image
        (the target board's pointer is left alone — the image is still there).
        """
        target = await self.get_gallery(target_board_id)
        if target is None:
            raise GalleryNotFoundError(f"Gallery {target_board_id!r} not found")
        count = 0
        moved_by_source: dict[int, list[str]] = {}  # source gallery_id -> moved names
        for name in image_names:
            result = await self._session.execute(
                select(ImageRecord).where(ImageRecord.image_name == name)
            )
            record = result.scalar_one_or_none()
            if record is not None:
                source_id = record.gallery_id
                record.gallery_id = target.id  # type: ignore[assignment]
                count += 1
                if source_id is not None and source_id != target.id:
                    moved_by_source.setdefault(source_id, []).append(name)
        for source_id, moved_names in moved_by_source.items():
            result = await self._session.execute(
                select(Gallery).where(Gallery.id == source_id)
            )
            source = result.scalar_one_or_none()
            if source is not None and source.last_image_name in moved_names:
                source.last_image_name = None
        await self._session.flush()
        return count

    async def delete_image(self, image_name: str) -> str | None:
        """Delete an image record from the database. Returns the board_id it belonged to."""
        record = await self.get_image(image_name)
        if record is None:
            raise ImageNotFoundError(f"Image {image_name!r} not found")
        board_id: str | None = None
        gallery_row: Gallery | None = None
        if record.gallery_id is not None:
            from sqlalchemy import select as _select
            from backend.gallery.models import Gallery as _Gallery
            result = await self._session.execute(
                _select(_Gallery).where(_Gallery.id == record.gallery_id)
            )
            gallery_row = result.scalar_one_or_none()
            board_id = gallery_row.board_id if gallery_row else None

        # Clear the board's last-viewed pointer if it names this image.
        if gallery_row is not None and gallery_row.last_image_name == image_name:
            gallery_row.last_image_name = None

        self._delete_image_files(image_name)
        await self._session.delete(record)

        await self._session.flush()
        return board_id

    def _delete_image_files(self, image_name: str) -> None:
        name_path = Path(image_name)
        paths = [(settings.images_dir / image_name).resolve()]
        if name_path.suffix.lower() == ".mp4":
            for ext in (".jpg", ".png"):
                thumb = (settings.thumbnails_dir / f"{name_path.stem}{ext}").resolve()
                if thumb.exists():
                    paths.append(thumb)
        else:
            paths.append((settings.thumbnails_dir / image_name).resolve())

        for path in paths:
            if not path.exists():
                logger.warning("File not found, skipping deletion: %s", path)
                continue
            try:
                path.unlink()
                logger.info("Deleted file: %s", path)
            except Exception:
                logger.exception("Failed to delete file: %s", path)


    # ------------------------------------------------------------------
    # Stars & Tags
    # ------------------------------------------------------------------

    async def set_starred(self, image_name: str, starred: bool) -> ImageRecord:
        record = await self.get_image(image_name)
        if record is None:
            raise ImageNotFoundError(f"Image {image_name!r} not found")
        record.starred = starred  # type: ignore[assignment]
        await self._session.flush()
        return record

    async def add_tag(self, image_name: str, tag_name: str) -> ImageRecord:
        record = await self.get_image(image_name)
        if record is None:
            raise ImageNotFoundError(f"Image {image_name!r} not found")
        # Get or create tag
        tag_result = await self._session.execute(
            select(Tag).where(Tag.name == tag_name)
        )
        tag = tag_result.scalar_one_or_none()
        if tag is None:
            tag = Tag(name=tag_name)
            self._session.add(tag)
            await self._session.flush()
        if tag not in record.tags:
            record.tags.append(tag)
        await self._session.flush()
        return record

    async def remove_tag(self, image_name: str, tag_name: str) -> ImageRecord:
        record = await self.get_image(image_name)
        if record is None:
            raise ImageNotFoundError(f"Image {image_name!r} not found")
        tag_result = await self._session.execute(
            select(Tag).where(Tag.name == tag_name)
        )
        tag = tag_result.scalar_one_or_none()
        if tag and tag in record.tags:
            record.tags.remove(tag)
        await self._session.flush()
        return record

    # ------------------------------------------------------------------
    # Bookmarks & last-viewed
    # ------------------------------------------------------------------

    async def set_bookmarked(self, image_name: str, bookmarked: bool) -> ImageRecord:
        record = await self.get_image(image_name)
        if record is None:
            raise ImageNotFoundError(f"Image {image_name!r} not found")
        record.bookmarked = bookmarked  # type: ignore[assignment]
        await self._session.flush()
        return record

    async def list_bookmarked_images(self, board_id: str) -> list[ImageRecord]:
        """Explicit bookmarks of one board, newest submission first.

        No pagination: the list is user-curated and small. Unlike
        ``list_images`` an unknown board is an error, not a silent
        unscoped query.
        """
        gallery = await self.get_gallery(board_id)
        if gallery is None:
            raise GalleryNotFoundError(f"Gallery {board_id!r} not found")
        result = await self._session.execute(
            select(ImageRecord)
            .options(selectinload(ImageRecord.tags))
            .where(
                ImageRecord.gallery_id == gallery.id,
                ImageRecord.bookmarked == True,  # noqa: E712
            )
            .order_by(
                ImageRecord.request_serial_number.desc().nullslast(),
                ImageRecord.created_at.desc(),
            )
        )
        return list(result.scalars().all())

    async def get_last_image(self, board_id: str) -> ImageRecord | None:
        """The board's implicit last-viewed bookmark, if it still lives here.

        GET-like: a stale pointer (image moved away or deleted) returns None
        without writing anything.
        """
        gallery = await self.get_gallery(board_id)
        if gallery is None or not gallery.last_image_name:
            return None
        result = await self._session.execute(
            select(ImageRecord)
            .where(ImageRecord.image_name == gallery.last_image_name)
            .options(selectinload(ImageRecord.tags))
        )
        record = result.scalar_one_or_none()
        if record is None or record.gallery_id != gallery.id:
            return None
        return record

    async def set_last_image(self, image_name: str) -> ImageRecord | None:
        """Point the image's own board at it as the last-viewed bookmark.

        Returns None when the image has no gallery (no board to point at).
        """
        record = await self.get_image_with_gallery(image_name)
        if record is None:
            raise ImageNotFoundError(f"Image {image_name!r} not found")
        if record.gallery is None:
            return None
        record.gallery.last_image_name = image_name  # type: ignore[assignment]
        await self._session.flush()
        return record

