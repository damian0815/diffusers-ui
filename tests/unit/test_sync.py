from __future__ import annotations

from datetime import datetime
from io import BytesIO
import json

from PIL import Image as PILImage
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import selectinload

from backend.gallery.db import Base
from backend.gallery.models import Gallery, ImageRecord
from backend.gallery.service import IMG2IMG_BOARD_NAME
from backend.sync.client import normalize_source_url
from backend.sync.storage import (
    SyncSourceStore,
    import_image_record,
    resolve_or_create_gallery,
    star_existing_images,
    validate_image_name,
    write_image_and_thumbnail,
)


def _make_png_bytes(width: int = 512, height: int = 512, color: str = "blue") -> bytes:
    buf = BytesIO()
    PILImage.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
async def db_session(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'unit.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


# ---------------------------------------------------------------------------
# normalize_source_url
# ---------------------------------------------------------------------------

class TestNormalizeSourceUrl:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("http://127.0.0.1:8766", "http://127.0.0.1:8766"),
            ("  http://192.168.1.50:8765///  ", "http://192.168.1.50:8765"),
            ("https://gpu.example.com/", "https://gpu.example.com"),
            ("https://gpu.example.com/subpath/", "https://gpu.example.com/subpath"),
        ],
    )
    def test_accepts_valid_urls(self, raw: str, expected: str):
        assert normalize_source_url(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "ftp://example.com",
            "file:///etc/passwd",
            "http://",
            "https:///nohost",
            "127.0.0.1:8765",
        ],
    )
    def test_rejects_invalid_urls(self, raw: str):
        with pytest.raises(ValueError):
            normalize_source_url(raw)


# ---------------------------------------------------------------------------
# validate_image_name
# ---------------------------------------------------------------------------

class TestValidateImageName:
    @pytest.mark.parametrize(
        "name",
        [
            "550e8400-e29b-41d4-a716-446655440000.jpg",
            "550e8400-e29b-41d4-a716-446655440000.png",
            "source_550e8400e29b41d4a716446655440000.png",
            "photo.webp",
            "photo.JPEG",
        ],
    )
    def test_accepts_valid_names(self, name: str, tmp_path):
        validate_image_name(name, tmp_path)

    @pytest.mark.parametrize(
        "name",
        [
            "",
            "../evil.png",
            "sub/img.png",
            "sub\\img.png",
            "img.sh",
            "img.png\x00.jpg",
            "..",
        ],
    )
    def test_rejects_unsafe_names(self, name: str, tmp_path):
        with pytest.raises(ValueError):
            validate_image_name(name, tmp_path)


# ---------------------------------------------------------------------------
# resolve_or_create_gallery
# ---------------------------------------------------------------------------

class TestResolveOrCreateGallery:
    async def test_matches_by_board_id_even_if_renamed_locally(self, db_session):
        local = Gallery(board_id="remote-uuid-1", name="Locally Renamed")
        db_session.add(local)
        await db_session.commit()

        gallery, created = await resolve_or_create_gallery(
            db_session,
            {"board_id": "remote-uuid-1", "board_name": "Original Remote Name"},
        )
        assert created is False
        assert gallery.id == local.id
        assert gallery.name == "Locally Renamed"

    @pytest.mark.parametrize("special_name", ["Default", IMG2IMG_BOARD_NAME])
    async def test_merges_special_boards_by_name_when_board_id_differs(
        self, db_session, special_name: str
    ):
        local = Gallery(board_id="local-uuid", name=special_name)
        db_session.add(local)
        await db_session.commit()

        gallery, created = await resolve_or_create_gallery(
            db_session,
            {"board_id": "different-remote-uuid", "board_name": special_name},
        )
        assert created is False
        assert gallery.id == local.id
        assert gallery.board_id == "local-uuid"

    async def test_merges_same_named_user_board_when_board_id_differs(self, db_session):
        local = Gallery(board_id="local-portraits", name="Portraits")
        db_session.add(local)
        await db_session.commit()

        gallery, created = await resolve_or_create_gallery(
            db_session,
            {"board_id": "remote-portraits", "board_name": "Portraits"},
        )
        assert created is False
        assert gallery.id == local.id

    async def test_creates_new_board_preserving_remote_id_and_created_at(self, db_session):
        gallery, created = await resolve_or_create_gallery(
            db_session,
            {
                "board_id": "remote-new-uuid",
                "board_name": "Landscapes",
                "created_at": "2026-05-01 12:34:56.123456",
            },
        )
        await db_session.commit()
        assert created is True
        assert gallery.board_id == "remote-new-uuid"
        assert gallery.name == "Landscapes"
        assert gallery.created_at == datetime(2026, 5, 1, 12, 34, 56, 123456)


# ---------------------------------------------------------------------------
# import_image_record
# ---------------------------------------------------------------------------

class TestImportImageRecord:
    async def test_imports_full_metadata(self, db_session):
        gallery = Gallery(board_id="b1", name="Test")
        db_session.add(gallery)
        await db_session.flush()

        item = {
            "image_name": "full_meta.png",
            "prompt": "a mountain sunrise",
            "negative_prompt": "blurry",
            "seed": 12345,
            "width": 1024,
            "height": 768,
            "steps": 30,
            "cfg": 5.5,
            "cfg_rescale_multiplier": 0.2,
            "sampler": "dpmpp_2m_karras",
            "prediction_type": "v_prediction",
            "null_conditioning": "empty",
            "nag_scale": 3.0,
            "nag_tau": 2.5,
            "nag_alpha": 0.5,
            "model_key": "zimage_key",
            "model_name": "Z-Image",
            "request_serial_number": 420,
            "source_image": "source_abc.png",
            "source_width": 512,
            "source_height": 512,
            "strength": 0.6,
            "crop_left": 10.0,
            "crop_top": 20.0,
            "crop_width": 400.0,
            "crop_height": 400.0,
            "lora_keys": ["style.safetensors", "detail.safetensors"],
            "lora_strengths": [0.8, 0.5],
            "reference_images": ["source_ref1.png", "source_ref2.png"],
            "starred": True,
            "bookmarked": True,
            "tags": ["landscape", "sunrise", "landscape"],
            "created_at": "2026-06-15 08:30:00.000000",
        }

        inserted = await import_image_record(db_session, gallery.id, item)
        await db_session.commit()
        assert inserted is True

        res = await db_session.execute(
            select(ImageRecord)
            .where(ImageRecord.image_name == "full_meta.png")
            .options(selectinload(ImageRecord.tags))
        )
        rec = res.scalar_one()
        assert rec.prompt == "a mountain sunrise"
        assert rec.negative_prompt == "blurry"
        assert rec.prediction_type == "v_prediction"
        assert rec.null_conditioning == "empty"
        assert rec.nag_scale == 3.0
        assert rec.nag_tau == 2.5
        assert rec.nag_alpha == 0.5
        assert rec.request_serial_number == 420
        assert rec.source_image == "source_abc.png"
        assert json.loads(rec.lora_keys) == ["style.safetensors", "detail.safetensors"]
        assert json.loads(rec.lora_strengths) == [0.8, 0.5]
        assert json.loads(rec.reference_images) == ["source_ref1.png", "source_ref2.png"]
        assert rec.starred is True
        assert rec.bookmarked is True
        assert sorted(t.name for t in rec.tags) == ["landscape", "sunrise"]

    async def test_handles_minimal_legacy_payload(self, db_session):
        gallery = Gallery(board_id="b2", name="Legacy")
        db_session.add(gallery)
        await db_session.flush()

        inserted = await import_image_record(
            db_session,
            gallery.id,
            {"image_name": "legacy.jpg", "prompt": "old prompt"},
        )
        await db_session.commit()
        assert inserted is True

        res = await db_session.execute(
            select(ImageRecord).where(ImageRecord.image_name == "legacy.jpg")
        )
        rec = res.scalar_one()
        assert rec.prompt == "old prompt"
        assert rec.prediction_type == "default"
        assert rec.null_conditioning == "trained"
        assert rec.nag_scale is None
        assert rec.starred is False
        assert rec.bookmarked is False
        assert rec.lora_keys is None
        assert rec.reference_images is None

    async def test_skips_existing_image_without_modifying_it(self, db_session):
        gallery = Gallery(board_id="b3", name="Existing")
        db_session.add(gallery)
        await db_session.flush()

        existing = ImageRecord(
            image_name="already.png",
            gallery_id=gallery.id,
            prompt="local prompt",
            starred=True,
        )
        db_session.add(existing)
        await db_session.commit()

        inserted = await import_image_record(
            db_session,
            gallery.id,
            {
                "image_name": "already.png",
                "prompt": "remote prompt",
                "starred": False,
            },
        )
        await db_session.commit()
        assert inserted is False

        res = await db_session.execute(
            select(ImageRecord).where(ImageRecord.image_name == "already.png")
        )
        rec = res.scalar_one()
        assert rec.prompt == "local prompt"
        assert rec.starred is True

    async def test_star_existing_images_is_additive_only(self, db_session):
        g = Gallery(board_id="b-star", name="Stars")
        db_session.add(g)
        await db_session.flush()
        db_session.add_all([
            ImageRecord(image_name="unstarred.png", gallery_id=g.id, starred=False),
            ImageRecord(image_name="already_starred.png", gallery_id=g.id, starred=True),
            ImageRecord(image_name="untouched.png", gallery_id=g.id, starred=False),
        ])
        await db_session.commit()

        updated = await star_existing_images(
            db_session, ["unstarred.png", "already_starred.png", "missing.png"]
        )
        await db_session.commit()
        assert updated == 1

        recs = {
            r.image_name: r.starred
            for r in (await db_session.execute(select(ImageRecord))).scalars().all()
        }
        assert recs == {
            "unstarred.png": True,
            "already_starred.png": True,
            "untouched.png": False,
        }


# ---------------------------------------------------------------------------
# write_image_and_thumbnail
# ---------------------------------------------------------------------------

class TestWriteImageAndThumbnail:
    def test_writes_full_and_resized_thumbnail_without_tmp_leftovers(self, tmp_path):
        images_dir = tmp_path / "images"
        thumbs_dir = tmp_path / "images" / "thumbs"
        raw = _make_png_bytes(600, 400, "red")

        write_image_and_thumbnail(
            "sample.png",
            raw,
            images_dir,
            thumbs_dir,
            thumb_size=(128, 128),
        )

        full_path = images_dir / "sample.png"
        thumb_path = thumbs_dir / "sample.png"
        assert full_path.exists()
        assert thumb_path.exists()
        assert full_path.read_bytes() == raw

        with PILImage.open(thumb_path) as thumb:
            assert max(thumb.size) <= 128

        assert not list(images_dir.glob("*.sync.tmp"))
        assert not list(thumbs_dir.glob("*.sync.tmp"))


# ---------------------------------------------------------------------------
# SyncSourceStore
# ---------------------------------------------------------------------------

class TestSyncSourceStore:
    def test_upsert_order_remove_and_persistence(self, tmp_path):
        path = tmp_path / "sync_sources.json"
        store = SyncSourceStore(path)
        assert store.list() == []

        store.upsert("http://10.0.0.1:8765/", label="Box 1", last_synced_at="2026-01-01T10:00:00+00:00")
        store.upsert("http://10.0.0.2:8765", label="Box 2", last_synced_at="2026-02-01T10:00:00+00:00")
        store.upsert("http://10.0.0.3:8765", label="Box 3")

        reloaded = SyncSourceStore(path)
        urls = [s.url for s in reloaded.list()]
        assert urls == [
            "http://10.0.0.2:8765",
            "http://10.0.0.1:8765",
            "http://10.0.0.3:8765",
        ]

        assert reloaded.remove("http://10.0.0.1:8765/") is True
        assert reloaded.remove("http://10.0.0.1:8765") is False
        assert [s.url for s in reloaded.list()] == [
            "http://10.0.0.2:8765",
            "http://10.0.0.3:8765",
        ]
        assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------------------
# Remote check progress helpers
# ---------------------------------------------------------------------------

class TestRemoteCheckProgress:
    def test_sum_remote_board_images(self):
        from backend.sync.service import _sum_remote_board_images

        assert _sum_remote_board_images([]) == 0
        assert _sum_remote_board_images([{"image_count": 3}, {"image_count": 7}]) == 10
        assert _sum_remote_board_images([{"image_count": 0}, {"image_count": 0}]) == 0
        # Missing or non-int image_count falls back to 0 (unknown total)
        assert _sum_remote_board_images([{"image_count": 3}, {}]) == 0
        assert _sum_remote_board_images([{"image_count": True}]) == 0
        assert _sum_remote_board_images([{"image_count": -1}]) == 0

    async def test_iter_board_images_invokes_on_page(self):
        pages_seen: list[tuple[int, int]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            offset = int(request.url.params["offset"])
            limit = int(request.url.params["limit"])
            all_items = [{"image_name": f"img_{i}.png"} for i in range(5)]
            return httpx.Response(
                200,
                json={"items": all_items[offset : offset + limit], "total": len(all_items)},
            )

        async def on_page(fetched: int, total: int) -> None:
            pages_seen.append((fetched, total))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = RemoteInstanceClient("http://remote:8765", client=http_client)
            items = await client.iter_board_images("board-1", page_size=2, on_page=on_page)

        assert len(items) == 5
        assert pages_seen == [(2, 5), (4, 5), (5, 5)]
