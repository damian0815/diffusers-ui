"""Unit tests for backend/gallery/service.py"""
import pytest
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from backend.gallery.db import Base
import backend.gallery.models  # noqa: F401
from backend.gallery.service import GalleryService, GalleryNotFoundError, ImageNotFoundError
from backend.domain import QueueItem, make_params


@pytest.fixture
async def service():
    """In-memory SQLite service instance — isolated per test."""
    from sqlalchemy.pool import StaticPool
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield GalleryService(session)
        await session.rollback()
    await engine.dispose()


def make_item(**overrides):
    return QueueItem(params=make_params(**overrides))


# ------------------------------------------------------------------
# Gallery CRUD
# ------------------------------------------------------------------

async def test_create_and_list_gallery(service):
    await service.create_gallery("Test Board")
    galleries = await service.list_galleries()
    assert any(g.name == "Test Board" for g in galleries)


async def test_get_gallery_by_board_id(service):
    g = await service.create_gallery("My Board")
    fetched = await service.get_gallery(g.board_id)
    assert fetched is not None
    assert fetched.name == "My Board"


async def test_get_nonexistent_gallery_returns_none(service):
    result = await service.get_gallery("does-not-exist")
    assert result is None


async def test_rename_gallery(service):
    g = await service.create_gallery("Old Name")
    await service.rename_gallery(g.board_id, "New Name")
    fetched = await service.get_gallery(g.board_id)
    assert fetched.name == "New Name"


async def test_rename_nonexistent_gallery_raises(service):
    with pytest.raises(GalleryNotFoundError):
        await service.rename_gallery("bad-id", "X")


async def test_delete_gallery(service):
    g = await service.create_gallery("To Delete")
    await service.delete_gallery(g.board_id)
    assert await service.get_gallery(g.board_id) is None


async def test_delete_nonexistent_gallery_raises(service):
    with pytest.raises(GalleryNotFoundError):
        await service.delete_gallery("bad-id")


# ------------------------------------------------------------------
# Image CRUD
# ------------------------------------------------------------------

async def test_record_image(service):
    g = await service.create_gallery("Board")
    item = make_item()
    record = await service.record_image(item, "img1.png", g.board_id, "my-model",
                                        request_serial_number=item.item_id)
    assert record.image_name == "img1.png"
    assert record.model_name == "my-model"
    assert record.prompt == item.params.prompt
    assert record.request_serial_number == item.item_id
    # The CFG-null choice is recorded for reproduction (diffusers-ui-gs7).
    assert record.null_conditioning == "trained"
    empty_item = make_item(null_conditioning="empty")
    empty_record = await service.record_image(empty_item, "img1b.png", g.board_id, "my-model")
    assert empty_record.null_conditioning == "empty"


async def test_get_image(service):
    g = await service.create_gallery("Board")
    item = make_item()
    await service.record_image(item, "img2.png", g.board_id, "model")
    record = await service.get_image("img2.png")
    assert record is not None
    assert record.image_name == "img2.png"


async def test_record_image_multi_reference_copies_and_serializes(service, tmp_path,
                                                                   monkeypatch):
    """diffusers-ui-2xi.5: extra references are copied into the img2img board
    like the primary source, and their copied names persist (JSON) in render
    order; the primary stays in source_image."""
    import json
    from PIL import Image
    from backend.config import settings
    monkeypatch.setattr(settings, "images_dir", tmp_path)
    for n in ("primary.png", "ref_a.png", "ref_b.png"):
        Image.new("RGB", (16, 16), "red").save(tmp_path / n)

    g = await service.create_gallery("Board")
    item = make_item(init_image="primary.png", reference_images=["ref_a.png", "ref_b.png"])
    record = await service.record_image(item, "out.png", g.board_id, "klein")

    assert record.source_image and record.source_image != "primary.png"
    refs = json.loads(record.reference_images)
    assert len(refs) == 2 and all(r.startswith("source_") for r in refs)
    assert all((tmp_path / r).exists() for r in refs)


async def test_record_image_no_references_stays_null(service, tmp_path, monkeypatch):
    from backend.config import settings
    monkeypatch.setattr(settings, "images_dir", tmp_path)
    g = await service.create_gallery("Board")
    record = await service.record_image(make_item(), "out2.png", g.board_id, "m")
    assert record.reference_images is None


async def test_get_nonexistent_image_returns_none(service):
    result = await service.get_image("nope.png")
    assert result is None


async def test_list_images_basic(service):
    g = await service.create_gallery("Board")
    for i in range(3):
        await service.record_image(make_item(), f"img{i}.png", g.board_id, "model")
    images = await service.list_images(g.board_id)
    assert len(images) == 3


async def test_list_images_ordered_by_request_serial_number(service):
    """
    Images recorded with explicit request_serial_number values must be
    returned in request_serial_number descending order regardless of the order
    they were recorded in.  This mirrors the real scenario where batch
    processing reorders items: items enqueued as A(1), B(2), C(3), D(4), E(5)
    may be recorded in batch order [A, C, D] then [B, E], but the gallery
    query must sort by request_serial_number DESC so that the full set reads
    as E, D, C, B, A (i.e. reverse-enqueue, which the frontend flips back to
    enqueue order).
    """
    g = await service.create_gallery("Board")

    # Simulate batch 1: process A(1), C(3), D(4) first
    await service.record_image(make_item(seed=1), "A.png", g.board_id, "model", request_serial_number=1)
    await service.record_image(make_item(seed=3), "C.png", g.board_id, "model", request_serial_number=3)
    await service.record_image(make_item(seed=4), "D.png", g.board_id, "model", request_serial_number=4)

    # Simulate batch 2: process B(2), E(5) later
    await service.record_image(make_item(seed=2), "B.png", g.board_id, "model", request_serial_number=2)
    await service.record_image(make_item(seed=5), "E.png", g.board_id, "model", request_serial_number=5)

    images = await service.list_images(g.board_id)
    names = [img.image_name for img in images]
    # Expected: request_serial_number DESC → 5(E), 4(D), 3(C), 2(B), 1(A)
    assert names == ["E.png", "D.png", "C.png", "B.png", "A.png"], f"got {names}"


async def test_list_images_none_request_serial_number_last(service):
    """
    Images whose request_serial_number is NULL must appear after any image
    with a non-NULL value, sorted by created_at DESC among themselves.
    """
    g = await service.create_gallery("Board")

    # Record two images with explicit serials
    await service.record_image(make_item(seed=1), "A.png", g.board_id, "model", request_serial_number=10)
    await service.record_image(make_item(seed=2), "B.png", g.board_id, "model", request_serial_number=20)

    # Record one image WITHOUT a serial (NULL)
    await service.record_image(make_item(seed=3), "C.png", g.board_id, "model")

    images = await service.list_images(g.board_id)
    names = [img.image_name for img in images]
    # request_serial_number DESC: B(20), A(10), then C(NULL) last
    assert names == ["B.png", "A.png", "C.png"], f"got {names}"


async def test_search_by_prompt(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(prompt="ocean sunset"), "img1.png", g.board_id, "model")
    await service.record_image(make_item(prompt="mountain fog"), "img2.png", g.board_id, "model")
    results = await service.list_images(g.board_id, search="ocean")
    assert len(results) == 1
    assert results[0].image_name == "img1.png"


async def test_list_image_names(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "img_a.png", g.board_id, "model")
    await service.record_image(make_item(), "img_b.png", g.board_id, "model")
    names = await service.list_image_names(g.board_id)
    assert "img_a.png" in names
    assert "img_b.png" in names


async def test_pagination(service):
    g = await service.create_gallery("Board")
    for i in range(10):
        await service.record_image(make_item(), f"img{i:02d}.png", g.board_id, "model")
    page1 = await service.list_images(g.board_id, offset=0, limit=5)
    page2 = await service.list_images(g.board_id, offset=5, limit=5)
    assert len(page1) == 5
    assert len(page2) == 5
    names_p1 = {i.image_name for i in page1}
    names_p2 = {i.image_name for i in page2}
    assert names_p1.isdisjoint(names_p2)


# ------------------------------------------------------------------
# Stars & Tags
# ------------------------------------------------------------------

async def test_star_image(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "img.png", g.board_id, "model")
    record = await service.set_starred("img.png", True)
    assert record.starred is True
    record = await service.set_starred("img.png", False)
    assert record.starred is False


async def test_star_nonexistent_raises(service):
    with pytest.raises(ImageNotFoundError):
        await service.set_starred("nope.png", True)


async def test_starred_only_filter(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "starred.png", g.board_id, "model")
    await service.record_image(make_item(), "plain.png", g.board_id, "model")
    await service.set_starred("starred.png", True)
    results = await service.list_images(g.board_id, starred_only=True)
    assert len(results) == 1
    assert results[0].image_name == "starred.png"


async def test_add_and_remove_tag(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "img.png", g.board_id, "model")
    record = await service.add_tag("img.png", "nature")
    assert any(t.name == "nature" for t in record.tags)
    record = await service.remove_tag("img.png", "nature")
    assert not any(t.name == "nature" for t in record.tags)


async def test_add_tag_to_nonexistent_raises(service):
    with pytest.raises(ImageNotFoundError):
        await service.add_tag("nope.png", "tag")


async def test_tag_shared_across_images(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "img1.png", g.board_id, "model")
    await service.record_image(make_item(), "img2.png", g.board_id, "model")
    await service.add_tag("img1.png", "shared")
    await service.add_tag("img2.png", "shared")
    r1 = await service.get_image("img1.png")
    r2 = await service.get_image("img2.png")
    assert any(t.name == "shared" for t in r1.tags)
    assert any(t.name == "shared" for t in r2.tags)


# ------------------------------------------------------------------
# Bookmarks & last-viewed
# ------------------------------------------------------------------

async def test_set_bookmarked_round_trip(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "img.png", g.board_id, "model")
    record = await service.set_bookmarked("img.png", True)
    assert record.bookmarked is True
    record = await service.set_bookmarked("img.png", False)
    assert record.bookmarked is False


async def test_set_bookmarked_nonexistent_raises(service):
    with pytest.raises(ImageNotFoundError):
        await service.set_bookmarked("nope.png", True)


async def test_list_bookmarked_images_scoped_and_ordered(service):
    g = await service.create_gallery("Board")
    other = await service.create_gallery("Other")
    await service.record_image(make_item(), "a.png", g.board_id, "model", request_serial_number=1)
    await service.record_image(make_item(), "b.png", g.board_id, "model", request_serial_number=5)
    await service.record_image(make_item(), "c.png", g.board_id, "model", request_serial_number=3)
    await service.record_image(make_item(), "d.png", other.board_id, "model", request_serial_number=9)
    await service.set_bookmarked("a.png", True)
    await service.set_bookmarked("b.png", True)
    await service.set_bookmarked("c.png", False)
    await service.set_bookmarked("d.png", True)  # other board — must not appear

    rows = await service.list_bookmarked_images(g.board_id)
    assert [r.image_name for r in rows] == ["b.png", "a.png"]  # serial desc


async def test_list_bookmarked_images_null_serial_last(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "with_serial.png", g.board_id, "model",
                               request_serial_number=1)
    await service.record_image(make_item(), "no_serial.png", g.board_id, "model")
    await service.set_bookmarked("with_serial.png", True)
    await service.set_bookmarked("no_serial.png", True)
    rows = await service.list_bookmarked_images(g.board_id)
    assert [r.image_name for r in rows] == ["with_serial.png", "no_serial.png"]


async def test_list_bookmarked_unknown_board_raises(service):
    with pytest.raises(GalleryNotFoundError):
        await service.list_bookmarked_images("bad-id")


async def test_set_last_image_sets_board_pointer(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "img.png", g.board_id, "model")
    record = await service.set_last_image("img.png")
    assert record is not None and record.image_name == "img.png"
    gallery = await service.get_gallery(g.board_id)
    assert gallery.last_image_name == "img.png"


async def test_set_last_image_replaces_pointer(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "one.png", g.board_id, "model")
    await service.record_image(make_item(), "two.png", g.board_id, "model")
    await service.set_last_image("one.png")
    await service.set_last_image("two.png")
    gallery = await service.get_gallery(g.board_id)
    assert gallery.last_image_name == "two.png"


async def test_set_last_image_without_gallery_returns_none(service):
    # record_image with an unknown board leaves gallery_id NULL
    await service.record_image(make_item(), "orphan.png", "no-such-board", "model")
    assert await service.set_last_image("orphan.png") is None


async def test_set_last_image_nonexistent_raises(service):
    with pytest.raises(ImageNotFoundError):
        await service.set_last_image("nope.png")


async def test_get_last_image_round_trip(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "img.png", g.board_id, "model")
    await service.set_last_image("img.png")
    record = await service.get_last_image(g.board_id)
    assert record is not None
    assert record.image_name == "img.png"


async def test_get_last_image_none_for_unknown_board_or_unset(service):
    assert await service.get_last_image("bad-id") is None
    g = await service.create_gallery("Board")
    assert await service.get_last_image(g.board_id) is None


async def test_get_last_image_stale_pointer(service):
    """Pointer that names an image no longer on the board → None, no write."""
    g = await service.create_gallery("Board")
    other = await service.create_gallery("Other")
    await service.record_image(make_item(), "img.png", g.board_id, "model")
    await service.set_last_image("img.png")
    # Simulate the image being reassigned behind the pointer's back.
    record = await service.get_image("img.png")
    record.gallery_id = other.id
    await service._session.flush()
    assert await service.get_last_image(g.board_id) is None
    # The pointer itself was not mutated (GET-like).
    gallery = await service.get_gallery(g.board_id)
    assert gallery.last_image_name == "img.png"


async def test_delete_last_viewed_image_clears_pointer(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "img.png", g.board_id, "model")
    await service.set_last_image("img.png")
    await service.delete_image("img.png")
    gallery = await service.get_gallery(g.board_id)
    assert gallery.last_image_name is None


async def test_delete_other_image_keeps_pointer(service):
    g = await service.create_gallery("Board")
    await service.record_image(make_item(), "keep.png", g.board_id, "model")
    await service.record_image(make_item(), "gone.png", g.board_id, "model")
    await service.set_last_image("keep.png")
    await service.delete_image("gone.png")
    gallery = await service.get_gallery(g.board_id)
    assert gallery.last_image_name == "keep.png"


async def test_move_image_clears_source_pointer_bookmark_survives(service):
    g = await service.create_gallery("Board")
    target = await service.create_gallery("Target")
    await service.record_image(make_item(), "img.png", g.board_id, "model",
                               request_serial_number=2)
    await service.set_bookmarked("img.png", True)
    await service.set_last_image("img.png")

    moved = await service.move_images(["img.png"], target.board_id)
    assert moved == 1

    source = await service.get_gallery(g.board_id)
    assert source.last_image_name is None
    # The bookmark flag travelled with the row.
    assert [r.image_name for r in await service.list_bookmarked_images(target.board_id)] == ["img.png"]
    assert await service.list_bookmarked_images(g.board_id) == []


async def test_move_keeps_pointer_when_not_last_viewed(service):
    g = await service.create_gallery("Board")
    target = await service.create_gallery("Target")
    await service.record_image(make_item(), "stay.png", g.board_id, "model")
    await service.record_image(make_item(), "go.png", g.board_id, "model")
    await service.set_last_image("stay.png")
    await service.move_images(["go.png"], target.board_id)
    source = await service.get_gallery(g.board_id)
    assert source.last_image_name == "stay.png"


