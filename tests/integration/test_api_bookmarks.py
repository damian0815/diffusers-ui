"""Integration tests for gallery bookmark + last-viewed API routes.

Seeds images as raw ORM rows through the patched test session factory
(same pattern as test_api_compare.py) — there is no image-creation API
short of running the pipeline.
"""
from __future__ import annotations

import backend.gallery.db as gallery_db


async def create_board(client, name: str) -> str:
    resp = await client.post(f"/api/v1/boards/?board_name={name}")
    assert resp.status_code == 200
    return resp.json()["board_id"]


async def seed_image(board_id: str, image_name: str, **cols) -> None:
    from backend.gallery.models import Gallery, ImageRecord

    async with gallery_db.AsyncSessionLocal() as session:
        gallery_id = (
            await session.execute(
                Gallery.__table__.select().where(Gallery.board_id == board_id)
            )
        ).first().id
        session.add(ImageRecord(image_name=image_name, gallery_id=gallery_id, **cols))
        await session.commit()


async def bookmark(client, image_name: str, value: bool):
    return await client.patch(
        f"/api/v1/images/i/{image_name}/bookmark?bookmarked={str(value).lower()}"
    )


# ---------------------------------------------------------------------------
# PATCH /i/{name}/bookmark
# ---------------------------------------------------------------------------

async def test_bookmark_toggle_round_trip(client):
    board = await create_board(client, "A")
    await seed_image(board, "img.png", prompt="p", request_serial_number=1)

    resp = await bookmark(client, "img.png", True)
    assert resp.status_code == 200
    assert resp.json()["bookmarked"] is True

    # Visible in metadata and in the paginated list.
    meta = (await client.get("/api/v1/images/i/img.png/metadata")).json()
    assert meta["bookmarked"] is True
    items = (await client.get(f"/api/v1/images/?board_id={board}")).json()["items"]
    assert items[0]["bookmarked"] is True

    resp = await bookmark(client, "img.png", False)
    assert resp.json()["bookmarked"] is False


async def test_bookmark_missing_image_404(client):
    resp = await bookmark(client, "nope.png", True)
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /bookmarks
# ---------------------------------------------------------------------------

async def test_bookmarks_empty_board(client):
    board = await create_board(client, "A")
    resp = await client.get(f"/api/v1/images/bookmarks?board_id={board}")
    assert resp.status_code == 200
    assert resp.json() == {"last_viewed": None, "items": []}


async def test_bookmarks_scoped_to_board_and_ordered(client):
    board_a = await create_board(client, "A")
    board_b = await create_board(client, "B")
    await seed_image(board_a, "a1.png", request_serial_number=1)
    await seed_image(board_a, "a2.png", request_serial_number=5)
    await seed_image(board_a, "a3.png", request_serial_number=3)
    await seed_image(board_b, "b1.png", request_serial_number=9)
    for name in ("a1.png", "a2.png", "b1.png"):
        assert (await bookmark(client, name, True)).status_code == 200

    data = (await client.get(f"/api/v1/images/bookmarks?board_id={board_a}")).json()
    # Only board A's bookmarks, serial desc.
    assert [i["image_name"] for i in data["items"]] == ["a2.png", "a1.png"]
    assert data["last_viewed"] is None


async def test_bookmarks_unknown_board_404(client):
    resp = await client.get("/api/v1/images/bookmarks?board_id=does-not-exist")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# PUT /i/{name}/last-viewed + interaction with GET /bookmarks
# ---------------------------------------------------------------------------

async def test_last_viewed_set_replace_and_read(client):
    board = await create_board(client, "A")
    await seed_image(board, "one.png", prompt="first", request_serial_number=1)
    await seed_image(board, "two.png", prompt="second", request_serial_number=2)

    resp = await client.put("/api/v1/images/i/one.png/last-viewed")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["image_name"] == "one.png"
    assert payload["board_id"] == board
    assert payload["prompt"] == "first"  # carries metadata for the dropdown row

    data = (await client.get(f"/api/v1/images/bookmarks?board_id={board}")).json()
    assert data["last_viewed"]["image_name"] == "one.png"

    # A second PUT replaces the pointer — only the newest sticks.
    await client.put("/api/v1/images/i/two.png/last-viewed")
    data = (await client.get(f"/api/v1/images/bookmarks?board_id={board}")).json()
    assert data["last_viewed"]["image_name"] == "two.png"


async def test_last_viewed_missing_image_404(client):
    resp = await client.put("/api/v1/images/i/nope.png/last-viewed")
    assert resp.status_code == 404


async def test_last_viewed_image_without_board_returns_null_board_id(client):
    """An image that lives on no board still gets 200 with board_id: null."""
    from backend.gallery.models import ImageRecord

    async with gallery_db.AsyncSessionLocal() as session:
        session.add(ImageRecord(image_name="orphan.png", gallery_id=None))
        await session.commit()

    resp = await client.put("/api/v1/images/i/orphan.png/last-viewed")
    assert resp.status_code == 200
    assert resp.json()["board_id"] is None


async def test_last_viewed_survives_when_also_bookmarked(client):
    """Contract: the last-viewed image may also be bookmarked; it appears in
    both places of the payload (client de-duplicates)."""
    board = await create_board(client, "A")
    await seed_image(board, "img.png", request_serial_number=1)
    await bookmark(client, "img.png", True)
    await client.put("/api/v1/images/i/img.png/last-viewed")

    data = (await client.get(f"/api/v1/images/bookmarks?board_id={board}")).json()
    assert data["last_viewed"]["image_name"] == "img.png"
    assert [i["image_name"] for i in data["items"]] == ["img.png"]


async def test_delete_last_viewed_image_clears_pointer(client):
    board = await create_board(client, "A")
    await seed_image(board, "img.png", request_serial_number=1)
    await client.put("/api/v1/images/i/img.png/last-viewed")

    resp = await client.delete("/api/v1/images/i/img.png")
    assert resp.status_code == 200
    data = (await client.get(f"/api/v1/images/bookmarks?board_id={board}")).json()
    assert data["last_viewed"] is None


async def test_move_clears_source_pointer_bookmark_follows_image(client):
    board_a = await create_board(client, "A")
    board_b = await create_board(client, "B")
    await seed_image(board_a, "img.png", request_serial_number=1)
    await bookmark(client, "img.png", True)
    await client.put("/api/v1/images/i/img.png/last-viewed")

    resp = await client.post("/api/v1/images/move", json={
        "image_names": ["img.png"],
        "source_board_id": board_a,
        "target_board_id": board_b,
    })
    assert resp.status_code == 200

    source = (await client.get(f"/api/v1/images/bookmarks?board_id={board_a}")).json()
    assert source["last_viewed"] is None
    assert source["items"] == []

    target = (await client.get(f"/api/v1/images/bookmarks?board_id={board_b}")).json()
    assert [i["image_name"] for i in target["items"]] == ["img.png"]
