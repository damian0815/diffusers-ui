"""Integration tests for /api/v1/images/* endpoints."""
import pytest
from pathlib import Path
from PIL import Image as PILImage


async def create_board(client, name="Test Board") -> str:
    resp = await client.post(f"/api/v1/boards/?board_name={name}")
    assert resp.status_code == 200
    return resp.json()["board_id"]


@pytest.mark.asyncio
async def test_list_images_empty_board(client):
    board_id = await create_board(client)
    resp = await client.get(f"/api/v1/images/?board_id={board_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["items"], list)
    assert len(data["items"]) == 0


@pytest.mark.asyncio
async def test_list_image_names_empty(client):
    board_id = await create_board(client)
    resp = await client.get(f"/api/v1/images/names?board_id={board_id}")
    assert resp.status_code == 200
    assert "image_names" in resp.json()
    assert resp.json()["image_names"] == []


@pytest.mark.asyncio
async def test_get_nonexistent_image_full_returns_404(client):
    resp = await client.get("/api/v1/images/i/nonexistent.png/full")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_get_nonexistent_thumbnail_returns_404(client):
    resp = await client.get("/api/v1/images/i/nonexistent.png/thumbnail")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_get_nonexistent_metadata_returns_404(client):
    resp = await client.get("/api/v1/images/i/nonexistent.png/metadata")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_star_nonexistent_image_returns_404(client):
    resp = await client.patch("/api/v1/images/i/nonexistent.png/star?starred=true")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_full_image_served(client, tmp_path, monkeypatch):
    """Create a real image file and serve it via the API."""
    from backend.config import settings
    img_path = settings.images_dir / "test_img.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (64, 64), "red").save(img_path)

    resp = await client.get("/api/v1/images/i/test_img.png/full")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/")


@pytest.mark.asyncio
async def test_media_type_matches_extension(client):
    """Legacy .png files and new .jpg files each get the right MIME type."""
    from backend.config import settings
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (64, 64), "red").save(settings.images_dir / "legacy.png")
    PILImage.new("RGB", (64, 64), "red").save(settings.images_dir / "new.jpg")

    resp = await client.get("/api/v1/images/i/legacy.png/full")
    assert resp.headers["content-type"] == "image/png"
    resp = await client.get("/api/v1/images/i/new.jpg/full")
    assert resp.headers["content-type"] == "image/jpeg"


async def _seed_image(board_id: str, image_name: str, **cols) -> None:
    import backend.gallery.db as gallery_db
    from backend.gallery.models import Gallery, ImageRecord

    async with gallery_db.AsyncSessionLocal() as session:
        gallery_id = (
            await session.execute(
                Gallery.__table__.select().where(Gallery.board_id == board_id)
            )
        ).first().id
        session.add(ImageRecord(image_name=image_name, gallery_id=gallery_id, **cols))
        await session.commit()


@pytest.mark.asyncio
async def test_global_prompt_search_spans_boards_and_returns_board_metadata(client):
    """GET /api/v1/images/search searches prompts across all boards and includes board_id/board_name."""
    b1 = await create_board(client, "Landscapes")
    b2 = await create_board(client, "Portraits")
    await _seed_image(b1, "sun1.png", prompt="Golden sunset over ocean", negative_prompt="blur",
                      request_serial_number=10, model_name="Model A")
    await _seed_image(b2, "sun2.png", prompt="Portrait in SUNSET light", negative_prompt="",
                      request_serial_number=20, model_name="Model B", starred=True)
    await _seed_image(b1, "neg_only.png", prompt="Snowy mountain", negative_prompt="sunset",
                      request_serial_number=30, model_name="Model A")

    resp = await client.get("/api/v1/images/search?q=sunset")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    assert [i["image_name"] for i in data["items"]] == ["sun2.png", "sun1.png"]
    assert data["items"][0]["board_id"] == b2
    assert data["items"][0]["board_name"] == "Portraits"
    assert data["items"][1]["board_id"] == b1
    assert data["items"][1]["board_name"] == "Landscapes"


@pytest.mark.asyncio
async def test_global_prompt_search_blank_and_pagination(client):
    """Blank query returns empty; offset/limit paginate matching results."""
    b1 = await create_board(client, "Alpha")
    await _seed_image(b1, "c1.png", prompt="tabby cat", request_serial_number=1)
    await _seed_image(b1, "c2.png", prompt="black cat", request_serial_number=2)
    await _seed_image(b1, "c3.png", prompt="calico cat", request_serial_number=3)

    blank = await client.get("/api/v1/images/search?q=%20%20")
    assert blank.status_code == 200
    assert blank.json() == {"total": 0, "offset": 0, "limit": 50, "items": []}

    page1 = await client.get("/api/v1/images/search?q=cat&offset=0&limit=2")
    assert page1.status_code == 200
    assert page1.json()["total"] == 3
    assert [i["image_name"] for i in page1.json()["items"]] == ["c3.png", "c2.png"]

    page2 = await client.get("/api/v1/images/search?q=cat&offset=2&limit=2")
    assert page2.status_code == 200
    assert page2.json()["total"] == 3
    assert [i["image_name"] for i in page2.json()["items"]] == ["c1.png"]


@pytest.mark.asyncio
async def test_delete_hero_image_replaces_with_next_latest_in_event_and_response(client, monkeypatch):
    """Deleting a board's hero (latest) image reports the next most recent image as latest_image."""
    from datetime import datetime, timedelta

    board_id = await create_board(client, "Heroes")
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    await _seed_image(board_id, "older.png", created_at=t0)
    await _seed_image(board_id, "newer.png", created_at=t0 + timedelta(seconds=10))

    events = []

    async def capture_event(event_type, data):
        events.append((event_type, data))

    monkeypatch.setattr(client._transport.app.state.broadcaster, "broadcast_event", capture_event)

    # Deleting the current hero image promotes the next latest image
    resp = await client.delete("/api/v1/images/i/newer.png")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"deleted": "newer.png", "board_id": board_id, "latest_image": "older.png"}
    assert events[-1] == (
        "image_deleted",
        {
            "image_name": "newer.png",
            "board_id": board_id,
            "latest_image": "older.png",
            "latest_image_name": "older.png",
        },
    )

    # Deleting the last remaining image clears latest_image to None
    resp2 = await client.delete("/api/v1/images/i/older.png")
    assert resp2.status_code == 200
    assert resp2.json() == {"deleted": "older.png", "board_id": board_id, "latest_image": None}
    assert events[-1][1]["latest_image"] is None
    assert events[-1][1]["latest_image_name"] is None


@pytest.mark.asyncio
async def test_move_hero_image_updates_source_and_target_latest_image(client, monkeypatch):
    """Moving the hero image out of a board broadcasts updated latest_image for both boards."""
    from datetime import datetime, timedelta

    src = await create_board(client, "Source")
    dst = await create_board(client, "Dest")
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    await _seed_image(src, "s_old.png", created_at=t0)
    await _seed_image(src, "s_hero.png", created_at=t0 + timedelta(seconds=10))

    events = []

    async def capture_event(event_type, data):
        events.append((event_type, data))

    monkeypatch.setattr(client._transport.app.state.broadcaster, "broadcast_event", capture_event)

    resp = await client.post("/api/v1/images/move", json={
        "image_names": ["s_hero.png"],
        "source_board_id": src,
        "target_board_id": dst,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_latest_image"] == "s_old.png"
    assert body["target_latest_image"] == "s_hero.png"
    assert events[-1][0] == "images_moved"
    assert events[-1][1]["source_latest_image"] == "s_old.png"
    assert events[-1][1]["target_latest_image"] == "s_hero.png"


@pytest.mark.asyncio
async def test_star_and_unstar_image(client):
    """PATCH /api/v1/images/i/{name}/star toggles starred and persists it."""
    board_id = await create_board(client, "Stars")
    await _seed_image(board_id, "star_me.png", starred=False)

    r1 = await client.patch("/api/v1/images/i/star_me.png/star?starred=true")
    assert r1.status_code == 200
    assert r1.json()["starred"] is True

    r2 = await client.patch("/api/v1/images/i/star_me.png/star?starred=false")
    assert r2.status_code == 200
    assert r2.json()["starred"] is False



