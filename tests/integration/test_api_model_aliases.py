"""Integration tests for model aliasing across Models API, Queue API, Sync, and Gallery."""
from __future__ import annotations

import pytest
from sqlalchemy import select

from backend.gallery.models import Gallery, ImageRecord
from backend.sync.storage import import_image_record


@pytest.mark.asyncio
async def test_install_patch_and_resolve_model_aliases(client):
    install = await client.post(
        "/api/v2/models/install?source=/local/zimage",
        json={
            "name": "Z-Image Turbo",
            "base": "zimage",
            "source_type": "local_path",
            "aliases": ["zimage", "foreign-uuid-123"],
            "hf_id": "Tongyi-MAI/Z-Image-Turbo",
            "remote_sources": {
                "gpu-box-1": "/mnt/models/zimage-turbo",
            },
        },
    )
    assert install.status_code == 200
    data = install.json()
    key = data["key"]
    assert data["aliases"] == ["zimage", "foreign-uuid-123"]
    assert data["hf_id"] == "Tongyi-MAI/Z-Image-Turbo"
    assert data["effective_hf_id"] == "Tongyi-MAI/Z-Image-Turbo"
    assert data["remote_sources"] == {
        "gpu-box-1": {"source": "/mnt/models/zimage-turbo", "source_type": "local_path"}
    }

    # Resolve by UUID, alias, human name, HF ID, and source path
    for ref in (
        key,
        "zimage",
        "ZIMAGE",
        "foreign-uuid-123",
        "Z-Image Turbo",
        "Tongyi-MAI/Z-Image-Turbo",
        "/local/zimage",
    ):
        r = await client.get("/api/v2/models/resolve", params={"ref": ref})
        assert r.status_code == 200, f"failed to resolve {ref!r}"
        assert r.json()["key"] == key

    missing = await client.get("/api/v2/models/resolve", params={"ref": "nope"})
    assert missing.status_code == 404

    # PATCH updates aliases, hf_id, and remote_sources
    patch = await client.patch(
        f"/api/v2/models/{key}",
        json={
            "aliases": ["zt"],
            "hf_id": "",
            "remote_sources": {
                "gpu-box-2": {"source": "Tongyi-MAI/Z-Image-Turbo", "source_type": "hf_repo_id"},
            },
        },
    )
    assert patch.status_code == 200
    updated = patch.json()
    assert updated["aliases"] == ["zt"]
    assert updated["hf_id"] is None
    assert updated["remote_sources"] == {
        "gpu-box-2": {"source": "Tongyi-MAI/Z-Image-Turbo", "source_type": "hf_repo_id"}
    }


@pytest.mark.asyncio
async def test_alias_conflict_returns_409(client):
    r1 = await client.post(
        "/api/v2/models/install?source=org/m1",
        json={"name": "M1", "base": "sd-1", "aliases": ["my-alias"]},
    )
    assert r1.status_code == 200

    # Conflict at install time
    r2 = await client.post(
        "/api/v2/models/install?source=org/m2",
        json={"name": "M2", "base": "sd-1", "aliases": ["MY-ALIAS"]},
    )
    assert r2.status_code == 409

    # Conflict at PATCH time
    r3 = await client.post(
        "/api/v2/models/install?source=org/m3",
        json={"name": "M3", "base": "sd-1"},
    )
    assert r3.status_code == 200
    key3 = r3.json()["key"]
    p = await client.patch(f"/api/v2/models/{key3}", json={"aliases": ["my-alias"]})
    assert p.status_code == 409


@pytest.mark.asyncio
async def test_enqueue_batch_resolves_alias_name_and_hf_id(client):
    install = await client.post(
        "/api/v2/models/install?source=/local/sdxl",
        json={
            "name": "My Pretty SDXL",
            "base": "sdxl",
            "source_type": "local_path",
            "aliases": ["sdxl-fast"],
            "hf_id": "stabilityai/stable-diffusion-xl-base-1.0",
        },
    )
    assert install.status_code == 200
    canonical_key = install.json()["key"]

    for ref in ("sdxl-fast", "My Pretty SDXL", "stabilityai/stable-diffusion-xl-base-1.0"):
        resp = await client.post(
            "/api/v1/queue/default/enqueue_batch",
            json={
                "batch": {
                    "prompt": f"test via {ref}",
                    "model_key": ref,
                    "width": 512,
                    "height": 512,
                    "steps": 10,
                    "cfg": 7.0,
                }
            },
        )
        assert resp.status_code == 200, resp.text
        items = resp.json()["items"]
        assert len(items) == 1
        assert items[0]["model_key"] == canonical_key
        assert items[0]["model_name"] == "My Pretty SDXL"


@pytest.mark.asyncio
async def test_sync_import_and_comparison_models_resolve_aliases(client):
    import backend.gallery.db as gallery_db

    install = await client.post(
        "/api/v2/models/install?source=Tongyi-MAI/Z-Image-Turbo",
        json={
            "name": "Z-Image Turbo",
            "base": "zimage",
            "source_type": "hf_repo_id",
            "aliases": ["remote-uuid-aaa"],
        },
    )
    assert install.status_code == 200
    canonical_key = install.json()["key"]
    registry = client._transport.app.state.registry

    board = await client.post("/api/v1/boards/?board_name=Synced")
    assert board.status_code == 200
    board_id = board.json()["board_id"]

    async with gallery_db.AsyncSessionLocal() as db_session:
        gallery_id = (
            await db_session.execute(
                select(Gallery.id).where(Gallery.board_id == board_id)
            )
        ).scalar_one()

        # 1. Sync import matches foreign UUID via alias -> canonicalized on insert
        inserted = await import_image_record(
            db_session,
            gallery_id,
            {
                "image_name": "synced_alias.png",
                "prompt": "hello",
                "model_key": "remote-uuid-aaa",
                "model_name": "Remote Box Name",
            },
            model_registry=registry,
        )
        assert inserted is True

        # 2. Sync import matches by human-readable model_name when UUID is unknown
        inserted2 = await import_image_record(
            db_session,
            gallery_id,
            {
                "image_name": "synced_name.png",
                "prompt": "hello 2",
                "model_key": "unknown-foreign-uuid",
                "model_name": "Z-Image Turbo",
            },
            model_registry=registry,
        )
        assert inserted2 is True

        # 3. Pre-existing orphan row (inserted before alias existed) folds into comparison_models
        db_session.add(
            ImageRecord(
                image_name="legacy_orphan.png",
                gallery_id=gallery_id,
                prompt="legacy",
                model_key="remote-uuid-aaa",
                model_name="Old Remote Name",
            )
        )
        await db_session.commit()

        res = await db_session.execute(
            select(ImageRecord).where(
                ImageRecord.image_name.in_(["synced_alias.png", "synced_name.png"])
            )
        )
        rows = {r.image_name: r for r in res.scalars().all()}
        assert rows["synced_alias.png"].model_key == canonical_key
        assert rows["synced_alias.png"].model_name == "Z-Image Turbo"
        assert rows["synced_name.png"].model_key == canonical_key
        assert rows["synced_name.png"].model_name == "Z-Image Turbo"

    comp = await client.get("/api/v1/images/comparison_models")
    assert comp.status_code == 200
    models = comp.json()["models"]
    z_rows = [m for m in models if m["model_key"] == canonical_key]
    assert len(z_rows) == 1
    assert z_rows[0]["image_count"] == 3
    assert all(m["model_key"] != "remote-uuid-aaa" for m in models)
