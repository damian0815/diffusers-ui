"""Multi-reference editing end-to-end (diffusers-ui-2xi.5).

FLUX.2 Klein's __call__ reads ``image=[ref1, ref2, …]`` as MULTIPLE conditioning
references for one generation. Coverage here (worker kwargs live in
test_modern_bases.test_reference_edit_call_contract):

  * enqueue_batch validation: references are 422 unless the model's base uses
    the "reference_edit" img2img mode AND a primary init_image is present; the
    queue item dict echoes reference_images.
  * completed render → gallery metadata returns the persisted (copied)
    reference names in order, and the copies exist on disk (survive cleanup).
"""
import asyncio

import pytest

from PIL import Image as PILImage

from backend.config import settings

# ContractPipeline + modern_client are the spec-driven fakes from the modern
# base contract suite; importing a fixture into a module namespace registers it
# for these tests (same pattern as tests.conftest imports elsewhere).
from tests.integration.test_modern_bases import (  # noqa: F401
    ContractPipeline,
    _wait_status,
    modern_client,
)


async def _install(client, name: str, base: str) -> str:
    resp = await client.post(
        f"/api/v2/models/install?source=org/{base}",
        json={"name": name, "base": base, "source_type": "hf_repo_id"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["key"]


def _batch(key: str, **over) -> dict:
    batch = {
        "prompt": "edit the scene", "negative_prompt": "", "seed": 5,
        "width": 512, "height": 512, "steps": 2, "cfg": 1.0,
        "cfg_rescale_multiplier": 0.0, "model_key": key,
        "board_id": "test_board", "count": 1,
    }
    batch.update(over)
    return batch


# ── API validation ──────────────────────────────────────────────────────────

async def test_references_accepted_on_reference_edit_base(client):
    key = await _install(client, "Klein refs", "flux2_klein")
    resp = await client.post("/api/v1/queue/default/enqueue_batch",
                             json={"batch": _batch(
                                 key, init_image="primary.png",
                                 reference_images=["extra_a.png", "extra_b.png"])})
    assert resp.status_code == 200, resp.text
    item = resp.json()["items"][0]
    assert item["reference_images"] == ["extra_a.png", "extra_b.png"]
    assert item["init_image"] == "primary.png"


async def test_references_rejected_without_primary(client):
    key = await _install(client, "Klein no primary", "flux2_klein")
    resp = await client.post("/api/v1/queue/default/enqueue_batch",
                             json={"batch": _batch(
                                 key, reference_images=["extra.png"])})
    assert resp.status_code == 422
    assert "init_image" in resp.json()["detail"]


async def test_references_rejected_on_non_reference_base(client):
    """sd-1 is img2img "native": one edit source, no multi-reference."""
    key = await _install(client, "SD one", "sd-1")
    resp = await client.post("/api/v1/queue/default/enqueue_batch",
                             json={"batch": _batch(
                                 key, init_image="primary.png",
                                 strength=0.6, reference_images=["extra.png"])})
    assert resp.status_code == 422
    assert "reference" in resp.json()["detail"]

    # img2img-less bases reject too (zimage)
    zkey = await _install(client, "Z", "zimage")
    resp = await client.post("/api/v1/queue/default/enqueue_batch",
                             json={"batch": _batch(
                                 zkey, init_image="primary.png",
                                 reference_images=["extra.png"])})
    assert resp.status_code == 422


# ── render → gallery metadata round-trip ────────────────────────────────────

async def test_reference_images_persist_and_serve(modern_client):  # noqa: F811
    client, _pipelines = modern_client

    key = await _install(client, "Klein e2e", "flux2_klein")

    settings.images_dir.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (64, 48), "red").save(settings.images_dir / "primary.png")
    PILImage.new("RGB", (48, 64), "blue").save(settings.images_dir / "extra.png")

    item_id = (await client.post("/api/v1/queue/default/enqueue_batch",
                                 json={"batch": _batch(
                                     key, init_image="primary.png",
                                     reference_images=["extra.png"])})
               ).json()["items"][0]["item_id"]
    assert await _wait_status(client, item_id, ("completed",)) == "completed"

    out = (await client.get(f"/api/v1/queue/default/i/{item_id}")).json()
    image_name = out["output_image_name"]
    # The item flips to completed before the gallery write commits — poll.
    for _ in range(100):
        r = await client.get(f"/api/v1/images/i/{image_name}/metadata")
        if r.status_code == 200:
            meta = r.json()
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail(f"metadata for {image_name} never appeared ({r.status_code})")

    # primary recorded as source_image, extras as the JSON list — all COPIED
    # onto the img2img board (source_* filenames, distinct from the originals).
    assert meta["source_image"] and meta["source_image"] != "primary.png"
    assert len(meta["reference_images"]) == 1
    ref = meta["reference_images"][0]
    assert ref != "extra.png" and ref.startswith("source_")
    assert (settings.images_dir / ref).exists()
