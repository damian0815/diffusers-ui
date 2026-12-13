"""Integration tests for the BSF backend service & static inspection API
(diffusers-ui-fmq.5).

Uses the shared ``client`` fixture (in-memory app, patched pipeline loader).
The GPU-facing ``_image_capture``/``_generate_capture`` seams are stubbed with
deterministic tokens; everything else runs for real.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from backend.bsf.checkpoint import save_bsf_checkpoint
from backend.bsf.model import BSFConfig, BlockSparseFeaturizer
from backend.bsf.service import BSFService
from backend.domain import ItemStatus, ModelEntry, QueueItem
from tests.conftest import make_params

RUN_ID = "testrun"
DIM = 16
NUM_BLOCKS = 8
BLOCK_DIM = 2
TOP_K = 3
GRID = (4, 3)  # (grid_h, grid_w) of the fake capture


def make_run_dir(bsf_dir: Path, with_index: bool = True) -> Path:
    torch.manual_seed(3)
    model = BlockSparseFeaturizer(
        BSFConfig(d=DIM, num_blocks=NUM_BLOCKS, block_dim=BLOCK_DIM, top_k=TOP_K)
    )
    run_dir = bsf_dir / RUN_ID
    stats = {
        "p99_norms": [1.0 + i * 0.1 for i in range(NUM_BLOCKS)],
        "activation_freq": [0.3] * NUM_BLOCKS,
        "explained_variance": 0.91,
        "dead_block_pct": 0.0,
    }
    save_bsf_checkpoint(
        run_dir,
        model,
        metadata={
            "model_base": "sana",
            "model_source": "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
            "target_layer": "transformer.transformer_blocks.1",
            "timestep_range": [0.3, 0.6],
        },
        stats=stats,
    )
    if with_index:
        thumbs = run_dir / "index" / "thumbs"
        thumbs.mkdir(parents=True)
        entries = []
        for i in range(2):
            name = f"b00000_{i}.jpg"
            Image.new("RGB", (48, 48), (i * 90, 30, 200)).save(thumbs / name, format="JPEG")
            entries.append(
                {
                    "thumb": f"index/thumbs/{name}",
                    "image_path": "/nowhere/img.png",
                    "patch_y": 1,
                    "patch_x": 2 + i,
                    "norm": 5.0 - i,
                    "direction": [1.0, 0.0],
                }
            )
        (run_dir / "index" / "top_patches.json").write_text(json.dumps({"0": entries}))
    return run_dir


def register_sana_model(client) -> str:
    registry = client._transport.app.state.registry
    entry = ModelEntry(
        key="sana-test-key",
        name="SANA Test",
        base="sana",
        source="fake/sana",
        source_type="hf_repo_id",
    )
    registry.add(entry)
    return entry.key


def fake_capture_factory(value_scale: float = 1.0):
    """Stand-in for the GPU capture: tokens [gh*gw, DIM] with fixed values."""

    def _fake(self, pipeline, image, req, target_layer, t):  # noqa: ANN001, ARG001
        gen = torch.Generator().manual_seed(5)
        tokens = torch.randn(GRID[0] * GRID[1], DIM, generator=gen) * value_scale
        return tokens, GRID[0], GRID[1], t, "aW1n"  # 4x3 grid, tiny fake b64 preview

    return _fake


def fake_generate_factory():
    def _fake(self, pipeline, req, target_layer, t):  # noqa: ANN001, ARG001
        gen = torch.Generator().manual_seed(6)
        tokens = torch.randn(GRID[0] * GRID[1], DIM, generator=gen)
        return tokens, GRID[0], GRID[1], 0.52, "Z2Vu"

    return _fake


# ---------------------------------------------------------------------------
# /runs
# ---------------------------------------------------------------------------


async def test_list_runs_empty_then_populated(client, tmp_path):
    res = await client.get("/api/v1/bsf/runs")
    assert res.status_code == 200
    assert res.json() == {"runs": []}

    make_run_dir(tmp_path / "bsf")
    res = await client.get("/api/v1/bsf/runs")
    runs = res.json()["runs"]
    assert len(runs) == 1
    run = runs[0]
    assert run["run_id"] == RUN_ID
    assert run["model_base"] == "sana"
    assert run["target_layer"] == "transformer.transformer_blocks.1"
    assert run["num_blocks"] == NUM_BLOCKS
    assert run["block_dim"] == BLOCK_DIM
    assert run["top_k"] == TOP_K
    assert run["explained_variance"] == pytest.approx(0.91)
    assert run["has_index"] is True


# ---------------------------------------------------------------------------
# patches + thumbnails
# ---------------------------------------------------------------------------


async def test_block_patches_and_thumbnail_serving(client, tmp_path):
    make_run_dir(tmp_path / "bsf")
    res = await client.get(f"/api/v1/bsf/runs/{RUN_ID}/blocks/0/patches")
    assert res.status_code == 200
    body = res.json()
    assert body["block_id"] == 0
    assert [p["norm"] for p in body["patches"]] == [5.0, 4.0]

    url = body["patches"][0]["thumb_url"]
    res = await client.get(url)
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/jpeg"

    import io

    with Image.open(io.BytesIO(res.content)) as served:
        served.load()
        assert served.format == "JPEG"


async def test_thumbnail_path_traversal_and_bad_suffix_rejected(client, tmp_path):
    run_dir = make_run_dir(tmp_path / "bsf")
    (run_dir / "index" / "thumbs" / "evil.png").write_bytes(b"not-jpeg")
    (run_dir / "secret.txt").write_text("nope")

    # Unknown run ids and every traversal shape must be 404 (never a file leak).
    for path in (
        f"/api/v1/bsf/runs/{RUN_ID}/thumbs/..%2Fsecret.txt",
        f"/api/v1/bsf/runs/{RUN_ID}/thumbs/../../etc/passwd",
        f"/api/v1/bsf/runs/{RUN_ID}/thumbs/evil.png",
        f"/api/v1/bsf/runs/{RUN_ID}/thumbs/..",
        "/api/v1/bsf/runs/other/thumbs/b00000_0.jpg",
    ):
        res = await client.get(path)
        assert res.status_code == 404, path


async def test_block_patches_unknown_block_or_run(client, tmp_path):
    make_run_dir(tmp_path / "bsf")
    res = await client.get(f"/api/v1/bsf/runs/{RUN_ID}/blocks/7/patches")
    assert res.status_code == 404
    res = await client.get("/api/v1/bsf/runs/nope/blocks/0/patches")
    assert res.status_code == 404


# ---------------------------------------------------------------------------
# GPU busy guard (locked epic policy: 409 + exact message)
# ---------------------------------------------------------------------------


async def test_inspect_rejected_when_worker_busy(client, tmp_path):
    make_run_dir(tmp_path / "bsf")
    model_key = register_sana_model(client)
    queue = client._transport.app.state.queue

    processing = QueueItem(params=make_params(model_key=model_key), status=ItemStatus.PROCESSING)
    pending = QueueItem(params=make_params(model_key=model_key), status=ItemStatus.PENDING)
    # Only _all_items (the guard's read path), never the deque — the live
    # worker task must not race on these.
    queue._all_items[processing.item_id] = processing
    queue._all_items[pending.item_id] = pending
    try:
        res = await client.post(
            "/api/v1/bsf/inspect",
            json={"run_id": RUN_ID, "model_key": model_key, "source": "generate", "prompt": "x"},
        )
        assert res.status_code == 409
        assert res.json()["detail"] == "Queue worker is busy — pause the queue to use BSF exploration."
    finally:
        queue._all_items.pop(processing.item_id)
        queue._all_items.pop(pending.item_id)


async def test_inspect_allowed_when_paused_with_pending(client, tmp_path, monkeypatch):
    make_run_dir(tmp_path / "bsf")
    model_key = register_sana_model(client)
    queue = client._transport.app.state.queue
    worker = client._transport.app.state.worker

    monkeypatch.setattr(BSFService, "_generate_capture", fake_generate_factory())
    worker.pause()
    item = QueueItem(params=make_params(model_key=model_key), status=ItemStatus.PENDING)
    queue._all_items[item.item_id] = item
    try:
        res = await client.post(
            "/api/v1/bsf/inspect",
            json={"run_id": RUN_ID, "model_key": model_key, "source": "generate", "prompt": "x"},
        )
        assert res.status_code == 200  # paused + pending is explicitly not busy
    finally:
        worker.resume()
        queue._all_items.pop(item.item_id)


# ---------------------------------------------------------------------------
# successful inspection
# ---------------------------------------------------------------------------


async def test_inspect_gallery_image_response_shape(client, tmp_path, monkeypatch):
    from backend.gallery.db import AsyncSessionLocal
    from backend.gallery.models import ImageRecord
    from backend.config import settings

    make_run_dir(tmp_path / "bsf")
    model_key = register_sana_model(client)

    settings.images_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (96, 72), (10, 200, 30)).save(settings.images_dir / "bsftest.jpg")
    async with AsyncSessionLocal() as session:
        session.add(ImageRecord(image_name="bsftest.jpg", prompt="a test cat", width=96, height=72))
        await session.commit()

    monkeypatch.setattr(BSFService, "_image_capture", fake_capture_factory())
    res = await client.post(
        "/api/v1/bsf/inspect",
        json={"run_id": RUN_ID, "model_key": model_key, "source": "gallery_image",
              "image_name": "bsftest.jpg", "top_n_blocks": 6},
    )
    assert res.status_code == 200, res.text
    body = res.json()

    n = GRID[0] * GRID[1]
    assert (body["grid_h"], body["grid_w"]) == GRID
    assert body["block_dim"] == BLOCK_DIM and body["top_k"] == TOP_K
    assert body["d"] == DIM and body["num_blocks"] == NUM_BLOCKS
    assert body["t_used"] == 0.5
    assert body["image_b64"] == "aW1n"
    assert body["session_id"]

    blocks = body["blocks"]
    assert 1 <= len(blocks) <= 6
    peaks = [b["peak_norm"] for b in blocks]
    assert peaks == sorted(peaks, reverse=True)  # sorted by peak desc
    for b in blocks:
        assert len(b["norms"]) == n
        assert len(b["directions"]) == n * BLOCK_DIM
        assert b["p99_norm"] == pytest.approx(1.0 + b["block_id"] * 0.1, abs=1e-3)
    assert body["blocks"][0]["activation_freq"] > 0

    ptb = body["patch_top_blocks"]
    assert ptb["per_patch"] == min(5, NUM_BLOCKS)
    assert len(ptb["block_ids"]) == n * ptb["per_patch"]
    for row in ptb["norms"]:
        assert row == sorted(row, reverse=True)

    # session cached for the future steering previews (fmq.6)
    service = client._transport.app.state.bsf_service
    session = service.get_session(body["session_id"])
    assert session is not None and session["run_id"] == RUN_ID
    assert session["tokens"].shape == (n, DIM)


async def test_inspect_generate_source_shape(client, tmp_path, monkeypatch):
    make_run_dir(tmp_path / "bsf")
    model_key = register_sana_model(client)
    monkeypatch.setattr(BSFService, "_generate_capture", fake_generate_factory())

    res = await client.post(
        "/api/v1/bsf/inspect",
        json={"run_id": RUN_ID, "model_key": model_key, "source": "generate",
              "prompt": "a cat", "seed": 9, "width": 1024, "height": 1024},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["source"] == "generate"
    assert body["t_used"] == 0.52
    assert body["image_b64"] == "Z2Vu"
    assert body["blocks"]


# ---------------------------------------------------------------------------
# validation errors
# ---------------------------------------------------------------------------


async def test_inspect_validation_errors(client, tmp_path):
    make_run_dir(tmp_path / "bsf")
    sana_key = register_sana_model(client)

    registry = client._transport.app.state.registry
    entry = ModelEntry(key="sdxl-test-key", name="SDXL Test", base="sdxl",
                       source="fake/sdxl", source_type="hf_repo_id")
    registry.add(entry)

    res = await client.post("/api/v1/bsf/inspect", json={"run_id": "ghost", "model_key": sana_key})
    assert res.status_code == 404
    res = await client.post("/api/v1/bsf/inspect", json={"run_id": RUN_ID, "model_key": "no-such-model"})
    assert res.status_code == 404
    res = await client.post("/api/v1/bsf/inspect", json={"run_id": RUN_ID, "model_key": "sdxl-test-key"})
    assert res.status_code == 422 and "sana" in res.json()["detail"]
    res = await client.post(
        "/api/v1/bsf/inspect",
        json={"run_id": RUN_ID, "model_key": sana_key, "source": "gallery_image", "image_name": "x.jpg"},
    )
    assert res.status_code == 404  # no gallery record for x.jpg
    res = await client.post(
        "/api/v1/bsf/inspect",
        json={"run_id": RUN_ID, "model_key": sana_key, "source": "uploaded_image"},  # no image_b64
    )
    assert res.status_code == 422


async def test_inspect_rejects_activation_dim_mismatch(client, tmp_path, monkeypatch):
    make_run_dir(tmp_path / "bsf")
    model_key = register_sana_model(client)
    from backend.config import settings

    settings.images_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), "gray").save(settings.images_dir / "dim.jpg")
    from backend.gallery.db import AsyncSessionLocal
    from backend.gallery.models import ImageRecord

    async with AsyncSessionLocal() as session:
        session.add(ImageRecord(image_name="dim.jpg", prompt="p", width=64, height=64))
        await session.commit()

    def wrong_dim(self, pipeline, image, req, target_layer, t):  # noqa: ANN001
        return torch.randn(12, DIM * 3), GRID[0], GRID[1], t, ""

    monkeypatch.setattr(BSFService, "_image_capture", wrong_dim)
    res = await client.post(
        "/api/v1/bsf/inspect",
        json={"run_id": RUN_ID, "model_key": model_key, "source": "gallery_image", "image_name": "dim.jpg"},
    )
    assert res.status_code == 422
    assert "16-dim" in res.json()["detail"]
