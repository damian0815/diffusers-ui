"""Unit tests for the Stage-2 BSF trainer & top-patch indexer (diffusers-ui-fmq.4).

CPU-only: a synthetic block-sparse low-rank dataset is written in the exact
harvest shard schema, then trained and indexed against.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from backend.bsf.checkpoint import load_bsf_checkpoint
from backend.bsf.indexer import index_top_patches
from backend.bsf.trainer import BSFTrainConfig, ShardActivationDataset, train_bsf

# Synthetic dataset shape (kept tiny for CPU speed; structure mirrors SANA).
DIM = 64
NUM_BLOCKS = 32
BLOCK_DIM = 2
TOP_K = 4
NUM_VECTORS = 2400
GRID = 4          # 4x4 patch grid over 128px squares
RESOLUTION = 128


# ---------------------------------------------------------------------------
# Fixture: harvest dir built from a ground-truth block-sparse generator
# ---------------------------------------------------------------------------


def make_harvest_dir(
    root: Path,
    num_vectors: int = NUM_VECTORS,
    d: int = DIM,
    num_blocks: int = NUM_BLOCKS,
    block_dim: int = BLOCK_DIM,
    top_k: int = TOP_K,
    num_images: int = 4,
    seed: int = 0,
) -> Path:
    """Sharded dataset whose vectors are exactly ``top_k``-sparse in a known
    block-orthonormal dictionary => a BSF of matching size can reach near-1
    explained variance."""
    torch.manual_seed(seed)
    harvest = root / "harvest"
    harvest.mkdir(parents=True, exist_ok=True)

    # Ground-truth decoder: orthonormal rows per block.
    d_true = torch.randn(num_blocks, block_dim, d)
    d_true = torch.linalg.qr(d_true.transpose(1, 2)).Q.transpose(1, 2)  # [G, b, d]
    mu = torch.randn(d) * 0.5
    d_true = d_true.flatten(0, 1)

    x = mu.expand(num_vectors, d).clone()
    block_of_atom = torch.arange(num_blocks * block_dim) // block_dim
    for start in range(0, num_vectors, 512):
        n = min(512, num_vectors - start)
        blocks = torch.stack([torch.randperm(num_blocks)[:top_k] for _ in range(n)])  # [n, k]
        z = torch.zeros(n, num_blocks, block_dim)
        mag = torch.rand(n, top_k, 1) * 3.0 + 0.5
        dirs = torch.nn.functional.normalize(torch.randn(n, top_k, block_dim), dim=-1)
        z.scatter_(1, blocks.unsqueeze(-1).expand(-1, -1, block_dim), mag * dirs)
        x[start : start + n] += z.flatten(1) @ d_true

    # Source images the indexer crops thumbnails from.
    images = []
    for i in range(num_images):
        arr = (torch.rand(RESOLUTION, RESOLUTION, 3) * 255).to(torch.uint8).numpy()
        p = root / f"img_{i}.png"
        Image.fromarray(arr).save(p)
        images.append(str(p))

    shards = []
    per_shard = (num_vectors + 1) // 2
    for s in range(2):
        sl = slice(s * per_shard, min((s + 1) * per_shard, num_vectors))
        n = sl.stop - sl.start
        save_file(
            {
                "activations": x[sl].half(),
                "image_idx": torch.arange(n) % num_images + sl.start % num_images,
                "patch_y": (torch.arange(n) * 7 + s) % GRID,
                "patch_x": (torch.arange(n) * 5 + s) % GRID,
                "timestep": torch.full((n,), 0.45),
            },
            harvest / f"shard_{s:05d}.safetensors",
        )
        shards.append(f"shard_{s:05d}.safetensors")

    (harvest / "metadata.json").write_text(
        json.dumps(
            {
                "model_base": "sana",
                "model_source": "fake/sana",
                "target_layer": "transformer.transformer_blocks.1",
                "d": d,
                "patch_grid_h": GRID,
                "patch_grid_w": GRID,
                "resolution": RESOLUTION,
                "timestep_range": [0.3, 0.6],
                "patches_per_image": 64,
                "num_vectors": num_vectors,
                "shards": shards,
                "images": images,
            },
            indent=2,
        )
    )
    return harvest


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory) -> tuple[BSFTrainConfig, dict]:
    """One full train_bsf() run shared across the expensive assertions."""
    root = tmp_path_factory.mktemp("bsf_train")
    harvest = make_harvest_dir(root)
    config = BSFTrainConfig(
        harvest_dir=harvest,
        output_dir=root / "run",
        num_blocks=NUM_BLOCKS,
        block_dim=BLOCK_DIM,
        top_k=TOP_K,
        lr=5e-3,
        batch_size=128,
        epochs=20,
        seed=7,
    )
    stats = train_bsf(config)
    return config, stats


# ---------------------------------------------------------------------------
# ShardActivationDataset
# ---------------------------------------------------------------------------


def test_dataset_mean_and_batch_coverage(tmp_path):
    harvest = make_harvest_dir(tmp_path, num_vectors=500)
    dataset = ShardActivationDataset(harvest)
    assert dataset.d == DIM and dataset.num_vectors == 500

    mean = dataset.compute_mean()
    all_x = torch.cat(
        [load_file(harvest / name)["activations"] for name in dataset.shard_names]
    ).float()
    torch.testing.assert_close(mean, all_x.mean(0), atol=2e-2, rtol=2e-2)  # fp16 shards

    # Exact-once coverage, fp32 batches, final partial batch preserved.
    seen = 0
    sizes = []
    for batch in dataset.iter_batches(64, shuffle=True, seed=3, with_coords=True):
        assert batch.x.dtype == torch.float32
        assert batch.x.ndim == 2 and batch.x.shape[1] == DIM
        assert batch.coords.shape == (batch.x.shape[0], 3)
        seen += batch.x.shape[0]
        sizes.append(batch.x.shape[0])
    assert seen == 500
    assert sizes.count(64) == 500 // 64 and sizes[-1] == 500 % 64

    # Every vector exactly once: the multiset of stacked rows matches the shards.
    stacked = torch.cat(
        [b.x for b in dataset.iter_batches(64, shuffle=True, seed=3, with_coords=False)]
    )
    assert torch.equal(torch.sort(stacked, dim=0).values, torch.sort(all_x, dim=0).values)


def test_dataset_shuffle_is_seed_deterministic(tmp_path):
    dataset = ShardActivationDataset(make_harvest_dir(tmp_path, num_vectors=300))
    first = [b.x for b in dataset.iter_batches(128, shuffle=True, seed=9)]
    again = [b.x for b in dataset.iter_batches(128, shuffle=True, seed=9)]
    assert all(torch.equal(a, b) for a, b in zip(first, again))
    other = [b.x for b in dataset.iter_batches(128, shuffle=True, seed=10)]
    assert not torch.equal(first[0], other[0])


def test_dataset_rejects_missing_metadata(tmp_path):
    with pytest.raises(FileNotFoundError):
        ShardActivationDataset(tmp_path)
    (tmp_path / "metadata.json").write_text(json.dumps({"d": 4, "shards": [], "num_vectors": 0}))
    with pytest.raises(ValueError, match="shards"):
        ShardActivationDataset(tmp_path)


# ---------------------------------------------------------------------------
# train_bsf
# ---------------------------------------------------------------------------


def test_train_reconstructs_and_saves_checkpoint(trained_run):
    config, stats = trained_run
    run_dir = config.output_dir

    assert stats["explained_variance"] > 0.85, stats
    # Dead-block accounting must agree with the activation frequencies (a block
    # is dead iff it never won the top-k gate in the final stats pass).
    dead_expected = 100.0 * sum(1 for f in stats["activation_freq"] if f == 0.0) / NUM_BLOCKS
    assert stats["dead_block_pct"] == pytest.approx(dead_expected)
    assert stats["dead_block_pct"] < 25.0, "exact-capacity toy: most blocks should fire"
    assert len(stats["p99_norms"]) == NUM_BLOCKS and len(stats["activation_freq"]) == NUM_BLOCKS
    # Every token keeps exactly k blocks => total activation frequency = k.
    assert abs(sum(stats["activation_freq"]) - TOP_K) < 0.05
    # p99 norms are plausible positive scales for active blocks.
    active = [p for p, f in zip(stats["p99_norms"], stats["activation_freq"]) if f > 0]
    assert active and min(active) > 0

    loaded = load_bsf_checkpoint(run_dir, "cpu")
    assert loaded.stats == stats
    assert loaded.config["model_base"] == "sana"
    assert loaded.config["target_layer"] == "transformer.transformer_blocks.1"
    assert loaded.config["timestep_range"] == [0.3, 0.6]
    assert loaded.config["harvest_dir"] == str(config.harvest_dir)
    assert loaded.config["train"]["epochs"] == 20 and loaded.config["train"]["lr"] == 5e-3

    # Decoder blocks stayed orthonormal through training + projection.
    D = loaded.model.D.data.view(NUM_BLOCKS, BLOCK_DIM, DIM)
    eye = torch.eye(BLOCK_DIM)
    torch.testing.assert_close(D @ D.transpose(1, 2), eye.expand(NUM_BLOCKS, -1, -1), atol=1e-4, rtol=1e-4)

    assert json.loads((run_dir / "stats.json").read_text()) == stats


def test_metrics_jsonl_streamed_per_step(trained_run):
    config, _ = trained_run
    lines = (config.output_dir / "metrics.jsonl").read_text().splitlines()
    assert lines
    rows = [json.loads(line) for line in lines]
    assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))
    assert set(rows[0]) == {"step", "epoch", "mse_loss", "aux_loss", "explained_variance", "dead_block_pct"}
    assert all(r["epoch"] >= 0 for r in rows)
    assert all(r["mse_loss"] == r["mse_loss"] and r["mse_loss"] >= 0 for r in rows)  # finite
    assert rows[-1]["mse_loss"] < rows[0]["mse_loss"]


def test_dead_block_revival_engages_without_nan(tmp_path):
    # Model far wider (G) than any batch's top-k coverage: blocks are
    # structurally guaranteed to sit inactive for >= dead_threshold_steps, so
    # the revival loss must engage — and must not poison the run with NaNs.
    harvest = make_harvest_dir(tmp_path, num_vectors=600)
    config = BSFTrainConfig(
        harvest_dir=harvest,
        output_dir=tmp_path / "run_dead",
        num_blocks=128,
        block_dim=BLOCK_DIM,
        top_k=2,               # <= 2 * batch unique blocks can stay alive per step
        lr=3e-3,
        batch_size=32,
        epochs=3,
        dead_threshold_steps=2,
        k_aux=16,
        seed=1,
    )
    stats = train_bsf(config)
    rows = [json.loads(l) for l in (config.output_dir / "metrics.jsonl").read_text().splitlines()]
    assert any(r["aux_loss"] > 0 for r in rows), "revival loss never engaged"
    assert any(r["dead_block_pct"] > 0 for r in rows)
    assert all(r["mse_loss"] == r["mse_loss"] for r in rows)  # no NaN training
    assert stats["explained_variance"] == stats["explained_variance"]  # finite stats saved


def test_train_config_validation(tmp_path):
    harvest = make_harvest_dir(tmp_path, num_vectors=64)
    with pytest.raises(ValueError, match="epochs"):
        BSFTrainConfig(harvest_dir=harvest, output_dir=tmp_path / "r", epochs=0)
    with pytest.raises(ValueError, match="top_k"):
        train_bsf(BSFTrainConfig(harvest_dir=harvest, output_dir=tmp_path / "r", num_blocks=8, top_k=9))
    with pytest.raises(ValueError):
        BSFTrainConfig(harvest_dir=harvest, output_dir=tmp_path / "r", lr=-1)


# ---------------------------------------------------------------------------
# CLI wiring (scripts/train_bsf.py)
# ---------------------------------------------------------------------------


def test_cli_train_skip_index_then_index_only(tmp_path):
    from scripts.train_bsf import main

    harvest = make_harvest_dir(tmp_path, num_vectors=800)
    run = tmp_path / "cli_run"
    rc = main([
        "--harvest-dir", str(harvest), "--output-dir", str(run),
        "--num-blocks", "32", "--block-dim", "2", "--top-k", "4",
        "--epochs", "2", "--batch-size", "160", "--lr", "5e-3",
        "--device", "cpu", "--skip-index",
    ])
    assert rc == 0
    assert (run / "bsf_weights.safetensors").exists() and (run / "metrics.jsonl").exists()
    assert not (run / "index").exists()  # --skip-index honored

    # --index-only resolves the harvest dir from the checkpoint's config.json.
    rc = main([
        "--index-only", "--output-dir", str(run),
        "--top-m", "4", "--thumb-size", "32", "--device", "cpu",
    ])
    assert rc == 0
    entries = json.loads((run / "index" / "top_patches.json").read_text())
    assert entries and all(len(v) <= 4 for v in entries.values())

    # Training without a harvest dir is a usage error, not a traceback.
    assert main(["--output-dir", str(tmp_path / "nope")]) == 2


# ---------------------------------------------------------------------------
# index_top_patches
# ---------------------------------------------------------------------------


def test_index_top_patches(trained_run):
    config, _stats = trained_run
    run_dir = config.output_dir
    index_path = index_top_patches(run_dir, top_m=6, thumb_size=48)
    assert index_path == run_dir / "index" / "top_patches.json"

    entries = json.loads(index_path.read_text())
    assert isinstance(entries, dict) and len(entries) > NUM_BLOCKS // 2
    thumb_count = 0
    for block_id, block_entries in entries.items():
        assert 1 <= len(block_entries) <= 6
        norms = [e["norm"] for e in block_entries]
        assert norms == sorted(norms, reverse=True) and norms[0] > 0
        for e in block_entries:
            direction = e["direction"]
            assert len(direction) == BLOCK_DIM
            assert abs(sum(v * v for v in direction) - 1.0) < 1e-3  # unit-normalized
            assert 0 <= e["patch_y"] < GRID and 0 <= e["patch_x"] < GRID
            thumb = run_dir / e["thumb"]
            assert thumb.exists()
            with Image.open(thumb) as im:
                assert im.format == "JPEG" and im.size == (48, 48)
            thumb_count += 1
    assert thumb_count > 0

    # The top entry of each indexed block must be the dataset-wide maximum
    # gated norm for that block (exactness of the vectorized top-M merge),
    # with the coordinates and unit direction of that very token.
    loaded = load_bsf_checkpoint(run_dir, "cpu")
    dataset = ShardActivationDataset(config.harvest_dir)
    true_max = torch.full((NUM_BLOCKS,), float("-inf"))
    best_coords = torch.zeros(NUM_BLOCKS, 3, dtype=torch.long)
    best_dirs = torch.zeros(NUM_BLOCKS, BLOCK_DIM)
    with torch.no_grad():
        for batch in dataset.iter_batches(1024, shuffle=False, with_coords=True):
            z = loaded.model.encode(batch.x)[0]
            gated = z.norm(dim=-1)
            arow = gated.argmax(0)
            improved = gated.max(0).values > true_max
            true_max = torch.where(improved, gated.max(0).values, true_max)
            best_coords[improved] = batch.coords[arow][improved]
            best_dirs[improved] = torch.nn.functional.normalize(
                z[arow, torch.arange(NUM_BLOCKS)], dim=-1
            )[improved]
    for block_id, block_entries in entries.items():
        g = int(block_id)
        if true_max[g] > 0:
            top = block_entries[0]
            assert top["norm"] == pytest.approx(float(true_max[g]), rel=1e-3)
            assert [top["patch_y"], top["patch_x"]] == best_coords[g, 1:].tolist()
            assert top["image_path"] == dataset.metadata["images"][int(best_coords[g, 0])]
            assert top["direction"] == pytest.approx(best_dirs[g].tolist(), abs=2e-3)  # fp16 shards


def test_index_top_patches_resolves_harvest_dir_from_checkpoint(trained_run):
    config, _ = trained_run
    # Explicit harvest_dir override works, and a bogus one fails loudly.
    index_path = index_top_patches(config.output_dir, harvest_dir=config.harvest_dir, top_m=2)
    assert index_path.exists()
    with pytest.raises((FileNotFoundError, ValueError)):
        index_top_patches(config.output_dir, harvest_dir=config.output_dir.parent / "nowhere")


def test_index_survives_missing_and_corrupt_source_images(trained_run, tmp_path):
    import shutil

    config, _ = trained_run
    harvest2 = tmp_path / "harvest2"
    shutil.copytree(config.harvest_dir, harvest2)
    meta = json.loads((harvest2 / "metadata.json").read_text())
    Path(meta["images"][0]).write_bytes(b"not an image")   # corrupt but present
    Path(meta["images"][1]).unlink()                        # missing entirely
    run_dir = tmp_path / "run_index_partial"
    shutil.copytree(config.output_dir, run_dir)

    index_path = index_top_patches(run_dir, harvest_dir=harvest2, top_m=3)
    entries = json.loads(index_path.read_text())
    bad = {str(Path(meta["images"][0])), str(Path(meta["images"][1]))}
    for block_entries in entries.values():
        for e in block_entries:
            assert e["image_path"] not in bad
            assert (run_dir / e["thumb"]).exists()  # no dangling thumbnail references
