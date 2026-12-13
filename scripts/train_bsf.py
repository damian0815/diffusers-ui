#!/usr/bin/env python
"""Stage 2: train a Block-Sparse Featurizer on harvested SANA activations.

Runs on the GPU host (see AGENTS.md — training itself is CPU-capable but slow
there; the harvest shards can be copied back and forth as plain folders).
Example:

    uv run python scripts/train_bsf.py \
        --harvest-dir bsf/harvest_run1 \
        --output-dir bsf/sana15_b18_2d \
        --block-dim 2 --num-blocks 4096 --top-k 32 \
        --epochs 10 --batch-size 2048 --lr 3e-4

``--output-dir`` is the BSF run directory the app reads from ``settings.bsf_dir``
(e.g. ``bsf/<run_name>``). Training writes ``metrics.jsonl`` telemetry every
optimizer step, then the checkpoint (``bsf_weights.safetensors`` /
``config.json`` / ``stats.json``) and, unless ``--skip-index``, the top-activating
patch index (``index/top_patches.json`` + ``index/thumbs/``) that powers the
BSF tab's Block Inspector.

Flags for the two stages can run independently:

    # re-run only the thumbnail index over an existing checkpoint
    uv run python scripts/train_bsf.py --index-only \
        --output-dir bsf/sana15_b18_2d --top-m 12 --thumb-size 96

    # train without building the index
    uv run python scripts/train_bsf.py --harvest-dir ... --output-dir ... --skip-index
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from backend.bsf.indexer import index_top_patches  # noqa: E402
from backend.bsf.trainer import BSFTrainConfig, ShardActivationDataset, train_bsf  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--harvest-dir", default=None,
                   help="Stage-1 output directory (metadata.json + shards); "
                        "only optional with --index-only (falls back to the checkpoint's config.json)")
    p.add_argument("--output-dir", required=True, help="BSF run directory to write")

    arch = p.add_argument_group("architecture")
    arch.add_argument("--num-blocks", type=int, default=4096, help="G, dictionary blocks")
    arch.add_argument("--block-dim", type=int, default=2, help="b, channels per block (>= 2)")
    arch.add_argument("--top-k", type=int, default=32, help="k, blocks kept per token")
    arch.add_argument("--orthonormal-blocks", action=argparse.BooleanOptionalAction, default=True,
                      help="project decoder rows to (block-wise) orthonormal after every step")

    opt = p.add_argument_group("optimization")
    opt.add_argument("--lr", type=float, default=3e-4)
    opt.add_argument("--batch-size", type=int, default=2048)
    opt.add_argument("--epochs", type=int, default=10)
    opt.add_argument("--dead-threshold-steps", type=int, default=500,
                     help="steps a block may stay inactive before the revival loss engages")
    opt.add_argument("--aux-loss-weight", type=float, default=1.0 / 32.0)
    opt.add_argument("--k-aux", type=int, default=64, help="dead blocks routed per revival step")
    opt.add_argument("--seed", type=int, default=42)
    opt.add_argument("--device", default=None, help="torch device (default: cuda if available)")

    idx = p.add_argument_group("indexing")
    idx.add_argument("--skip-index", action="store_true", help="train only, no top-patch index")
    idx.add_argument("--index-only", action="store_true",
                     help="skip training and (re)build the index from the existing checkpoint")
    idx.add_argument("--top-m", type=int, default=8, help="thumbnails per block in the index")
    idx.add_argument("--thumb-size", type=int, default=96, help="JPEG thumbnail edge in px")
    idx.add_argument("--context-scale", type=float, default=2.0,
                     help="crop window as a multiple of the patch size (>= 1)")
    idx.add_argument("--index-batch-size", type=int, default=4096)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("train_bsf")
    args = parse_args(argv)
    started = time.monotonic()

    if args.index_only:
        log.info("Index-only run over checkpoint %s", args.output_dir)
        index_path = index_top_patches(
            args.output_dir,
            harvest_dir=args.harvest_dir,
            top_m=args.top_m,
            thumb_size=args.thumb_size,
            batch_size=args.index_batch_size,
            context_scale=args.context_scale,
            device=args.device,
        )
        log.info("DONE in %.1fs -> %s", time.monotonic() - started, index_path)
        return 0

    if not args.harvest_dir:
        log.error("--harvest-dir is required for training (or use --index-only)")
        return 2
    dataset = ShardActivationDataset(args.harvest_dir)
    log.info(
        "Harvest dataset: %d vectors, d=%d, model=%s layer=%s t=%s",
        dataset.num_vectors, dataset.d, dataset.metadata["model_source"],
        dataset.metadata["target_layer"], dataset.metadata["timestep_range"],
    )

    config = BSFTrainConfig(
        harvest_dir=args.harvest_dir,
        output_dir=args.output_dir,
        num_blocks=args.num_blocks,
        block_dim=args.block_dim,
        top_k=args.top_k,
        orthonormal_blocks=args.orthonormal_blocks,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        dead_threshold_steps=args.dead_threshold_steps,
        aux_loss_weight=args.aux_loss_weight,
        k_aux=args.k_aux,
        seed=args.seed,
    )
    last_beat = [0.0]

    def progress(state: dict) -> None:
        now = time.monotonic()
        if state["step"] % 100 == 0 or now - last_beat[0] > 10:
            last_beat[0] = now
            log.info(
                "step %d (epoch %d/%d): mse=%.6f dead_blocks=%.1f%%",
                state["step"], state["epoch"] + 1, state["epochs_total"],
                state["mse_loss"], state["dead_block_pct"],
            )

    stats = train_bsf(config, device=args.device, progress=progress)
    log.info(
        "Checkpoint saved -> %s (explained_variance=%.4f, dead_blocks=%.2f%%)",
        config.output_dir, stats["explained_variance"], stats["dead_block_pct"],
    )
    if stats["dead_block_pct"] > 5.0:
        log.warning(
            "%.1f%% dead blocks — consider more epochs, a lower learning rate, "
            "or fewer blocks (G) for this dataset size.",
            stats["dead_block_pct"],
        )

    if not args.skip_index:
        index_path = index_top_patches(
            config.output_dir,
            harvest_dir=config.harvest_dir,
            top_m=args.top_m,
            thumb_size=args.thumb_size,
            batch_size=args.index_batch_size,
            context_scale=args.context_scale,
            device=args.device,
        )
        log.info("Top-patch index -> %s", index_path)

    log.info("DONE in %.1fs", time.monotonic() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
