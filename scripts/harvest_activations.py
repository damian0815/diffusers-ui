#!/usr/bin/env python
"""Stage 1: harvest SANA mid-denoising patch activations for BSF training.

Runs on the GPU host (see AGENTS.md — do not pull model weights onto the
laptop). Example (folder source):

    uv run python scripts/harvest_activations.py \
        --dataset-dir ~/data/sana-corpus \
        --model Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers \
        --output-dir bsf/harvest_run1 \
        --t-min 0.3 --t-max 0.6 --patches-per-image 64

Example (gallery board source, app running elsewhere but sharing the DB
file):

    uv run python scripts/harvest_activations.py \
        --board "My SANA Corpus" --db-url gallery.db --images-dir images \
        --model sana15-1p6b --output-dir bsf/harvest_run1

`--model` may be a models.json key/name from the app registry or any HF
repo id / local pipeline dir. Output: sharded safetensors + metadata.json
(consumed by scripts/train_bsf.py — diffusers-ui-fmq.4).

Companion caption files hold either a plain caption (first non-empty line) or
`<<json>>` followed by a JSON dict of captions keyed by label. Use
`--caption-label` to say which label to harvest (e.g. `--caption-label long`);
a multi-label file without it is an error, so the dataset never silently
mixes caption styles.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from backend.bsf.harvester import (  # noqa: E402
    ActivationHarvester,
    FolderCaptionSource,
    GalleryBoardSource,
    HarvestConfig,
    format_progress,
    load_pipeline_for_harvest,
    snap_resolution,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset-dir", help="folder of images with companion .txt captions")
    src.add_argument("--board", help="gallery board name or board_id (reads gallery.db)")

    p.add_argument(
        "--caption-label",
        default=None,
        help=(
            "for --dataset-dir caption files whose text starts with '<<json>>' "
            "(a dict of captions keyed by label): which label to harvest. "
            "Required when such a file carries more than one label"
        ),
    )

    p.add_argument("--db-url", default="gallery.db", help="SQLite path or sqlite:// URL for the gallery DB")
    p.add_argument("--images-dir", default="images", help="where gallery image files live")

    p.add_argument("--model", required=True, help="models.json key, HF repo id, or local pipeline dir")
    p.add_argument("--target-layer", default=None, help="e.g. transformer.transformer_blocks.18 (default: adapter picks mid-late block)")
    p.add_argument("--output-dir", default="bsf/harvest", help="dataset output directory")
    p.add_argument("--t-min", type=float, default=0.3, help="min normalized timestep (sigma)")
    p.add_argument("--t-max", type=float, default=0.6, help="max normalized timestep (sigma)")
    p.add_argument("--patches-per-image", type=int, default=64)
    p.add_argument("--max-images", type=int, default=None, help="cap on dataset images (debug/smoke runs)")
    p.add_argument("--resolution", type=int, default=1024, help="target size, snapped to SANA step 32")
    p.add_argument("--shard-size", type=int, default=50000, help="vectors per shard file")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quantization", choices=["int8", "int4"], default=None)
    p.add_argument("--device", default=None, help="override auto-detected torch device")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("harvest_activations")
    args = parse_args(argv)

    if args.dataset_dir:
        source = FolderCaptionSource(args.dataset_dir, caption_label=args.caption_label)
    else:
        if args.caption_label:
            log.warning("--caption-label only applies to --dataset-dir caption files; ignored for --board")
        source = GalleryBoardSource(args.db_url, args.images_dir, args.board)
    try:
        # Also materialises caption files: an ambiguous or malformed '<<json>>'
        # file fails here, before the pipeline is loaded.
        total = len(source)
    except NotImplementedError:
        total = -1
    except ValueError as exc:
        log.error("%s", exc)
        if args.dataset_dir:
            log.error("Fix the caption file, or pass --caption-label with one of the listed labels.")
        return 2
    log.info("Source yielded %s image/caption pairs", total if total >= 0 else "?")

    config = HarvestConfig(
        model_source=args.model,
        target_layer=args.target_layer,
        output_dir=args.output_dir,
        timestep_min=args.t_min,
        timestep_max=args.t_max,
        patches_per_image=args.patches_per_image,
        resolution=snap_resolution(args.resolution),
        shard_size=args.shard_size,
        seed=args.seed,
        quantization=args.quantization,
    )

    log.info("Loading SANA pipeline %r (quantization=%s)...", config.model_source, config.quantization)
    pipeline = load_pipeline_for_harvest(config, device=args.device)
    harvester = ActivationHarvester(pipeline, config)
    log.info("Target layer: %s", harvester.resolve_target_layer())

    started = time.monotonic()
    last_beat = [0.0]

    def progress(state: dict) -> None:
        now = time.monotonic()
        if state["images_done"] % 10 == 0 or state["images_done"] == state["images_total"] or now - last_beat[0] > 5:
            last_beat[0] = now
            log.info(format_progress(state, now - started))

    metadata = harvester.run(source, max_images=args.max_images, progress=progress)
    elapsed = time.monotonic() - started
    log.info(
        "DONE in %.1fs: %d vectors across %d shards (d=%s, grid=%sx%s) -> %s",
        elapsed,
        metadata["num_vectors"],
        len(metadata["shards"]),
        metadata["d"],
        metadata["patch_grid_h"],
        metadata["patch_grid_w"],
        config.output_dir,
    )
    log.info("Next: uv run python scripts/train_bsf.py --harvest-dir %s --output-dir bsf/<run_name> ...", config.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
