"""Top-activating patch indexer for BSF runs (diffusers-ui-fmq.4).

After training, the UI's Block Inspector must show *what a block fires on*
without the browser ever touching multi-GB activation shards. This module
streams the harvest dataset once through the trained BSF encoder, keeps the
``top_m`` highest-norm dataset patches per block (exact top-M over blocks,
vectorized — no Python heap per token), crops a small context window from the
original image, and writes:

    <run_dir>/index/top_patches.json    {"<block_id>": [{thumb, image_path,
                                        patch_y, patch_x, norm, direction}, ...]}
    <run_dir>/index/thumbs/*.jpg        ``thumb_size`` JPEG crops

``direction`` is the unit-normalized ``b``-dim code vector ``z_g / ||z_g||``,
so the frontend derives a 2D angle (``atan2``) or a 3D orientation from the
same schema for any ``b``.

Patch geometry mirrors the harvester exactly: source images were resized
(short edge -> ``resolution``) and center-cropped to a square before
VAE/patchification, so a patch ``(y, x)`` of the ``gh x gw`` grid covers the
pixel box ``[x * W/gw, y * H/gh]`` in that preprocessed square.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor

from backend.bsf import checkpoint
from backend.bsf.trainer import ShardActivationDataset

logger = logging.getLogger("backend.bsf.indexer")

INDEX_DIR = "index"
THUMBS_DIR = "thumbs"
TOP_PATCHES_FILE = "top_patches.json"

# One top_patches.json entry (dict, JSON-serialized as-is):
#   {"thumb": run-dir-relative path, "image_path": source file,
#    "patch_y": int, "patch_x": int, "norm": float,
#    "direction": unit-normalized code vector, list[float] of len block_dim}


def _preprocess_square(image_path: Path, size: int) -> Image.Image:
    """The harvester's geometry (short edge -> ``size``, center crop square),
    kept in sync with ``ActivationHarvester._preprocess``."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left, top = (new_w - size) // 2, (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


def _crop_patch(
    square: Image.Image,
    patch_y: int,
    patch_x: int,
    grid_h: int,
    grid_w: int,
    context_scale: float,
    thumb_size: int,
) -> Image.Image:
    """``context_scale x`` patch-size window centered on the patch, clamped to
    the image, resized to a ``thumb_size`` square JPEG frame."""
    size = square.width
    pw, ph = size / grid_w, size / grid_h
    cx, cy = (patch_x + 0.5) * pw, (patch_y + 0.5) * ph
    hw, hh = 0.5 * context_scale * pw, 0.5 * context_scale * ph
    left, top = max(0, int(round(cx - hw))), max(0, int(round(cy - hh)))
    right, bottom = min(size, int(round(cx + hw))), min(size, int(round(cy + hh)))
    crop = square.crop((left, top, max(right, left + 1), max(bottom, top + 1)))
    return crop.resize((thumb_size, thumb_size), Image.BILINEAR)


@torch.no_grad()
def _collect_top_entries(
    model,
    dataset: ShardActivationDataset,
    top_m: int,
    batch_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact per-block top-``m`` gated norms over the dataset.

    Returns ``(norms [m, G], coords [m, G, 3], directions [m, G, b])`` sorted
    descending along dim 0 (torch.topk invariant after each merge).
    """
    c = model.config
    G, b = c.num_blocks, c.block_dim
    top_vals = torch.full((top_m, G), float("-inf"), device=device)
    top_coords = torch.zeros((top_m, G, 3), dtype=torch.long, device=device)
    top_dirs = torch.zeros((top_m, G, b), device=device)

    model.eval()
    for batch in dataset.iter_batches(batch_size, shuffle=False, with_coords=True):
        x = batch.x.to(device)
        z, _norms, _idx = model.encode(x)                       # [B, G, b] gated
        gated = z.norm(dim=-1)                                  # [B, G], 0 when dropped
        m = min(top_m, gated.shape[0])
        vals, rows = torch.topk(gated, m, dim=0)                # [m, G]
        dirs = torch.gather(z, 0, rows.unsqueeze(-1).expand(-1, -1, b))
        coords = batch.coords.to(device)                        # [B, 3]
        sel_coords = torch.gather(
            coords.unsqueeze(1).expand(-1, G, -1), 0, rows.unsqueeze(-1).expand(-1, -1, 3)
        )                                                       # [m, G, 3]

        merged_vals = torch.cat([top_vals, vals], dim=0)        # [2m, G]
        keep = merged_vals.topk(top_m, dim=0)                   # indices select from dim 0
        idx = keep.indices                                      # [top_m, G]
        top_vals = keep.values
        top_coords = torch.gather(
            torch.cat([top_coords, sel_coords], dim=0), 0, idx.unsqueeze(-1).expand(-1, -1, 3)
        )
        top_dirs = torch.gather(
            torch.cat([top_dirs, dirs], dim=0), 0, idx.unsqueeze(-1).expand(-1, -1, b)
        )
    return top_vals.cpu(), top_coords.cpu(), top_dirs.cpu()


def index_top_patches(
    run_dir: str | Path,
    harvest_dir: str | Path | None = None,
    top_m: int = 8,
    thumb_size: int = 96,
    batch_size: int = 4096,
    context_scale: float = 2.0,
    device: str | torch.device | None = None,
) -> Path:
    """Build ``<run_dir>/index/`` from a trained checkpoint + its harvest dir.

    ``harvest_dir`` defaults to the one recorded in the checkpoint's
    ``config.json``. Entries whose source image is no longer on disk are
    skipped (counted and logged). Returns the ``top_patches.json`` path.
    """
    if top_m < 1:
        raise ValueError(f"top_m must be >= 1, got {top_m}")
    if context_scale < 1.0:
        raise ValueError(f"context_scale must be >= 1.0 (a full patch window), got {context_scale}")

    run_dir = Path(run_dir)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    loaded = checkpoint.load_bsf_checkpoint(run_dir, dev)
    model = loaded.model
    harvest_dir = Path(harvest_dir or loaded.config.get("harvest_dir") or "")
    if not str(harvest_dir):
        raise ValueError("harvest_dir not given and absent from the checkpoint config.json")
    dataset = ShardActivationDataset(harvest_dir)
    if dataset.d != model.config.d:
        raise ValueError(
            f"harvest d={dataset.d} != checkpoint d={model.config.d} — wrong dataset for this run?"
        )
    meta = dataset.metadata
    grid_h, grid_w = int(meta["patch_grid_h"]), int(meta["patch_grid_w"])
    resolution = int(meta["resolution"])
    if grid_h < 1 or grid_w < 1:
        raise ValueError(f"metadata.json has degenerate patch grid ({grid_h}, {grid_w})")
    images = list(meta["images"])
    if not images:
        raise ValueError(f"{dataset.harvest_dir}/metadata.json: 'images' list is empty")

    logger.info(
        "Indexing top-%d patches per block over %d vectors (grid %dx%d) from %s",
        top_m, dataset.num_vectors, grid_h, grid_w, dataset.harvest_dir,
    )
    top_vals, top_coords, top_dirs = _collect_top_entries(model, dataset, top_m, batch_size, dev)

    index_dir = run_dir / INDEX_DIR
    thumbs_dir = index_dir / THUMBS_DIR
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # Group live entries by source image so each photo is opened/preprocessed once.
    blocks: dict[int, list[dict]] = {}
    by_image: dict[int, list[tuple[int, dict]]] = {}
    dropped = 0
    for g in range(top_vals.shape[1]):
        for i in range(top_m):
            norm = float(top_vals[i, g])
            if not torch.isfinite(top_vals[i, g]) or norm <= 0:
                continue
            image_idx, patch_y, patch_x = (int(v) for v in top_coords[i, g])
            if not 0 <= image_idx < len(images):
                logger.warning("block %d: image_idx %d out of range — skipped", g, image_idx)
                continue
            image_path = Path(images[image_idx])
            if not image_path.exists():
                dropped += 1
                continue
            entry = {
                "thumb": f"{INDEX_DIR}/{THUMBS_DIR}/b{g:05d}_{i}.jpg",
                "image_path": str(image_path),
                "patch_y": patch_y,
                "patch_x": patch_x,
                "norm": norm,
                "direction": [float(v) for v in top_dirs[i, g] / max(norm, 1e-12)],
            }
            blocks.setdefault(g, []).append(entry)
            by_image.setdefault(image_idx, []).append((g, entry))

    # Crop per image; an unreadable/corrupt source drops only its own entries
    # (the activation norms stay valid, but the UI needs a thumbnail per row).
    image_order = sorted(by_image)
    failed: set[int] = set()  # id() of entries whose source image could not be cropped
    for n, image_idx in enumerate(image_order, start=1):
        entries = by_image[image_idx]
        try:
            square = _preprocess_square(Path(images[image_idx]), resolution)
        except (OSError, ValueError) as exc:  # PIL raises ValueError for bad formats
            logger.warning("skipping unreadable source image %s (%s)", images[image_idx], exc)
            failed.update(id(entry) for _g, entry in entries)
            dropped += len(entries)
            continue
        for _g, entry in entries:
            thumb = _crop_patch(
                square, entry["patch_y"], entry["patch_x"], grid_h, grid_w, context_scale, thumb_size
            )
            thumb.convert("RGB").save(run_dir / entry["thumb"], format="JPEG", quality=85)
        if n % 200 == 0 or n == len(image_order):
            logger.info("Cropped thumbnails for %d/%d source images", n, len(image_order))

    # Blocks keep entries sorted by norm descending; failed ones are removed so
    # the JSON never references a thumbnail that wasn't written.
    out: dict[str, list[dict]] = {}
    for g, entries in sorted(blocks.items()):
        live = [e for e in sorted(entries, key=lambda e: -e["norm"]) if id(e) not in failed]
        if live:
            out[str(g)] = live
    index_path = index_dir / TOP_PATCHES_FILE
    index_path.write_text(json.dumps(out))
    if dropped:
        logger.info("Dropped %d entr%s (missing or unreadable source image%s)",
                    dropped, "y" if dropped == 1 else "ies", "" if dropped == 1 else "s")
    logger.info(
        "Indexed %d blocks (%d thumbnails) -> %s",
        len(out), sum(len(v) for v in out.values()), index_path,
    )
    return index_path
