"""Stage 2 BSF training (diffusers-ui-fmq.4).

Trains a :class:`~backend.bsf.model.BlockSparseFeaturizer` on the sharded
``.safetensors`` activation dataset written by the Stage 1 harvester
(``backend/bsf/harvester.py``), then exports a self-contained run directory
via :func:`backend.bsf.checkpoint.save_bsf_checkpoint`.

The heavy lifting deliberately stays in ``backend/bsf/model.py`` — this module
only orchestrates:

* :class:`ShardActivationDataset` — streams harvest shards (never holds the
  whole dataset in RAM), computes the dataset mean ``mu`` in one pass, and
  yields shuffled fp32 minibatches ``[B, d]``.
* :func:`train_bsf` — MSE reconstruction + dead-block revival auxiliary loss,
  ``project_decoder_blocks_()`` after every optimizer step, JSONL telemetry to
  ``<output_dir>/metrics.jsonl``, and a post-training stats pass producing the
  per-block ``p99`` gated-norm percentiles and activation frequencies the UI
  overlay needs (``stats.json``).

Shard schema (written by the harvester, read here — keep in sync):
``activations`` ``[N, d]`` fp16, ``image_idx`` ``[N]`` int64, ``patch_y`` /
``patch_x`` ``[N]`` int32, ``timestep`` ``[N]`` fp32, plus a
``metadata.json`` with ``shards``, ``images``, ``d``, ``patch_grid_h/w``,
``resolution``, ``timestep_range`` and provenance fields.
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor

from backend.bsf import checkpoint
from backend.bsf.model import BSFConfig, BlockSparseFeaturizer

logger = logging.getLogger("backend.bsf.trainer")

SHARD_KEYS = ("activations", "image_idx", "patch_y", "patch_x")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


@dataclass
class ShardBatch:
    """One minibatch from :meth:`ShardActivationDataset.iter_batches`."""

    x: Tensor                # [B, d] fp32 activations
    coords: Tensor | None    # [B, 3] (image_idx, patch_y, patch_x) int64, if requested


class ShardActivationDataset:
    """Streaming view over a harvest directory (``metadata.json`` + shards).

    One shard is resident in memory at a time, so datasets far larger than RAM
    train fine. Batches never span shard boundaries *incompletely*: a trailing
    partial batch is carried into the next shard, and only the final rows of
    the last shard yield a short batch.
    """

    def __init__(self, harvest_dir: str | Path):
        self.harvest_dir = Path(harvest_dir)
        metadata_path = self.harvest_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"no metadata.json in harvest dir: {self.harvest_dir}")
        self.metadata: dict = json.loads(metadata_path.read_text())
        self.shard_names: list[str] = list(self.metadata.get("shards") or [])
        if not self.shard_names:
            raise ValueError(f"{metadata_path}: 'shards' is empty — nothing to train on")
        self.d = int(self.metadata["d"])
        self.num_vectors = int(self.metadata["num_vectors"])

    def _load_shard(self, name: str) -> dict[str, Tensor]:
        shard = load_file(str(self.harvest_dir / name))
        missing = [key for key in SHARD_KEYS if key not in shard]
        if missing:
            raise ValueError(f"{name}: missing shard tensors {missing}")
        acts = shard["activations"]
        if acts.ndim != 2 or acts.shape[1] != self.d:
            raise ValueError(f"{name}: activations shape {tuple(acts.shape)} != [N, {self.d}] from metadata")
        return shard

    def compute_mean(self) -> Tensor:
        """Dataset mean activation, one streaming pass (fp64 accumulate)."""
        total = torch.zeros(self.d, dtype=torch.float64)
        count = 0
        for name in self.shard_names:
            acts = self._load_shard(name)["activations"]
            total += acts.double().sum(dim=0)
            count += acts.shape[0]
        if count == 0:
            raise ValueError(f"{self.harvest_dir}: shards contain no vectors")
        return (total / count).float()

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        with_coords: bool = False,
    ) -> Iterator[ShardBatch]:
        """Yield every vector exactly once per pass, as fp32 ``[B, d]``.

        With ``shuffle`` the shard order and the rows within each shard are
        permuted deterministically from ``seed``; call with an epoch-varying
        seed to reshuffle across epochs.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        rng = random.Random(seed)
        gen = torch.Generator().manual_seed(seed) if shuffle else None
        order = list(self.shard_names)
        if shuffle:
            rng.shuffle(order)

        carry_x: Tensor | None = None
        carry_coords: Tensor | None = None
        for name in order:
            shard = self._load_shard(name)
            x = shard["activations"]
            rows = slice(None)
            if gen is not None:
                perm = torch.randperm(x.shape[0], generator=gen)
                rows = perm
                x = x[perm]
            coords = (
                torch.stack([shard[key][rows] for key in SHARD_KEYS[1:]], dim=1)
                if with_coords
                else None
            )
            if carry_x is not None:  # stitch the previous shard's tail in
                x = torch.cat([carry_x, x])
                if with_coords:
                    coords = torch.cat([carry_coords, coords])
            n = x.shape[0]
            pos = 0
            while pos + batch_size <= n:
                yield ShardBatch(
                    x=x[pos : pos + batch_size].float(),
                    coords=coords[pos : pos + batch_size] if with_coords else None,
                )
                pos += batch_size
            if pos < n:  # carry the shard tail into the next shard (no short batches mid-pass)
                carry_x = x[pos:]
                carry_coords = coords[pos:] if with_coords else None
            else:
                carry_x = carry_coords = None
        if carry_x is not None:
            yield ShardBatch(x=carry_x.float(), coords=carry_coords if with_coords else None)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class BSFTrainConfig:
    """All knobs of a Stage-2 training run (``scripts/train_bsf.py`` maps CLI
    flags 1:1 onto these fields)."""

    harvest_dir: str | Path
    output_dir: str | Path                   # the BSF run directory
    num_blocks: int = 4096                   # G
    block_dim: int = 2                       # b
    top_k: int = 32                          # k
    orthonormal_blocks: bool = True
    lr: float = 3e-4
    batch_size: int = 2048
    epochs: int = 10
    dead_threshold_steps: int = 500          # steps inactive before a block is revived
    aux_loss_weight: float = 1.0 / 32.0
    k_aux: int = 64                          # dead blocks routed per revival step
    seed: int = 42
    norm_samples_per_block: int = 256        # reservoir size for the p99 stats pass

    def __post_init__(self):
        self.harvest_dir = Path(self.harvest_dir)
        self.output_dir = Path(self.output_dir)
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError(f"epochs and batch_size must be >= 1, got {self.epochs}/{self.batch_size}")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        if self.dead_threshold_steps < 1:
            raise ValueError(f"dead_threshold_steps must be >= 1, got {self.dead_threshold_steps}")
        if self.aux_loss_weight < 0 or self.k_aux < 1:
            raise ValueError(f"aux_loss_weight >= 0 and k_aux >= 1 required, got {self.aux_loss_weight}/{self.k_aux}")
        if self.norm_samples_per_block < 2:
            raise ValueError(f"norm_samples_per_block must be >= 2, got {self.norm_samples_per_block}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _explained_variance(x: Tensor, residual: Tensor) -> float:
    """``1 - Var(x - x_hat) / Var(x)`` over the batch (all elements)."""
    var_x = x.var(unbiased=False)
    if var_x <= 0:
        return float("nan")
    return float(1.0 - residual.var(unbiased=False) / var_x)


@torch.no_grad()
def _final_stats_pass(
    model: BlockSparseFeaturizer,
    dataset: ShardActivationDataset,
    config: BSFTrainConfig,
    device: torch.device,
) -> dict:
    """Exact final statistics over the whole dataset.

    Per-block ``p99`` norms use the ``norm_samples_per_block`` *largest* gated
    norms seen per block — for any block active on more than
    ``100 * samples`` tokens the percentile is slightly biased upward (it
    measures the top-``samples`` pool instead of all activations), which is an
    acceptable, conservative alpha normalization for the UI overlay. Blocks
    never activated report ``p99 = 0`` and count as dead.
    """
    c = model.config
    G, b, S = c.num_blocks, c.block_dim, config.norm_samples_per_block
    top_norms = torch.full((S, G), float("-inf"), device=device)
    hits = torch.zeros(G, dtype=torch.float64)
    tokens = 0
    sum_x = sum_x2 = sum_r = sum_r2 = 0.0

    model.eval()
    for batch in dataset.iter_batches(config.batch_size, shuffle=False, with_coords=False):
        x = batch.x.to(device)
        z, _norms, idx = model.encode(x)
        gated = z.norm(dim=-1)                                   # [B, G], 0 for dropped blocks
        m = min(S, gated.shape[0])
        merged = torch.cat([top_norms, gated.topk(m, dim=0).values], dim=0)
        top_norms = merged.topk(S, dim=0).values                 # sorted descending per block
        hits += torch.bincount(idx.reshape(-1), minlength=G).double().cpu()

        residual = x - model.decode(z)
        xd, rd = x.double(), residual.double()
        sum_x += xd.sum().item(); sum_x2 += (xd * xd).sum().item()
        sum_r += rd.sum().item(); sum_r2 += (rd * rd).sum().item()
        tokens += x.shape[0]

    if tokens == 0:
        raise ValueError(f"{dataset.harvest_dir}: no vectors seen during the stats pass")
    mean_x = sum_x / (tokens * dataset.d)
    var_x = sum_x2 / (tokens * dataset.d) - mean_x * mean_x
    mean_r = sum_r / (tokens * dataset.d)
    var_r = sum_r2 / (tokens * dataset.d) - mean_r * mean_r
    explained = 1.0 - var_r / var_x if var_x > 0 else float("nan")

    counts = torch.isfinite(top_norms) & (top_norms > 0)         # active samples only
    n_samples = counts.sum(dim=0)                                # [G]
    # p99 of a descending column = the value with ceil(1% ) samples above it.
    rank = (n_samples.double() * 0.01).ceil().long().clamp(min=1) - 1
    rank = torch.minimum(rank, torch.full_like(rank, S - 1)).unsqueeze(0)
    p99 = top_norms.gather(0, rank).squeeze(0).cpu()
    p99 = torch.where(n_samples > 0, p99, torch.zeros_like(p99)).tolist()

    activation_freq = (hits / tokens).tolist()                   # fraction of tokens activating g
    dead_block_pct = 100.0 * float((hits == 0).sum()) / G
    return {
        "p99_norms": p99,
        "activation_freq": activation_freq,
        "explained_variance": explained,
        "dead_block_pct": dead_block_pct,
        "num_vectors": tokens,
    }


def train_bsf(
    config: BSFTrainConfig,
    device: str | torch.device | None = None,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    """Train a BSF on a harvest dataset and write the checkpoint run dir.

    Returns the final ``stats`` dict (also stored as ``stats.json``).
    Telemetry (one JSON line per optimizer step) streams to
    ``<output_dir>/metrics.jsonl``.
    """
    dataset = ShardActivationDataset(config.harvest_dir)
    dev = _resolve_device(device)
    if config.top_k > config.num_blocks:
        raise ValueError(f"top_k {config.top_k} > num_blocks {config.num_blocks}")

    torch.manual_seed(config.seed)
    model = BlockSparseFeaturizer(
        BSFConfig(
            d=dataset.d,
            num_blocks=config.num_blocks,
            block_dim=config.block_dim,
            top_k=config.top_k,
            orthonormal_blocks=config.orthonormal_blocks,
        )
    ).to(dev)
    model.mu.copy_(dataset.compute_mean().to(dev))

    out_dir = config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    G = config.num_blocks

    logger.info(
        "Training BSF on %d vectors (d=%d) -> %s [G=%d b=%d k=%d, %d epochs, device=%s]",
        dataset.num_vectors, dataset.d, out_dir, G, config.block_dim, config.top_k,
        config.epochs, dev,
    )

    steps_since_active = torch.zeros(G, dtype=torch.long)
    step = 0
    with (out_dir / "metrics.jsonl").open("w") as metrics:
        for epoch in range(config.epochs):
            for batch in dataset.iter_batches(
                config.batch_size, shuffle=True, seed=config.seed * 1000 + epoch
            ):
                x = batch.x.to(dev)
                out = model(x)
                mse = torch.nn.functional.mse_loss(out.x_hat, x)

                # -- dead-block bookkeeping (CPU counters, no per-step sync) --
                hits = torch.bincount(out.topk_indices.reshape(-1), minlength=G).cpu()
                active = hits > 0
                steps_since_active = torch.where(active, torch.zeros_like(steps_since_active), steps_since_active + 1)
                dead_mask_cpu = steps_since_active >= config.dead_threshold_steps
                dead_pct = 100.0 * dead_mask_cpu.count_nonzero().item() / G

                aux = torch.zeros((), device=dev)
                if bool(dead_mask_cpu.any()):
                    residual = (x - out.x_hat).detach()
                    aux = model.auxiliary_revival_loss(
                        residual,
                        model.pre_activation(residual),
                        dead_mask_cpu.to(dev),
                        config.k_aux,
                    )
                loss = mse + config.aux_loss_weight * aux

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                # Post-optimizer constraint: steering rotations stay isometries.
                model.project_decoder_blocks_()

                step += 1
                residual_for_metric = (x - out.x_hat).detach()
                metrics.write(
                    json.dumps(
                        {
                            "step": step,
                            "epoch": epoch,
                            "mse_loss": mse.item(),
                            "aux_loss": aux.item(),
                            "explained_variance": _explained_variance(x, residual_for_metric),
                            "dead_block_pct": dead_pct,
                        }
                    )
                    + "\n"
                )
                metrics.flush()  # crash-mid-run still leaves usable telemetry
                if progress:
                    progress({"step": step, "epochs_total": config.epochs, "epoch": epoch,
                              "mse_loss": mse.item(), "dead_block_pct": dead_pct})
            logger.info(
                "epoch %d/%d done: steps=%d last mse=%.6f dead_blocks=%.1f%%",
                epoch + 1, config.epochs, step, mse.item(), dead_pct,
            )
    logger.info("Training finished after %d optimizer steps", step)

    stats = _final_stats_pass(model, dataset, config, dev)
    logger.info(
        "Final stats: explained_variance=%.4f dead_blocks=%.2f%%",
        stats["explained_variance"], stats["dead_block_pct"],
    )

    harvest_meta = dataset.metadata
    metadata = {
        "model_base": harvest_meta["model_base"],
        "model_source": harvest_meta["model_source"],
        "target_layer": harvest_meta["target_layer"],
        "timestep_range": harvest_meta["timestep_range"],
        "harvest_dir": str(config.harvest_dir),
        "num_vectors": dataset.num_vectors,
        "train": {
            key: value
            for key, value in asdict(config).items()
            if key not in ("harvest_dir", "output_dir")
        },
    }
    checkpoint.save_bsf_checkpoint(out_dir, model, metadata, stats)
    return stats
