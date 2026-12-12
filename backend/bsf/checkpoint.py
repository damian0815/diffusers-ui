"""Self-contained BSF run-directory I/O (diffusers-ui-fmq.1).

A BSF run lives entirely under ``settings.bsf_dir / <run_name>/``:

    bsf_weights.safetensors   W [d, G*b], b_enc [G*b], D [G*b, d], mu [d]
    config.json               architecture + provenance (model_base, source,
                              target_layer, timestep_range, created_at, ...)
    stats.json                training/eval statistics (p99_norms,
                              activation_freq, explained_variance, dead_block_pct)
    index/top_patches.json    (written later by the trainer CLI — fq.4;
                              read by the inspection API, not here)

Nothing outside this directory is touched, so a run can be copied between the
local app and the GPU host as a plain folder.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from backend.bsf.model import BSFConfig, BlockSparseFeaturizer

WEIGHTS_FILE = "bsf_weights.safetensors"
CONFIG_FILE = "config.json"
STATS_FILE = "stats.json"

_ARCH_KEYS = ("d", "num_blocks", "block_dim", "top_k", "orthonormal_blocks")


class LoadedBSFRun(NamedTuple):
    """Result of :func:`load_bsf_checkpoint`."""

    model: BlockSparseFeaturizer
    config: dict          # full config.json contents (arch + metadata)
    stats: dict | None    # stats.json contents, None when absent


def _arch_dict(model: BlockSparseFeaturizer) -> dict:
    c = model.config
    return {
        "d": c.d,
        "num_blocks": c.num_blocks,
        "block_dim": c.block_dim,
        "top_k": c.top_k,
        "orthonormal_blocks": c.orthonormal_blocks,
    }


def save_bsf_checkpoint(
    run_dir: str | Path,
    model: BlockSparseFeaturizer,
    metadata: dict,
    stats: dict,
) -> Path:
    """Write a run directory and return its path.

    ``metadata`` holds provenance fields (``model_base``, ``model_source``,
    ``target_layer``, ``timestep_range``, ...); architecture fields from the
    model config are merged in, and ``created_at`` is stamped when absent.
    ``stats`` is stored verbatim as ``stats.json``.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, Tensor] = {
        name: getattr(model, name).detach().cpu().contiguous()
        for name in ("W", "b_enc", "D", "mu")
    }
    save_file(tensors, run_dir / WEIGHTS_FILE)

    config = _arch_dict(model)
    config.update(metadata)
    config.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    (run_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2))
    (run_dir / STATS_FILE).write_text(json.dumps(stats, indent=2))
    return run_dir


def load_bsf_checkpoint(
    run_dir: str | Path, device: str | torch.device = "cpu"
) -> LoadedBSFRun:
    """Load weights + config + stats from a run directory.

    Raises ``FileNotFoundError`` when the directory has no checkpoint and
    ``ValueError`` when the stored tensors don't match its config.json.
    """
    run_dir = Path(run_dir)
    weights_path = run_dir / WEIGHTS_FILE
    config_path = run_dir / CONFIG_FILE
    if not weights_path.exists() or not config_path.exists():
        raise FileNotFoundError(f"not a BSF checkpoint: {run_dir}")

    config = json.loads(config_path.read_text())
    arch = BSFConfig(**{key: config[key] for key in _ARCH_KEYS})
    model = BlockSparseFeaturizer(arch)

    state = load_file(str(weights_path))
    expected = {
        "W": (arch.d, arch.num_blocks * arch.block_dim),
        "b_enc": (arch.num_blocks * arch.block_dim,),
        "D": (arch.num_blocks * arch.block_dim, arch.d),
        "mu": (arch.d,),
    }
    for key, shape in expected.items():
        if key not in state:
            raise ValueError(f"{weights_path.name}: missing tensor '{key}'")
        if tuple(state[key].shape) != shape:
            raise ValueError(
                f"{weights_path.name}: {key} shape {tuple(state[key].shape)} != {shape} from config.json"
            )
    model.load_state_dict({k: v for k, v in state.items() if k in expected})
    model.to(device)
    model.eval()

    stats_path = run_dir / STATS_FILE
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else None
    return LoadedBSFRun(model=model, config=config, stats=stats)


def list_bsf_runs(bsf_dir: str | Path) -> list[dict]:
    """Summarize every checkpoint under ``bsf_dir``, sorted by run name.

    Each entry is ``{"run_name": ..., **config.json}`` plus
    ``"has_index": bool`` (top-patch thumbnails present) and
    ``"path"``. Directories without a complete checkpoint are skipped.
    """
    bsf_dir = Path(bsf_dir)
    runs: list[dict] = []
    if not bsf_dir.is_dir():
        return runs
    for entry in sorted(bsf_dir.iterdir()):
        config_path = entry / CONFIG_FILE
        if not (entry.is_dir() and (entry / WEIGHTS_FILE).exists() and config_path.exists()):
            continue
        try:
            config = json.loads(config_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        runs.append(
            {
                "run_name": entry.name,
                "path": str(entry),
                "has_index": (entry / "index" / "top_patches.json").exists(),
                **config,
            }
        )
    return runs
