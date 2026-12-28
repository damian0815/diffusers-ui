"""GPU VRAM inspection and bs=1 contention checks for the remote render node."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Minimum free VRAM headroom required to safely render a bs=1 batch.
# When the target model is already loaded in VRAM we only need activation
# headroom; when unloaded we require enough room for weights + activations.
_DEFAULT_MIN_FREE_UNLOADED_GB = float(
    os.environ.get("DIFFUSERS_UI_MIN_BS1_FREE_GB", "3.0")
)
_DEFAULT_MIN_FREE_LOADED_GB = float(
    os.environ.get("DIFFUSERS_UI_MIN_BS1_LOADED_FREE_GB", "1.5")
)


@dataclass
class GpuStatus:
    """Snapshot of the render node's GPU memory and contention state."""

    device: str
    gpu_name: str
    free_vram_bytes: int
    total_vram_bytes: int
    process_reserved_bytes: int
    external_used_bytes: int
    busy_other_process: bool
    can_render_bs1: bool
    reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "gpu_name": self.gpu_name,
            "free_vram_bytes": self.free_vram_bytes,
            "total_vram_bytes": self.total_vram_bytes,
            "process_reserved_bytes": self.process_reserved_bytes,
            "external_used_bytes": self.external_used_bytes,
            "busy_other_process": self.busy_other_process,
            "can_render_bs1": self.can_render_bs1,
            "reason": self.reason,
        }


def probe_gpu_status(
    device: str = "cuda",
    *,
    model_already_loaded: bool = False,
    min_free_bytes: int | None = None,
) -> GpuStatus:
    """Inspect GPU VRAM via ``torch.cuda.mem_get_info()`` and determine whether
    another process is occupying enough VRAM to prevent safe bs=1 rendering."""
    if not device.startswith("cuda"):
        return GpuStatus(
            device=device,
            gpu_name=device.upper(),
            free_vram_bytes=0,
            total_vram_bytes=0,
            process_reserved_bytes=0,
            external_used_bytes=0,
            busy_other_process=False,
            can_render_bs1=True,
        )

    try:
        import torch

        if not torch.cuda.is_available():
            return GpuStatus(
                device="cpu",
                gpu_name="CPU (CUDA unavailable)",
                free_vram_bytes=0,
                total_vram_bytes=0,
                process_reserved_bytes=0,
                external_used_bytes=0,
                busy_other_process=False,
                can_render_bs1=True,
            )

        free_bytes, total_bytes = torch.cuda.mem_get_info()
        process_reserved = torch.cuda.memory_reserved()
        gpu_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        logger.warning("Failed to probe CUDA memory: %s", exc)
        return GpuStatus(
            device=device,
            gpu_name="CUDA (probe error)",
            free_vram_bytes=0,
            total_vram_bytes=0,
            process_reserved_bytes=0,
            external_used_bytes=0,
            busy_other_process=False,
            can_render_bs1=True,
            reason=str(exc),
        )

    external_used = max(0, total_bytes - free_bytes - process_reserved)

    if min_free_bytes is not None:
        required_free = min_free_bytes
    else:
        gb = (
            _DEFAULT_MIN_FREE_LOADED_GB
            if model_already_loaded
            else _DEFAULT_MIN_FREE_UNLOADED_GB
        )
        # Never demand more than 35% of total VRAM on smaller GPUs.
        required_free = min(int(gb * (1024**3)), int(total_bytes * 0.35))

    can_render = free_bytes >= required_free
    # Consider another process contending if external usage is > 256 MiB and
    # leaves us below the bs=1 safety threshold.
    busy_other = (not can_render) and (external_used > 256 * 1024 * 1024)
    reason = None
    if not can_render:
        free_gb = free_bytes / (1024**3)
        req_gb = required_free / (1024**3)
        if busy_other:
            ext_gb = external_used / (1024**3)
            reason = (
                f"GPU contended by external process ({ext_gb:.2f} GiB external, "
                f"{free_gb:.2f} GiB free < {req_gb:.2f} GiB required for bs=1)"
            )
        else:
            reason = (
                f"Insufficient free VRAM for bs=1 "
                f"({free_gb:.2f} GiB free < {req_gb:.2f} GiB required)"
            )

    return GpuStatus(
        device=device,
        gpu_name=gpu_name,
        free_vram_bytes=free_bytes,
        total_vram_bytes=total_bytes,
        process_reserved_bytes=process_reserved,
        external_used_bytes=external_used,
        busy_other_process=busy_other,
        can_render_bs1=can_render,
        reason=reason,
    )
