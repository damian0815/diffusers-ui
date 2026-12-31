"""GPU VRAM inspection and bs=1 contention checks for the remote render node."""
from __future__ import annotations

import ctypes
import logging
import os
import sys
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

# Threshold above which non-self VRAM usage counts as external contention.
# When NVML per-PID accounting excludes this process cleanly, 256 MiB is exact.
# When falling back to `total - free - torch.cuda.memory_reserved()`, this
# process's own CUDA driver/cuBLAS/cuDNN context (~300-600 MiB) is not part of
# `memory_reserved()`, so we allow a higher tolerance before blaming another process.
_EXTERNAL_CONTENTION_THRESHOLD_EXACT_BYTES = 256 * 1024 * 1024
_EXTERNAL_CONTENTION_THRESHOLD_ESTIMATED_BYTES = 768 * 1024 * 1024

_NVML_SUCCESS = 0
_NVML_ERROR_INSUFFICIENT_SIZE = 7
_NVML_VALUE_NOT_AVAILABLE = (1 << 64) - 1


class _NvmlProcessInfoV2(ctypes.Structure):
    """Matches NVML ``nvmlProcessInfo_t`` (v2/v3, 24 bytes)."""

    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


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
    process_allocated_bytes: int = 0
    available_vram_bytes: int = 0

    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "gpu_name": self.gpu_name,
            "free_vram_bytes": self.free_vram_bytes,
            "total_vram_bytes": self.total_vram_bytes,
            "process_reserved_bytes": self.process_reserved_bytes,
            "process_allocated_bytes": self.process_allocated_bytes,
            "available_vram_bytes": self.available_vram_bytes,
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
    """Inspect GPU VRAM via ``torch.cuda`` (and NVML when available) and
    determine whether another process is occupying enough VRAM to prevent
    safe bs=1 rendering.

    Always excludes this render node's own reclaimable VRAM so a large model
    already loaded by this process does not mark itself as contended.
    """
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

        device_index = _resolve_cuda_device_index(torch, device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        process_reserved = torch.cuda.memory_reserved(device_index)
        process_allocated = torch.cuda.memory_allocated(device_index)
        gpu_name = torch.cuda.get_device_name(device_index)
        nvml_index = _resolve_nvml_device_index(torch, device_index)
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

    external_used, external_exact = _measure_external_vram(
        nvml_index=nvml_index,
        total_bytes=total_bytes,
        free_bytes=free_bytes,
        process_reserved=process_reserved,
    )
    available_bytes, busy_other, can_render, reason = _evaluate_bs1_capacity(
        total_bytes=total_bytes,
        free_bytes=free_bytes,
        process_reserved=process_reserved,
        process_allocated=process_allocated,
        external_used=external_used,
        external_exact=external_exact,
        model_already_loaded=model_already_loaded,
        min_free_bytes=min_free_bytes,
    )

    return GpuStatus(
        device=device,
        gpu_name=gpu_name,
        free_vram_bytes=free_bytes,
        total_vram_bytes=total_bytes,
        process_reserved_bytes=process_reserved,
        process_allocated_bytes=process_allocated,
        available_vram_bytes=available_bytes,
        external_used_bytes=external_used,
        busy_other_process=busy_other,
        can_render_bs1=can_render,
        reason=reason,
    )


def _evaluate_bs1_capacity(
    *,
    total_bytes: int,
    free_bytes: int,
    process_reserved: int,
    process_allocated: int,
    external_used: int,
    external_exact: bool,
    model_already_loaded: bool,
    min_free_bytes: int | None,
) -> tuple[int, bool, bool, str | None]:
    """Compute VRAM available to this node (excluding self) and bs=1 readiness."""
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

    if model_already_loaded:
        # PyTorch's caching allocator reuses free reserved blocks for activations.
        process_cached_free = max(0, process_reserved - process_allocated)
        available_bytes = free_bytes + process_cached_free
    else:
        # Loading a different model unloads any currently loaded model and
        # flushes this process's PyTorch cache first.
        available_bytes = free_bytes + process_reserved

    ext_threshold = (
        _EXTERNAL_CONTENTION_THRESHOLD_EXACT_BYTES
        if external_exact
        else _EXTERNAL_CONTENTION_THRESHOLD_ESTIMATED_BYTES
    )
    external_present = external_used > ext_threshold

    if available_bytes >= required_free:
        can_render = True
        busy_other = False
    elif model_already_loaded and not external_present:
        # Our own already-loaded model fills most of the GPU with no external
        # contention — do not deadlock behind 503 gpu_busy; let inference run.
        can_render = True
        busy_other = False
    else:
        can_render = False
        busy_other = external_present

    reason = None
    if not can_render:
        avail_gb = available_bytes / (1024**3)
        req_gb = required_free / (1024**3)
        if busy_other:
            ext_gb = external_used / (1024**3)
            reason = (
                f"GPU contended by external process ({ext_gb:.2f} GiB external, "
                f"{avail_gb:.2f} GiB available < {req_gb:.2f} GiB required for bs=1)"
            )
        else:
            reason = (
                f"Insufficient available VRAM for bs=1 "
                f"({avail_gb:.2f} GiB available < {req_gb:.2f} GiB required)"
            )

    return available_bytes, busy_other, can_render, reason


def _resolve_cuda_device_index(torch_mod, device: str) -> int:
    if ":" in device:
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            pass
    try:
        return int(torch_mod.cuda.current_device())
    except Exception:
        return 0


def _resolve_nvml_device_index(torch_mod, device_index: int) -> int:
    getter = getattr(torch_mod.cuda, "_get_nvml_device_index", None)
    if callable(getter):
        try:
            return int(getter(device_index))
        except Exception:
            pass
    return device_index


def _measure_external_vram(
    *,
    nvml_index: int,
    total_bytes: int,
    free_bytes: int,
    process_reserved: int,
) -> tuple[int, bool]:
    """Return ``(external_used_bytes, is_exact_nvml)`` excluding this process."""
    nvml_external = _query_nvml_external_vram(nvml_index, os.getpid())
    if nvml_external is not None:
        return nvml_external, True
    estimated = max(0, total_bytes - free_bytes - process_reserved)
    return estimated, False


def _query_nvml_external_vram(device_index: int, own_pid: int) -> int | None:
    """Query NVML for total VRAM held by PIDs other than *own_pid*.

    Returns ``None`` if NVML is unavailable, reports unknown per-process sizes,
    or PIDs do not match *own_pid* (e.g. isolated container PID namespace).
    """
    lib_name = "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
    try:
        lib = ctypes.CDLL(lib_name)
    except OSError:
        return None

    try:
        if lib.nvmlInit_v2() != _NVML_SUCCESS:
            return None
    except Exception:
        return None

    try:
        handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(
            ctypes.c_uint(device_index), ctypes.byref(handle)
        ) != _NVML_SUCCESS:
            return None

        compute_procs = _read_nvml_process_list(
            lib,
            handle,
            (
                "nvmlDeviceGetComputeRunningProcesses_v3",
                "nvmlDeviceGetComputeRunningProcesses_v2",
            ),
        )
        if compute_procs is None:
            return None

        procs = dict(compute_procs)
        graphics_procs = _read_nvml_process_list(
            lib,
            handle,
            (
                "nvmlDeviceGetGraphicsRunningProcesses_v3",
                "nvmlDeviceGetGraphicsRunningProcesses_v2",
            ),
        )
        if graphics_procs:
            for pid, mem in graphics_procs.items():
                procs[pid] = max(procs.get(pid, 0), mem)

        # In an isolated container PID namespace, NVML reports host PIDs that
        # will not match os.getpid(). Fall back to torch.cuda estimation so we
        # never misclassify our own host-PID as an external process.
        if procs and own_pid not in procs:
            return None

        return sum(mem for pid, mem in procs.items() if pid != own_pid)
    except Exception:
        return None
    finally:
        try:
            lib.nvmlShutdown()
        except Exception:
            pass


def _read_nvml_process_list(
    lib, handle: ctypes.c_void_p, fn_names: tuple[str, ...]
) -> dict[int, int] | None:
    fn = None
    for name in fn_names:
        fn = getattr(lib, name, None)
        if fn is not None:
            break
    if fn is None:
        return None

    capacity = 64
    for _ in range(2):
        count = ctypes.c_uint(capacity)
        buf = (_NvmlProcessInfoV2 * capacity)()
        rc = fn(handle, ctypes.byref(count), buf)
        if rc == _NVML_ERROR_INSUFFICIENT_SIZE and count.value > capacity:
            capacity = count.value
            continue
        if rc != _NVML_SUCCESS:
            return None

        result: dict[int, int] = {}
        for i in range(count.value):
            mem = int(buf[i].usedGpuMemory)
            if mem == _NVML_VALUE_NOT_AVAILABLE:
                return None
            pid = int(buf[i].pid)
            result[pid] = max(result.get(pid, 0), mem)
        return result

    return None
