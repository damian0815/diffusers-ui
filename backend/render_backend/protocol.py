"""Core protocols and event types for render backends and machine lifecycles.

This module is deliberately free of torch/diffusers imports so the thin client
can import it without any GPU packages installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol, Union, runtime_checkable

from backend.domain import QueueItem


# ---------------------------------------------------------------------------
# BackendLifecycle — future-proof hooks for cloud GPU start/stop (Vast/RunPod)
# ---------------------------------------------------------------------------

@dataclass
class LifecycleConfig:
    """Persisted lifecycle configuration for a remote render backend."""

    provider: str = "manual"
    start_cmd: str | None = None
    stop_cmd: str | None = None
    idle_timeout_s: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "start_cmd": self.start_cmd,
            "stop_cmd": self.stop_cmd,
            "idle_timeout_s": self.idle_timeout_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "LifecycleConfig":
        if not data:
            return cls()
        return cls(
            provider=str(data.get("provider") or "manual"),
            start_cmd=data.get("start_cmd"),
            stop_cmd=data.get("stop_cmd"),
            idle_timeout_s=data.get("idle_timeout_s"),
        )


@runtime_checkable
class BackendLifecycle(Protocol):
    """Lifecycle hooks invoked around acquiring/releasing a render node."""

    async def ensure_started(self) -> None:
        """Ensure the underlying render node is running (idempotent)."""
        ...

    async def stop(self) -> None:
        """Stop the underlying render node."""
        ...

    async def is_running(self) -> bool:
        """Return True if the underlying render node is considered running."""
        ...


class ManualLifecycle:
    """No-op lifecycle for manually managed remote GPUs (e.g. over SSH tunnels)."""

    def __init__(self, config: LifecycleConfig | None = None) -> None:
        self.config = config or LifecycleConfig()

    async def ensure_started(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def is_running(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Render events yielded by RenderBackend.render_batch()
# ---------------------------------------------------------------------------

@dataclass
class RenderStatusEvent:
    """Fine-grained status and progress update during prep, asset sync,
    HuggingFace model download, model loading, LoRA application, etc."""

    stage: str
    message: str = ""
    detail: str = ""
    progress: float | None = None
    bytes_done: int | None = None
    bytes_total: int | None = None
    items_done: int | None = None
    items_total: int | None = None
    rate_bps: float | None = None
    eta_seconds: float | None = None
    model_name: str = ""
    backend_id: str | None = None
    backend_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "message": self.message,
            "detail": self.detail,
            "progress": self.progress,
            "bytes_done": self.bytes_done,
            "bytes_total": self.bytes_total,
            "items_done": self.items_done,
            "items_total": self.items_total,
            "rate_bps": self.rate_bps,
            "eta_seconds": self.eta_seconds,
            "model_name": self.model_name,
            "backend_id": self.backend_id,
            "backend_name": self.backend_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RenderStatusEvent":
        return cls(
            stage=str(data.get("stage") or "unknown"),
            message=str(data.get("message") or ""),
            detail=str(data.get("detail") or ""),
            progress=data.get("progress"),
            bytes_done=data.get("bytes_done"),
            bytes_total=data.get("bytes_total"),
            items_done=data.get("items_done"),
            items_total=data.get("items_total"),
            rate_bps=data.get("rate_bps"),
            eta_seconds=data.get("eta_seconds"),
            model_name=str(data.get("model_name") or ""),
            backend_id=data.get("backend_id"),
            backend_name=str(data.get("backend_name") or ""),
        )


@dataclass
class ModelLoadingEvent:
    """Emitted while the backend is loading or switching the model."""

    model_key: str
    model_name: str = ""
    backend_id: str | None = None


@dataclass
class BatchProcessingEvent:
    """Emitted once pre-inference setup succeeded and denoising is starting."""

    item_ids: list[int] = field(default_factory=list)
    backend_id: str | None = None


@dataclass
class StepProgressEvent:
    """Progress update for a denoising step (optional when no preview frame)."""

    item_id: int
    step: int
    total_steps: int
    backend_id: str | None = None
    backend_name: str = ""


@dataclass
class PreviewFrameEvent:
    """Decoded JPEG preview frame for a single queue item."""

    item_id: int
    step: int
    total_steps: int
    jpeg_bytes: bytes
    backend_id: str | None = None


@dataclass
class CompletedGeneration:
    """One rendered image or video and the effective metadata that actually drove it."""

    item_id: int
    pil_image: Any = None
    image_bytes: bytes | None = None
    width: int | None = None
    height: int | None = None
    effective_null_conditioning: str | None = None
    effective_negative_prompt: str | None = None
    nag_ran: bool = False
    media_type: str = "image"
    video_bytes: bytes | None = None
    num_frames: int | None = None
    fps: int | None = None


@dataclass
class BatchCompletedEvent:
    """Terminal success event carrying all rendered generations for the batch."""

    images: list[CompletedGeneration]
    elapsed_seconds: float = 0.0
    backend_id: str | None = None


@dataclass
class BatchCancelledEvent:
    """Terminal event when the batch was aborted via cancel()."""

    backend_id: str | None = None


@dataclass
class BatchFailedEvent:
    """Terminal non-retriable failure event (items should be marked failed)."""

    error: str
    preflight: bool = False
    backend_id: str | None = None


@dataclass
class BatchOomEvent:
    """Out-of-memory failure (worker may halve batch size and retry)."""

    error: str
    batch_size: int
    backend_id: str | None = None


@dataclass
class BackendUnavailableEvent:
    """Retriable backend unavailability (items must stay pending, never failed)."""

    reason: str
    retry_after_s: float = 0.0
    backend_id: str | None = None


RenderEvent = Union[
    RenderStatusEvent,
    ModelLoadingEvent,
    BatchProcessingEvent,
    StepProgressEvent,
    PreviewFrameEvent,
    BatchCompletedEvent,
    BatchCancelledEvent,
    BatchFailedEvent,
    BatchOomEvent,
    BackendUnavailableEvent,
]


# ---------------------------------------------------------------------------
# RenderBackend protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class RenderBackend(Protocol):
    """Execution boundary between PipelineWorker and local/remote GPUs."""

    @property
    def loaded_model_key(self) -> str | None:
        """Key of the model currently loaded on the active backend, if known."""
        ...

    @property
    def max_batch_size(self) -> int:
        """User-configured cap on batch size (0 = auto)."""
        ...

    @property
    def probe_batch_size(self) -> int:
        """Current adaptive probe batch size."""
        ...

    @property
    def vae_slicing(self) -> bool:
        """Whether VAE slicing is forced on."""
        ...

    def set_max_batch_size(self, n: int) -> None:
        """Update user-configured max batch size cap."""
        ...

    def set_vae_slicing(self, enabled: bool) -> None:
        """Toggle VAE slicing."""
        ...

    def save_batch_state(self) -> None:
        """Persist batch-size / VAE slicing state."""
        ...

    def load_batch_state(self) -> None:
        """Restore persisted batch-size / VAE slicing state."""
        ...

    async def get_max_batch_size(
        self, pixel_area: int, model_entry: Any = None
    ) -> int:
        """Return max safe batch size for *pixel_area* before dequeuing extras."""
        ...

    def render_batch(
        self, batch: list[QueueItem], model_entry: Any
    ) -> AsyncIterator[RenderEvent]:
        """Run *batch* on this backend and stream RenderEvent objects."""
        ...

    def request_cancel(self) -> None:
        """Thread-safe, synchronous signal to abort the in-flight batch."""
        ...

    async def cancel(self) -> None:
        """Async cancellation hook for in-flight generation."""
        ...

    async def unload_model(self) -> bool:
        """Unload the currently loaded model to free VRAM. Returns True if unloaded."""
        ...


class UnconfiguredRemoteBackend:
    """Fallback RenderBackend used in thin-client mode when no pool is wired."""

    def __init__(self) -> None:
        self._max_batch_size: int = 0
        self._vae_slicing: bool = False

    @property
    def loaded_model_key(self) -> str | None:
        return None

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    @property
    def probe_batch_size(self) -> int:
        return 1

    @property
    def vae_slicing(self) -> bool:
        return self._vae_slicing

    def set_max_batch_size(self, n: int) -> None:
        self._max_batch_size = max(0, n)

    def set_vae_slicing(self, enabled: bool) -> None:
        self._vae_slicing = bool(enabled)

    def save_batch_state(self) -> None:
        return None

    def load_batch_state(self) -> None:
        return None

    async def get_max_batch_size(
        self, pixel_area: int, model_entry: Any = None
    ) -> int:
        return 1

    async def render_batch(
        self, batch: list[QueueItem], model_entry: Any
    ) -> AsyncIterator[RenderEvent]:
        yield BackendUnavailableEvent(
            reason="No remote render backends configured",
            retry_after_s=5.0,
        )

    def request_cancel(self) -> None:
        return None

    async def cancel(self) -> None:
        return None

    async def unload_model(self) -> bool:
        return False
