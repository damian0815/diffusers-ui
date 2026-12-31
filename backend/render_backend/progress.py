"""Progress, throughput, ETA tracking, and tqdm capture for downloads/uploads.

Torch-free so the thin client can use ``TransferProgressTracker`` without GPU
packages installed; ``TqdmProgressHook`` imports ``tqdm.std`` lazily on enter.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable

from backend.render_backend.protocol import RenderStatusEvent


class TransferProgressTracker:
    """Track byte or item progress with EMA throughput and ETA estimation."""

    def __init__(
        self,
        *,
        total_bytes: int = 0,
        total_items: int = 0,
        min_emit_interval_s: float = 0.25,
        ema_alpha: float = 0.3,
        min_eta_elapsed_s: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._started_at = clock()
        self._last_sample_at = self._started_at
        self._last_sample_bytes = 0
        self._last_emit_at = 0.0
        self._min_emit_interval_s = min_emit_interval_s
        self._ema_alpha = ema_alpha
        self._min_eta_elapsed_s = min_eta_elapsed_s

        self.bytes_done: int = 0
        self.bytes_total: int = max(0, int(total_bytes))
        self.items_done: int = 0
        self.items_total: int = max(0, int(total_items))
        self.detail: str = ""
        self._ema_rate_bps: float | None = None

    def set_totals(
        self, *, total_bytes: int | None = None, total_items: int | None = None
    ) -> None:
        if total_bytes is not None:
            self.bytes_total = max(0, int(total_bytes))
        if total_items is not None:
            self.items_total = max(0, int(total_items))

    def advance(
        self,
        delta_bytes: int = 0,
        *,
        delta_items: int = 0,
        detail: str | None = None,
    ) -> None:
        if delta_bytes > 0:
            self.bytes_done += int(delta_bytes)
        if delta_items > 0:
            self.items_done += int(delta_items)
        if detail is not None:
            self.detail = detail
        self._update_rate()

    def _update_rate(self) -> None:
        now = self._clock()
        dt = now - self._last_sample_at
        db = self.bytes_done - self._last_sample_bytes
        if dt >= 0.1 and db > 0:
            inst_rate = db / dt
            if self._ema_rate_bps is None:
                self._ema_rate_bps = inst_rate
            else:
                self._ema_rate_bps = (
                    self._ema_alpha * inst_rate
                    + (1.0 - self._ema_alpha) * self._ema_rate_bps
                )
            self._last_sample_at = now
            self._last_sample_bytes = self.bytes_done

    def should_emit(self, *, force: bool = False) -> bool:
        now = self._clock()
        if force or self._last_emit_at == 0.0:
            self._last_emit_at = now
            return True
        if (now - self._last_emit_at) >= self._min_emit_interval_s:
            self._last_emit_at = now
            return True
        return False

    def snapshot(self) -> dict[str, Any]:
        now = self._clock()
        elapsed = max(0.0, now - self._started_at)

        rate_bps = self._effective_rate_bps(elapsed)
        progress = self._compute_progress()
        eta_seconds = self._compute_eta(elapsed, rate_bps)

        return {
            "detail": self.detail,
            "progress": round(progress, 4) if progress is not None else None,
            "bytes_done": self.bytes_done if self.bytes_total > 0 or self.bytes_done > 0 else None,
            "bytes_total": self.bytes_total if self.bytes_total > 0 else None,
            "items_done": self.items_done if self.items_total > 0 or self.items_done > 0 else None,
            "items_total": self.items_total if self.items_total > 0 else None,
            "rate_bps": round(rate_bps, 1) if rate_bps is not None else None,
            "eta_seconds": round(eta_seconds, 1) if eta_seconds is not None else None,
        }

    def _effective_rate_bps(self, elapsed: float) -> float | None:
        if self._ema_rate_bps is not None and self._ema_rate_bps > 0:
            return self._ema_rate_bps
        if elapsed >= self._min_eta_elapsed_s and self.bytes_done > 0:
            return self.bytes_done / elapsed
        return None

    def _compute_progress(self) -> float | None:
        if self.bytes_total > 0:
            return min(1.0, max(0.0, self.bytes_done / self.bytes_total))
        if self.items_total > 0:
            return min(1.0, max(0.0, self.items_done / self.items_total))
        return None

    def _compute_eta(self, elapsed: float, rate_bps: float | None) -> float | None:
        if self.bytes_total > 0:
            remaining = max(0, self.bytes_total - self.bytes_done)
            if remaining == 0:
                return 0.0
            if elapsed < self._min_eta_elapsed_s or not rate_bps or rate_bps <= 0:
                return None
            return remaining / rate_bps

        if self.items_total > 0:
            remaining_items = max(0, self.items_total - self.items_done)
            if remaining_items == 0:
                return 0.0
            if elapsed < self._min_eta_elapsed_s or self.items_done <= 0:
                return None
            item_rate = self.items_done / elapsed
            return remaining_items / item_rate if item_rate > 0 else None

        return None


# ---------------------------------------------------------------------------
# tqdm progress hook — captures huggingface_hub & diffusers/transformers bars
# ---------------------------------------------------------------------------

@dataclass
class _TrackedBar:
    kind: str  # "bytes" | "fetch_files" | "load"
    desc: str
    total: int
    n: int = 0
    closed: bool = False
    started_at: float = 0.0


def _clean_desc(desc: str | None) -> str:
    if not desc:
        return ""
    return str(desc).strip().rstrip(":").strip()


def _classify_bar(unit: str | None, unit_scale: Any, desc: str) -> str | None:
    u = (unit or "").strip()
    if u in ("B", "iB", "bytes") or (bool(unit_scale) and u in ("B", "iB")):
        return "bytes"
    lower = desc.lower()
    if "fetching" in lower and "file" in lower:
        return "fetch_files"
    if any(tok in lower for tok in ("loading", "dequant", "downloading", "shard")):
        return "load"
    return None


class TqdmProgressHook:
    """Context manager that intercepts ``tqdm.std.tqdm`` updates during model
    downloads and pipeline loading, emitting ``RenderStatusEvent`` snapshots.

    Captures progress even when ``tqdm`` is instantiated with ``disable=True``
    (e.g. non-TTY / systemd / SSH stderr) because it intercepts before
    ``tqdm``'s early-return guard.
    """

    def __init__(
        self,
        *,
        model_name: str,
        on_status: Callable[[RenderStatusEvent], None],
        min_emit_interval_s: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model_name = model_name
        self._on_status = on_status
        self._min_emit_interval_s = min_emit_interval_s
        self._clock = clock
        self._lock = threading.Lock()
        self._bars: dict[int, _TrackedBar] = {}
        self._dl_tracker = TransferProgressTracker(
            min_emit_interval_s=min_emit_interval_s, clock=clock
        )
        self._last_load_emit_at: float = 0.0
        self._active_stage: str | None = None
        self._originals: dict[str, Any] = {}

    def __enter__(self) -> "TqdmProgressHook":
        from tqdm.std import tqdm as _std_tqdm

        hook = self
        orig_init = _std_tqdm.__init__
        orig_update = _std_tqdm.update
        orig_close = _std_tqdm.close
        orig_set_desc = _std_tqdm.set_description
        orig_set_desc_str = _std_tqdm.set_description_str
        orig_iter = _std_tqdm.__iter__

        self._originals = {
            "__init__": orig_init,
            "update": orig_update,
            "close": orig_close,
            "set_description": orig_set_desc,
            "set_description_str": orig_set_desc_str,
            "__iter__": orig_iter,
        }

        def wrapped_init(bar_self, *args, **kwargs):
            orig_init(bar_self, *args, **kwargs)
            hook._on_bar_init(bar_self, kwargs)

        def wrapped_update(bar_self, n=1):
            if not getattr(bar_self, "_hook_in_iter", False):
                hook._on_bar_update(bar_self, n)
            return orig_update(bar_self, n)

        def wrapped_close(bar_self):
            hook._on_bar_close(bar_self)
            return orig_close(bar_self)

        def wrapped_set_desc(bar_self, desc=None, refresh=True):
            hook._on_bar_desc(bar_self, desc)
            return orig_set_desc(bar_self, desc=desc, refresh=refresh)

        def wrapped_set_desc_str(bar_self, desc=None, refresh=True):
            hook._on_bar_desc(bar_self, desc)
            return orig_set_desc_str(bar_self, desc=desc, refresh=refresh)

        def wrapped_iter(bar_self):
            bar_self._hook_in_iter = True
            try:
                for obj in orig_iter(bar_self):
                    yield obj
                    hook._on_bar_update(bar_self, 1)
            finally:
                bar_self._hook_in_iter = False
                hook._on_bar_close(bar_self)

        _std_tqdm.__init__ = wrapped_init  # type: ignore[method-assign]
        _std_tqdm.update = wrapped_update  # type: ignore[method-assign]
        _std_tqdm.close = wrapped_close  # type: ignore[method-assign]
        _std_tqdm.set_description = wrapped_set_desc  # type: ignore[method-assign]
        _std_tqdm.set_description_str = wrapped_set_desc_str  # type: ignore[method-assign]
        _std_tqdm.__iter__ = wrapped_iter  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._originals:
            return
        from tqdm.std import tqdm as _std_tqdm

        for attr, fn in self._originals.items():
            setattr(_std_tqdm, attr, fn)
        self._originals.clear()

    def _on_bar_init(self, bar: Any, kwargs: dict[str, Any]) -> None:
        desc = _clean_desc(kwargs.get("desc") or getattr(bar, "desc", ""))
        unit = kwargs.get("unit") if "unit" in kwargs else getattr(bar, "unit", None)
        unit_scale = (
            kwargs.get("unit_scale")
            if "unit_scale" in kwargs
            else getattr(bar, "unit_scale", False)
        )
        kind = _classify_bar(unit, unit_scale, desc)
        if kind is None:
            return
        raw_total = kwargs.get("total")
        if raw_total is None:
            raw_total = getattr(bar, "total", None)
        total = int(raw_total) if isinstance(raw_total, (int, float)) and raw_total > 0 else 0
        raw_initial = kwargs.get("initial")
        if raw_initial is None:
            raw_initial = getattr(bar, "initial", 0)
        initial = int(raw_initial) if isinstance(raw_initial, (int, float)) and raw_initial > 0 else 0

        event: RenderStatusEvent | None = None
        with self._lock:
            tracked = _TrackedBar(
                kind=kind,
                desc=desc,
                total=total,
                n=initial,
                started_at=self._clock(),
            )
            self._bars[id(bar)] = tracked
            if kind == "bytes":
                self._sync_dl_totals()
                if initial > 0:
                    self._dl_tracker.advance(initial, detail=desc)
                elif desc:
                    self._dl_tracker.detail = desc
                force = self._active_stage != "downloading_model"
                if self._dl_tracker.should_emit(force=force):
                    event = self._build_download_event()
            elif kind == "fetch_files":
                self._sync_dl_totals()
            elif kind == "load" and not self._has_active_byte_bar():
                event = self._build_load_event(tracked, force=True)

        if event is not None:
            self._safe_emit(event)

    def _on_bar_desc(self, bar: Any, desc: str | None) -> None:
        clean = _clean_desc(desc)
        if not clean:
            return
        with self._lock:
            tracked = self._bars.get(id(bar))
            if tracked is not None:
                tracked.desc = clean
            else:
                unit = getattr(bar, "unit", None)
                unit_scale = getattr(bar, "unit_scale", False)
                kind = _classify_bar(unit, unit_scale, clean)
                if kind is not None:
                    raw_total = getattr(bar, "total", None)
                    total = (
                        int(raw_total)
                        if isinstance(raw_total, (int, float)) and raw_total > 0
                        else 0
                    )
                    self._bars[id(bar)] = _TrackedBar(
                        kind=kind, desc=clean, total=total, started_at=self._clock()
                    )

    def _on_bar_update(self, bar: Any, n: Any) -> None:
        if not isinstance(n, (int, float)) or n <= 0:
            return
        delta = int(n)
        event: RenderStatusEvent | None = None
        with self._lock:
            tracked = self._bars.get(id(bar))
            if tracked is None:
                return
            tracked.n += delta
            if tracked.kind == "bytes":
                self._sync_dl_totals()
                self._dl_tracker.advance(delta, detail=tracked.desc)
                force = self._active_stage != "downloading_model"
                if self._dl_tracker.should_emit(force=force):
                    event = self._build_download_event()
            elif tracked.kind == "fetch_files":
                self._sync_dl_totals()
                if self._has_any_byte_bar() and self._dl_tracker.should_emit(force=False):
                    event = self._build_download_event()
            elif tracked.kind == "load" and not self._has_active_byte_bar():
                event = self._build_load_event(tracked, force=False)

        if event is not None:
            self._safe_emit(event)

    def _on_bar_close(self, bar: Any) -> None:
        event: RenderStatusEvent | None = None
        with self._lock:
            tracked = self._bars.get(id(bar))
            if tracked is None or tracked.closed:
                return
            tracked.closed = True
            if tracked.kind == "bytes":
                self._sync_dl_totals()
                if self._dl_tracker.should_emit(force=True):
                    event = self._build_download_event()
            elif tracked.kind == "load" and not self._has_active_byte_bar():
                event = self._build_load_event(tracked, force=True)

        if event is not None:
            self._safe_emit(event)

    def _has_active_byte_bar(self) -> bool:
        return any(b.kind == "bytes" and not b.closed for b in self._bars.values())

    def _has_any_byte_bar(self) -> bool:
        return any(b.kind == "bytes" for b in self._bars.values())

    def _sync_dl_totals(self) -> None:
        byte_bars = [b for b in self._bars.values() if b.kind == "bytes"]
        total_bytes = sum(b.total for b in byte_bars if b.total > 0)
        fetch_bars = [b for b in self._bars.values() if b.kind == "fetch_files"]
        if fetch_bars:
            items_total = sum(b.total for b in fetch_bars if b.total > 0)
            items_done = sum(b.n for b in fetch_bars)
            self._dl_tracker.items_done = items_done
        else:
            items_total = len(byte_bars)
            self._dl_tracker.items_done = sum(1 for b in byte_bars if b.closed)
        self._dl_tracker.set_totals(total_bytes=total_bytes, total_items=items_total)

    def _build_download_event(self) -> RenderStatusEvent:
        self._active_stage = "downloading_model"
        snap = self._dl_tracker.snapshot()
        return RenderStatusEvent(
            stage="downloading_model",
            message=f"Downloading {self._model_name} from HuggingFace…",
            model_name=self._model_name,
            **snap,
        )

    def _build_load_event(
        self, tracked: _TrackedBar, *, force: bool
    ) -> RenderStatusEvent | None:
        now = self._clock()
        if (
            not force
            and self._active_stage == "loading_model"
            and (now - self._last_load_emit_at) < self._min_emit_interval_s
        ):
            return None
        self._last_load_emit_at = now
        self._active_stage = "loading_model"

        progress: float | None = None
        eta_seconds: float | None = None
        if tracked.total > 0:
            progress = round(min(1.0, max(0.0, tracked.n / tracked.total)), 4)
            elapsed = max(0.0, now - tracked.started_at)
            remaining = max(0, tracked.total - tracked.n)
            if remaining == 0:
                eta_seconds = 0.0
            elif elapsed >= 0.25 and tracked.n > 0:
                eta_seconds = round(remaining / (tracked.n / elapsed), 1)

        return RenderStatusEvent(
            stage="loading_model",
            message=f"Loading {self._model_name}…",
            detail=tracked.desc,
            progress=progress,
            items_done=tracked.n if tracked.total > 0 else None,
            items_total=tracked.total if tracked.total > 0 else None,
            eta_seconds=eta_seconds,
            model_name=self._model_name,
        )

    def _safe_emit(self, event: RenderStatusEvent) -> None:
        try:
            self._on_status(event)
        except Exception:
            pass
