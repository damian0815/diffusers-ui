"""Remote GPU pool registry and RemotePoolBackend with round-robin failover.

Torch-free so the thin client can manage remote GPU render nodes without any
GPU packages installed.
"""
from __future__ import annotations

import asyncio
import base64
from dataclasses import asdict, dataclass, field
import json
import logging
import os
from pathlib import Path
import tempfile
import time
import uuid
from typing import Any, AsyncIterator, Callable

import httpx

from backend.config import settings
from backend.domain import QueueItem
from backend.render_backend.assets import (
    FileHashCache,
    collect_batch_assets,
    sync_batch_assets,
)
from backend.render_backend.protocol import (
    BackendLifecycle,
    BackendUnavailableEvent,
    BatchCancelledEvent,
    BatchCompletedEvent,
    BatchFailedEvent,
    BatchOomEvent,
    BatchProcessingEvent,
    CompletedGeneration,
    LifecycleConfig,
    ManualLifecycle,
    ModelLoadingEvent,
    PreviewFrameEvent,
    RenderEvent,
    RenderStatusEvent,
    StepProgressEvent,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Persistent backend pool configuration & registry
# ---------------------------------------------------------------------------

@dataclass
class RenderBackendConfig:
    """Persisted configuration for one remote GPU render node."""

    id: str
    name: str
    url: str
    token: str = ""
    enabled: bool = True
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)

    def normalized_url(self) -> str:
        return self.url.strip().rstrip("/")

    def to_dict(self, *, include_token: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "url": self.normalized_url(),
            "enabled": self.enabled,
            "lifecycle": self.lifecycle.to_dict(),
            "has_token": bool(self.token),
        }
        if include_token:
            data["token"] = self.token
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RenderBackendConfig":
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:12]),
            name=str(data.get("name") or "Remote GPU"),
            url=str(data.get("url") or "").strip().rstrip("/"),
            token=str(data.get("token") or ""),
            enabled=bool(data.get("enabled", True)),
            lifecycle=LifecycleConfig.from_dict(data.get("lifecycle")),
        )


def build_lifecycle(config: LifecycleConfig) -> BackendLifecycle:
    """Instantiate a BackendLifecycle for *config* (manual no-op in v1)."""
    return ManualLifecycle(config)


class RenderBackendRegistry:
    """JSON-persisted registry of remote render backends."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else settings.render_backends_json
        self._backends: dict[str, RenderBackendConfig] = {}
        self._order: list[str] = []
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> None:
        self._backends.clear()
        self._order.clear()
        if not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else raw.get("backends", [])
            for entry in items:
                cfg = RenderBackendConfig.from_dict(entry)
                if cfg.id not in self._backends:
                    self._backends[cfg.id] = cfg
                    self._order.append(cfg.id)
        except Exception:
            logger.exception("Failed to load render backends from %s", self._path)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = [self._backends[bid].to_dict(include_token=True) for bid in self._order]
        fd, tmp_name = tempfile.mkstemp(
            prefix=".render_backends.", suffix=".tmp", dir=str(self._path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_name, self._path)
        except BaseException:
            try:
                Path(tmp_name).unlink(missing_ok=True)
            except Exception:
                pass
            raise

    def all(self) -> list[RenderBackendConfig]:
        return [self._backends[bid] for bid in self._order if bid in self._backends]

    def enabled(self) -> list[RenderBackendConfig]:
        return [b for b in self.all() if b.enabled]

    def get(self, backend_id: str) -> RenderBackendConfig | None:
        return self._backends.get(backend_id)

    def add(
        self,
        *,
        name: str,
        url: str,
        token: str = "",
        enabled: bool = True,
        lifecycle: LifecycleConfig | dict[str, Any] | None = None,
        backend_id: str | None = None,
    ) -> RenderBackendConfig:
        lc = (
            lifecycle
            if isinstance(lifecycle, LifecycleConfig)
            else LifecycleConfig.from_dict(lifecycle)
        )
        bid = backend_id or uuid.uuid4().hex[:12]
        if bid in self._backends:
            raise ValueError(f"Render backend id {bid!r} already exists")
        cfg = RenderBackendConfig(
            id=bid,
            name=name.strip() or "Remote GPU",
            url=url.strip().rstrip("/"),
            token=token,
            enabled=enabled,
            lifecycle=lc,
        )
        self._backends[bid] = cfg
        self._order.append(bid)
        self._save()
        return cfg

    def update(self, backend_id: str, **updates: Any) -> RenderBackendConfig:
        cfg = self._backends.get(backend_id)
        if cfg is None:
            raise KeyError(f"Render backend {backend_id!r} not found")
        if "name" in updates and updates["name"] is not None:
            cfg.name = str(updates["name"]).strip() or cfg.name
        if "url" in updates and updates["url"] is not None:
            cfg.url = str(updates["url"]).strip().rstrip("/")
        if "token" in updates and updates["token"] is not None:
            cfg.token = str(updates["token"])
        if "enabled" in updates and updates["enabled"] is not None:
            cfg.enabled = bool(updates["enabled"])
        if "lifecycle" in updates and updates["lifecycle"] is not None:
            lc = updates["lifecycle"]
            cfg.lifecycle = (
                lc if isinstance(lc, LifecycleConfig) else LifecycleConfig.from_dict(lc)
            )
        self._save()
        return cfg

    def remove(self, backend_id: str) -> bool:
        if backend_id not in self._backends:
            return False
        del self._backends[backend_id]
        self._order = [bid for bid in self._order if bid != backend_id]
        self._save()
        return True


# ---------------------------------------------------------------------------
# Per-backend runtime health / cooldown state
# ---------------------------------------------------------------------------

@dataclass
class BackendRuntimeState:
    status: str = "unknown"  # unknown | ready | busy | offline | cooldown | rendering
    cooldown_until: float = 0.0
    last_error: str | None = None
    last_probe_at: float | None = None
    loaded_model_key: str | None = None
    max_batch_size: int = 1
    probe_batch_size: int = 1
    gpu: dict[str, Any] | None = None
    activity: dict[str, Any] | None = None

    def cooldown_remaining_s(self, now: float | None = None) -> float:
        t = time.monotonic() if now is None else now
        return max(0.0, self.cooldown_until - t)

    def in_cooldown(self, now: float | None = None) -> bool:
        return self.cooldown_remaining_s(now) > 0.0


def _auth_headers(cfg: RenderBackendConfig) -> dict[str, str]:
    if cfg.token:
        return {"Authorization": f"Bearer {cfg.token}"}
    return {}


def _model_entry_to_payload(entry, *, backend_id: str | None = None) -> dict[str, Any]:
    if hasattr(entry, "source_for_backend"):
        source, source_type = entry.source_for_backend(backend_id)
    else:
        source, source_type = entry.source, entry.source_type
    return {
        "key": entry.key,
        "name": entry.name,
        "base": entry.base,
        "source": source,
        "source_type": source_type,
        "quantization": entry.quantization,
        "vae_tiling": entry.vae_tiling,
        "use_compel": entry.use_compel,
        "cfg_locked": entry.cfg_locked,
        "transformer_override": entry.transformer_override,
        "merge": entry.merge,
    }


# ---------------------------------------------------------------------------
# RemotePoolBackend — round-robin failover across remote GPU render nodes
# ---------------------------------------------------------------------------

class RemotePoolBackend:
    """RenderBackend delegating inference to a pool of remote GPU render nodes."""

    def __init__(
        self,
        registry: RenderBackendRegistry,
        *,
        broadcaster=None,
        lora_registry=None,
        embedding_service=None,
        images_dir_getter: Callable[[], Path] | None = None,
        loras_dir_getter: Callable[[], Path] | None = None,
        client_factory: Callable[[RenderBackendConfig], httpx.AsyncClient] | None = None,
        lifecycle_factory: Callable[[RenderBackendConfig], BackendLifecycle] | None = None,
        cooldown_s: float = 30.0,
        backoff_initial_s: float = 2.0,
        backoff_max_s: float = 30.0,
        connect_timeout_s: float = 5.0,
        read_timeout_s: float = 1800.0,
    ) -> None:
        self._registry = registry
        self._broadcaster = broadcaster
        self._lora_registry = lora_registry
        self._embedding_service = embedding_service
        self._images_dir_getter = images_dir_getter or (lambda: settings.images_dir)
        self._loras_dir_getter = loras_dir_getter or (lambda: settings.loras_dir)
        self._client_factory = client_factory
        self._lifecycle_factory = lifecycle_factory or (
            lambda cfg: build_lifecycle(cfg.lifecycle)
        )
        self._cooldown_s = cooldown_s
        self._backoff_initial_s = backoff_initial_s
        self._backoff_max_s = backoff_max_s
        self._connect_timeout_s = connect_timeout_s
        self._read_timeout_s = read_timeout_s

        self._hash_cache = FileHashCache()
        self._states: dict[str, BackendRuntimeState] = {}
        self._lifecycles: dict[str, BackendLifecycle] = {}
        self._rr_cursor: int = 0
        self._selected_backend_id: str | None = None
        self._active_backend: RenderBackendConfig | None = None
        self._last_loaded_model_key: str | None = None
        self._max_batch_size_override: int = 0
        self._last_probe_batch_size: int = 1
        self._vae_slicing: bool = False

        self._all_unavailable: bool = False
        self._backoff_s: float = backoff_initial_s
        self._next_retry_at: float | None = None
        self._retry_now_event = asyncio.Event()
        self._cancel_requested: bool = False

    # ------------------------------------------------------------------
    # RenderBackend properties & settings
    # ------------------------------------------------------------------

    @property
    def registry(self) -> RenderBackendRegistry:
        return self._registry

    @property
    def loaded_model_key(self) -> str | None:
        if self._selected_backend_id:
            st = self._states.get(self._selected_backend_id)
            if st and st.loaded_model_key:
                return st.loaded_model_key
        return self._last_loaded_model_key

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size_override

    @property
    def probe_batch_size(self) -> int:
        return self._last_probe_batch_size

    @property
    def vae_slicing(self) -> bool:
        return self._vae_slicing

    def set_max_batch_size(self, n: int) -> None:
        self._max_batch_size_override = max(0, int(n))

    def set_vae_slicing(self, enabled: bool) -> None:
        self._vae_slicing = bool(enabled)

    def save_batch_state(self) -> None:
        return None

    def load_batch_state(self) -> None:
        return None

    # ------------------------------------------------------------------
    # Client / state helpers
    # ------------------------------------------------------------------

    def _state_for(self, backend_id: str) -> BackendRuntimeState:
        st = self._states.get(backend_id)
        if st is None:
            st = BackendRuntimeState()
            self._states[backend_id] = st
        return st

    def _lifecycle_for(self, cfg: RenderBackendConfig) -> BackendLifecycle:
        lc = self._lifecycles.get(cfg.id)
        if lc is None:
            lc = self._lifecycle_factory(cfg)
            self._lifecycles[cfg.id] = lc
        return lc

    def _make_client(self, cfg: RenderBackendConfig) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory(cfg)
        timeout = httpx.Timeout(
            connect=self._connect_timeout_s,
            read=self._read_timeout_s,
            write=60.0,
            pool=10.0,
        )
        return httpx.AsyncClient(base_url=cfg.normalized_url(), timeout=timeout)

    def _ordered_enabled(self, *, preferred_id: str | None = None) -> list[RenderBackendConfig]:
        enabled = self._registry.enabled()
        if not enabled:
            return []
        start = self._rr_cursor % len(enabled)
        rotated = enabled[start:] + enabled[:start]
        if preferred_id is not None:
            for idx, cfg in enumerate(rotated):
                if cfg.id == preferred_id:
                    return [cfg] + rotated[:idx] + rotated[idx + 1 :]
        return rotated

    def _advance_cursor_past(self, backend_id: str) -> None:
        enabled = self._registry.enabled()
        if not enabled:
            self._rr_cursor = 0
            return
        for idx, cfg in enumerate(enabled):
            if cfg.id == backend_id:
                self._rr_cursor = (idx + 1) % len(enabled)
                return

    def _mark_cooldown(self, backend_id: str, status: str, reason: str) -> None:
        st = self._state_for(backend_id)
        st.status = status
        st.last_error = reason
        st.cooldown_until = time.monotonic() + self._cooldown_s
        st.last_probe_at = time.time()

    def _reset_backoff(self) -> None:
        self._all_unavailable = False
        self._backoff_s = self._backoff_initial_s
        self._next_retry_at = None

    # ------------------------------------------------------------------
    # Status snapshot & broadcast
    # ------------------------------------------------------------------

    def pool_status_snapshot(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        retry_in_s = 0.0
        if self._next_retry_at is not None:
            retry_in_s = max(0.0, self._next_retry_at - now_mono)

        backends_out = []
        for cfg in self._registry.all():
            st = self._state_for(cfg.id)
            cd_rem = st.cooldown_remaining_s(now_mono)
            effective_status = st.status
            if not cfg.enabled:
                effective_status = "disabled"
            elif cd_rem > 0 and effective_status not in ("busy", "offline"):
                effective_status = "cooldown"
            backends_out.append({
                **cfg.to_dict(include_token=False),
                "status": effective_status,
                "cooldown_remaining_s": round(cd_rem, 1),
                "last_error": st.last_error,
                "last_probe_at": st.last_probe_at,
                "loaded_model_key": st.loaded_model_key,
                "max_batch_size": st.max_batch_size,
                "gpu": st.gpu,
                "activity": st.activity,
            })

        return {
            "all_unavailable": self._all_unavailable,
            "retry_in_s": round(retry_in_s, 1),
            "enabled_count": len(self._registry.enabled()),
            "total_count": len(backends_out),
            "active_backend_id": self._active_backend.id if self._active_backend else None,
            "backends": backends_out,
        }

    async def _broadcast_pool_status(self) -> None:
        if self._broadcaster is None:
            return
        try:
            await self._broadcaster.broadcast_event(
                "render_pool_status", self.pool_status_snapshot()
            )
        except Exception:
            logger.debug("Failed to broadcast render_pool_status", exc_info=True)

    def retry_now(self) -> None:
        """Clear all cooldowns and immediately wake any backoff wait."""
        for st in self._states.values():
            st.cooldown_until = 0.0
            if st.status in ("cooldown", "offline", "busy"):
                st.status = "unknown"
        self._reset_backoff()
        self._retry_now_event.set()
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._broadcast_pool_status())
        except RuntimeError:
            pass

    # ------------------------------------------------------------------
    # Live probe (used by both selection and REST API)
    # ------------------------------------------------------------------

    async def probe_backend(
        self,
        cfg: RenderBackendConfig,
        *,
        pixel_area: int = 512 * 512,
        model_key: str | None = None,
    ) -> dict[str, Any]:
        st = self._state_for(cfg.id)
        lc = self._lifecycle_for(cfg)
        try:
            await lc.ensure_started()
            params: dict[str, Any] = {"pixel_area": pixel_area}
            if model_key:
                params["model_key"] = model_key
            async with self._make_client(cfg) as client:
                resp = await client.get(
                    "/status", params=params, headers=_auth_headers(cfg)
                )
            if resp.status_code == 401:
                self._mark_cooldown(cfg.id, "offline", "Authentication failed (401)")
                return {"ok": False, "status": "offline", "error": st.last_error}
            if resp.status_code == 503:
                self._mark_cooldown(cfg.id, "busy", "GPU busy (503)")
                return {"ok": False, "status": "busy", "error": st.last_error}
            resp.raise_for_status()
            data = resp.json()
            st.last_probe_at = time.time()
            st.loaded_model_key = data.get("loaded_model_key")
            st.gpu = data.get("gpu")
            st.activity = data.get("activity")
            st.max_batch_size = int(data.get("max_batch_size", 1))
            st.probe_batch_size = int(data.get("probe_batch_size", 1))
            node_status = data.get("status", "ready")
            can_bs1 = bool((st.gpu or {}).get("can_render_bs1", True))
            if node_status != "ready" or not can_bs1 or st.max_batch_size < 1:
                reason = (st.gpu or {}).get("reason") or "Render node busy"
                self._mark_cooldown(cfg.id, "busy", reason)
                return {"ok": False, "status": "busy", "error": reason, "data": data}
            st.status = "ready"
            st.last_error = None
            st.cooldown_until = 0.0
            return {"ok": True, "status": "ready", "data": data}
        except Exception as exc:
            self._mark_cooldown(cfg.id, "offline", str(exc))
            return {"ok": False, "status": "offline", "error": str(exc)}

    async def probe_backend_by_id(self, backend_id: str) -> dict[str, Any]:
        cfg = self._registry.get(backend_id)
        if cfg is None:
            raise KeyError(f"Render backend {backend_id!r} not found")
        res = await self.probe_backend(cfg)
        await self._broadcast_pool_status()
        return res

    # ------------------------------------------------------------------
    # RenderBackend.get_max_batch_size — probe BEFORE dequeue_matching()
    # ------------------------------------------------------------------

    async def get_max_batch_size(
        self, pixel_area: int, model_entry: Any = None
    ) -> int:
        candidates = self._ordered_enabled()
        if not candidates:
            self._selected_backend_id = None
            return 1

        model_key = getattr(model_entry, "key", None)
        now = time.monotonic()

        # First pass skips cooled-down backends; if all are in cooldown, return 1
        # and let render_batch handle backoff/retry.
        for cfg in candidates:
            st = self._state_for(cfg.id)
            if st.in_cooldown(now):
                continue
            res = await self.probe_backend(
                cfg, pixel_area=pixel_area, model_key=model_key
            )
            if res["ok"]:
                self._selected_backend_id = cfg.id
                self._last_probe_batch_size = st.probe_batch_size
                if st.loaded_model_key:
                    self._last_loaded_model_key = st.loaded_model_key
                self._reset_backoff()
                await self._broadcast_pool_status()
                node_bs = max(1, st.max_batch_size)
                if model_entry is not None:
                    try:
                        from backend.pipeline.capabilities import capabilities_for

                        if capabilities_for(model_entry.base).media_type == "video":
                            return 1
                    except KeyError:
                        pass
                if self._max_batch_size_override > 0:
                    return min(node_bs, self._max_batch_size_override)
                return node_bs
            self._advance_cursor_past(cfg.id)

        self._selected_backend_id = None
        await self._broadcast_pool_status()
        return 1

    # ------------------------------------------------------------------
    # RenderBackend.render_batch — streaming NDJSON + round-robin failover
    # ------------------------------------------------------------------

    async def render_batch(
        self, batch: list[QueueItem], model_entry: Any
    ) -> AsyncIterator[RenderEvent]:
        self._cancel_requested = False

        # Collect local assets on the thin client once; missing local files are
        # non-retriable user/data errors.
        has_potential_assets = bool(
            any(item.params.lora_keys for item in batch)
            or batch[0].params.init_image
            or batch[0].params.reference_images
        )
        if has_potential_assets:
            yield RenderStatusEvent(
                stage="hashing_assets",
                message="Preparing local assets…",
                model_name=model_entry.name,
            )
        try:
            manifest = await asyncio.to_thread(
                collect_batch_assets,
                batch,
                hash_cache=self._hash_cache,
                lora_registry=self._lora_registry,
                embedding_service=self._embedding_service,
                images_dir=self._images_dir_getter(),
                loras_dir=self._loras_dir_getter(),
            )
        except FileNotFoundError as exc:
            yield BatchFailedEvent(error=str(exc), preflight=True)
            return

        candidates = self._ordered_enabled(preferred_id=self._selected_backend_id)
        self._selected_backend_id = None

        if not candidates:
            delay = await self._wait_backoff("No remote render backends enabled")
            yield BackendUnavailableEvent(
                reason="No remote render backends enabled", retry_after_s=delay
            )
            return

        now = time.monotonic()
        active_candidates = [c for c in candidates if not self._state_for(c.id).in_cooldown(now)]
        if not active_candidates:
            # All enabled backends are in cooldown — wait backoff or retry_now.
            delay = await self._wait_backoff("All remote render backends are in cooldown")
            yield BackendUnavailableEvent(
                reason="All remote render backends are in cooldown",
                retry_after_s=delay,
            )
            return

        base_payload = {
            "items": [
                {"item_id": item.item_id, "params": asdict(item.params)}
                for item in batch
            ],
            "assets": manifest.to_render_assets_payload(),
            "vae_slicing": self._vae_slicing,
        }

        last_reason = "All remote render backends unavailable"

        for cfg in active_candidates:
            st = self._state_for(cfg.id)
            lc = self._lifecycle_for(cfg)
            self._advance_cursor_past(cfg.id)
            payload = {
                "model": _model_entry_to_payload(model_entry, backend_id=cfg.id),
                **base_payload,
            }

            try:
                await lc.ensure_started()
            except Exception as exc:
                last_reason = f"{cfg.name}: lifecycle error: {exc}"
                self._mark_cooldown(cfg.id, "offline", last_reason)
                continue

            headers = _auth_headers(cfg)
            yielded_processing = False
            terminal_received = False

            try:
                async with self._make_client(cfg) as client:
                    self._active_backend = cfg
                    st.status = "rendering"
                    await self._broadcast_pool_status()

                    # 1. Sync missing SHA-256 assets before starting render,
                    #    streaming live upload progress & ETA.
                    async for sync_ev in self._stream_asset_sync(
                        client, cfg, headers, manifest, model_entry.name
                    ):
                        st.activity = sync_ev.to_dict()
                        yield sync_ev

                    # 2. Stream NDJSON from POST /render/batch.
                    async with client.stream(
                        "POST", "/render/batch", json=payload, headers=headers
                    ) as resp:
                        if resp.status_code == 503:
                            await resp.aread()
                            last_reason = f"{cfg.name}: GPU busy (503)"
                            self._mark_cooldown(cfg.id, "busy", last_reason)
                            continue
                        if resp.status_code == 404:
                            await resp.aread()
                            last_reason = f"{cfg.name}: model unavailable (404)"
                            self._mark_cooldown(cfg.id, "cooldown", last_reason)
                            continue
                        if resp.status_code >= 500:
                            await resp.aread()
                            last_reason = f"{cfg.name}: server error ({resp.status_code})"
                            self._mark_cooldown(cfg.id, "offline", last_reason)
                            continue
                        if resp.status_code >= 400:
                            body_bytes = await resp.aread()
                            detail = body_bytes.decode("utf-8", errors="replace")
                            yield BatchFailedEvent(
                                error=f"Render node {cfg.name} rejected batch ({resp.status_code}): {detail}",
                                preflight=True,
                                backend_id=cfg.id,
                            )
                            return

                        async for line in resp.aiter_lines():
                            line = line.strip()
                            if not line:
                                continue
                            ev_data = json.loads(line)
                            ev_type = ev_data.get("type")

                            if ev_type == "status":
                                status_ev = RenderStatusEvent.from_dict(ev_data)
                                status_ev.backend_id = cfg.id
                                status_ev.backend_name = cfg.name
                                if not status_ev.model_name:
                                    status_ev.model_name = model_entry.name
                                st.activity = status_ev.to_dict()
                                yield status_ev
                            elif ev_type == "loading":
                                yield ModelLoadingEvent(
                                    model_key=ev_data.get("model_key", model_entry.key),
                                    model_name=ev_data.get("model_name", model_entry.name),
                                    backend_id=cfg.id,
                                )
                            elif ev_type == "processing":
                                yielded_processing = True
                                st.activity = RenderStatusEvent(
                                    stage="rendering",
                                    message=f"Rendering on {cfg.name}…",
                                    model_name=model_entry.name,
                                    backend_id=cfg.id,
                                    backend_name=cfg.name,
                                ).to_dict()
                                yield BatchProcessingEvent(
                                    item_ids=ev_data.get("item_ids", [i.item_id for i in batch]),
                                    backend_id=cfg.id,
                                )
                            elif ev_type == "progress":
                                step = int(ev_data["step"])
                                total_steps = int(ev_data["total_steps"])
                                prog = (
                                    round(min(1.0, max(0.0, step / total_steps)), 4)
                                    if total_steps > 0
                                    else None
                                )
                                st.activity = RenderStatusEvent(
                                    stage="rendering",
                                    message=f"Rendering step {step}/{total_steps}…",
                                    progress=prog,
                                    items_done=step,
                                    items_total=total_steps,
                                    model_name=model_entry.name,
                                    backend_id=cfg.id,
                                    backend_name=cfg.name,
                                ).to_dict()
                                yield StepProgressEvent(
                                    item_id=int(ev_data["item_id"]),
                                    step=step,
                                    total_steps=total_steps,
                                    backend_id=cfg.id,
                                    backend_name=cfg.name,
                                )
                            elif ev_type == "preview":
                                yield PreviewFrameEvent(
                                    item_id=int(ev_data["item_id"]),
                                    step=int(ev_data["step"]),
                                    total_steps=int(ev_data["total_steps"]),
                                    jpeg_bytes=base64.b64decode(ev_data["image_b64"]),
                                    backend_id=cfg.id,
                                )
                            elif ev_type == "completed":
                                terminal_received = True
                                images = [
                                    CompletedGeneration(
                                        item_id=int(row["item_id"]),
                                        image_bytes=(
                                            base64.b64decode(row["image_b64"])
                                            if row.get("image_b64")
                                            else None
                                        ),
                                        width=row.get("width"),
                                        height=row.get("height"),
                                        effective_null_conditioning=row.get(
                                            "effective_null_conditioning"
                                        ),
                                        effective_negative_prompt=row.get(
                                            "effective_negative_prompt"
                                        ),
                                        nag_ran=bool(row.get("nag_ran", False)),
                                        media_type=row.get("media_type") or "image",
                                        video_bytes=(
                                            base64.b64decode(row["video_b64"])
                                            if row.get("video_b64")
                                            else None
                                        ),
                                        num_frames=row.get("num_frames"),
                                        fps=row.get("fps"),
                                    )
                                    for row in ev_data.get("images", [])
                                ]
                                st.status = "ready"
                                st.last_error = None
                                st.loaded_model_key = model_entry.key
                                self._last_loaded_model_key = model_entry.key
                                self._reset_backoff()
                                yield BatchCompletedEvent(
                                    images=images,
                                    elapsed_seconds=float(ev_data.get("elapsed_seconds", 0.0)),
                                    backend_id=cfg.id,
                                )
                                return
                            elif ev_type == "cancelled":
                                terminal_received = True
                                st.status = "ready"
                                yield BatchCancelledEvent(backend_id=cfg.id)
                                return
                            elif ev_type == "oom":
                                terminal_received = True
                                st.status = "ready"
                                yield BatchOomEvent(
                                    error=str(ev_data.get("error", "OOM")),
                                    batch_size=int(ev_data.get("batch_size", len(batch))),
                                    backend_id=cfg.id,
                                )
                                return
                            elif ev_type == "failed":
                                terminal_received = True
                                st.status = "ready"
                                yield BatchFailedEvent(
                                    error=str(ev_data.get("error", "Render failed")),
                                    preflight=bool(ev_data.get("preflight", False)),
                                    backend_id=cfg.id,
                                )
                                return

                # Stream closed without a terminal event -> mid-batch disconnect!
                if not terminal_received:
                    last_reason = f"{cfg.name}: stream disconnected before completion"
                    self._mark_cooldown(cfg.id, "offline", last_reason)
                    if yielded_processing:
                        await self._broadcast_pool_status()
                        yield BackendUnavailableEvent(
                            reason=last_reason, retry_after_s=0.0, backend_id=cfg.id
                        )
                        return
                    continue

            except (httpx.HTTPError, OSError, json.JSONDecodeError) as exc:
                last_reason = f"{cfg.name}: connection/stream error: {exc}"
                logger.warning("Remote render backend %s failed: %s", cfg.name, exc)
                self._mark_cooldown(cfg.id, "offline", last_reason)
                if yielded_processing:
                    await self._broadcast_pool_status()
                    yield BackendUnavailableEvent(
                        reason=last_reason, retry_after_s=0.0, backend_id=cfg.id
                    )
                    return
                continue
            finally:
                st.activity = None
                if self._active_backend is cfg:
                    self._active_backend = None
                if st.status == "rendering":
                    st.status = "ready" if not st.in_cooldown() else st.status
                await self._broadcast_pool_status()

        # Full pass exhausted all backends -> enter backoff and keep items pending.
        delay = await self._wait_backoff(last_reason)
        yield BackendUnavailableEvent(reason=last_reason, retry_after_s=delay)

    async def _stream_asset_sync(
        self,
        client: httpx.AsyncClient,
        cfg: RenderBackendConfig,
        headers: dict[str, str],
        manifest,
        model_name: str,
    ) -> AsyncIterator[RenderStatusEvent]:
        """Run ``sync_batch_assets`` while yielding ``RenderStatusEvent``s live."""
        if manifest.is_empty:
            return

        status_queue: asyncio.Queue[RenderStatusEvent | None] = asyncio.Queue()

        def _on_progress(event: RenderStatusEvent) -> None:
            event.backend_id = cfg.id
            event.backend_name = cfg.name
            event.model_name = model_name
            status_queue.put_nowait(event)

        async def _run_sync() -> None:
            try:
                await sync_batch_assets(
                    client,
                    str(client.base_url),
                    headers,
                    manifest,
                    on_progress=_on_progress,
                )
            finally:
                await status_queue.put(None)

        sync_task = asyncio.create_task(_run_sync())
        try:
            while True:
                ev = await status_queue.get()
                if ev is None:
                    break
                yield ev
            await sync_task
        finally:
            if not sync_task.done():
                sync_task.cancel()
                try:
                    await sync_task
                except BaseException:
                    pass

    async def _wait_backoff(self, reason: str) -> float:
        self._all_unavailable = True
        delay = self._backoff_s
        self._next_retry_at = time.monotonic() + delay
        self._retry_now_event.clear()
        logger.warning(
            "All remote render backends unavailable (%s) — backing off %.1fs",
            reason,
            delay,
        )
        await self._broadcast_pool_status()
        try:
            await asyncio.wait_for(self._retry_now_event.wait(), timeout=delay)
        except asyncio.TimeoutError:
            self._backoff_s = min(self._backoff_s * 2.0, self._backoff_max_s)
        finally:
            self._next_retry_at = None
        return delay

    # ------------------------------------------------------------------
    # Cancellation & model unload
    # ------------------------------------------------------------------

    def request_cancel(self) -> None:
        self._cancel_requested = True
        cfg = self._active_backend
        if cfg is None:
            return
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._send_cancel(cfg))
        except RuntimeError:
            pass

    async def cancel(self) -> None:
        self._cancel_requested = True
        cfg = self._active_backend
        if cfg is not None:
            await self._send_cancel(cfg)

    async def _send_cancel(self, cfg: RenderBackendConfig) -> None:
        try:
            async with self._make_client(cfg) as client:
                await client.post("/render/cancel", headers=_auth_headers(cfg))
        except Exception as exc:
            logger.warning("Failed to send cancel to render node %s: %s", cfg.name, exc)

    async def unload_model(self, backend_id: str | None = None) -> bool:
        targets = (
            [cfg]
            if backend_id is not None and (cfg := self._registry.get(backend_id)) is not None
            else self._registry.enabled()
        )
        any_unloaded = False
        for cfg in targets:
            try:
                async with self._make_client(cfg) as client:
                    resp = await client.post("/model/unload", headers=_auth_headers(cfg))
                if resp.status_code == 200 and resp.json().get("unloaded"):
                    any_unloaded = True
                    st = self._state_for(cfg.id)
                    st.loaded_model_key = None
            except Exception as exc:
                logger.warning("Failed to unload model on %s: %s", cfg.name, exc)
        if any_unloaded:
            self._last_loaded_model_key = None
            await self._broadcast_pool_status()
        return any_unloaded
