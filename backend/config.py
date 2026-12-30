from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def torch_available() -> bool:
    """Return True if PyTorch is importable in the current Python environment."""
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def resolve_runtime_mode(mode: str | None = None) -> str:
    """Resolve DIFFUSERS_UI_MODE ('local' | 'remote') to 'local' or 'remote'.

    Defaults to 'local'.
    """
    raw = (
        mode if mode is not None else os.environ.get("DIFFUSERS_UI_MODE", "local")
    ).strip().lower()
    if not raw or raw == "local":
        return "local"
    if raw == "remote":
        return "remote"
    raise ValueError(f"Invalid runtime mode {raw!r}: expected 'local' or 'remote'.")


def _detect_device() -> str:
    """Auto-detect the best available compute device."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8765
    mode: str = field(
        default_factory=lambda: os.environ.get("DIFFUSERS_UI_MODE", "local")
    )
    images_dir: Path = field(default_factory=lambda: Path("images"))
    thumbnails_dir: Path = field(default_factory=lambda: Path("images/thumbs"))
    models_json: Path = field(default_factory=lambda: Path("models.json"))
    loras_json: Path = field(default_factory=lambda: Path("loras.json"))
    render_backends_json: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DIFFUSERS_UI_RENDER_BACKENDS_JSON", "render_backends.json")
        )
    )
    sync_sources_json: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DIFFUSERS_UI_SYNC_SOURCES_JSON", "sync_sources.json")
        )
    )
    workspaces_json: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DIFFUSERS_UI_WORKSPACES_JSON", "workspaces.json")
        )
    )
    db_url: str = "sqlite+aiosqlite:///gallery.db"
    thumbnail_size: tuple[int, int] = (256, 256)
    image_format: str = "jpg"
    jpeg_quality: int = 95
    batch_window_s: float = 0.3
    loras_dir: Path = field(default_factory=lambda: Path("loras"))
    embeddings_dir: Path = field(default_factory=lambda: Path("embeddings"))
    sana_null_embeds_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DIFFUSERS_UI_SANA_NULL_EMBEDS_DIR", "sana_null_embeds")
        )
    )
    bsf_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("DIFFUSERS_UI_BSF_DIR", "bsf"))
    )
    preview_every_n_steps: int = 1
    preview_method: str = "taesd"
    device: str = field(default_factory=_detect_device)
    seed_device: str = "cpu"
    low_ram_int8_load: str = field(
        default_factory=lambda: os.environ.get(
            "DIFFUSERS_UI_LOW_RAM_INT8_LOAD", "auto"
        )
    )

    @property
    def resolved_mode(self) -> str:
        return resolve_runtime_mode(self.mode)

    @property
    def dtype(self) -> "torch.dtype":
        import torch

        if self.device == "cuda":
            return torch.bfloat16
        elif self.device == "mps":
            return torch.float32
        elif self.device == "cpu":
            return torch.float32
        else:
            raise NotImplementedError(f"Unhandled device {self.device}")

    @property
    def vae_dtype(self) -> "torch.dtype":
        import torch

        return torch.float32


# Singleton — import this everywhere
settings = Settings()
