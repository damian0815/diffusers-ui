from dataclasses import dataclass, field
from pathlib import Path
import os

import torch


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
    images_dir: Path = field(default_factory=lambda: Path("images"))
    thumbnails_dir: Path = field(default_factory=lambda: Path("images/thumbs"))
    models_json: Path = field(default_factory=lambda: Path("models.json"))
    loras_json: Path = field(default_factory=lambda: Path("loras.json"))
    db_url: str = "sqlite+aiosqlite:///gallery.db"
    thumbnail_size: tuple[int, int] = (256, 256)
    # Output format for generated images: "jpg" (much smaller on disk, lossy)
    # or "png" (lossless). Existing .png records keep working either way.
    image_format: str = "jpg"
    jpeg_quality: int = 95
    batch_window_s: float = 0.3   # how long to wait collecting items before batching
    loras_dir: Path = field(default_factory=lambda: Path("loras"))
    embeddings_dir: Path = field(default_factory=lambda: Path("embeddings"))
    # SANA "trained CFG null" sidecars (diffusers-ui-vus). The diffusers
    # conversion of SANA drops the transformer's y_embedder.y_embedding buffer
    # — the exact conditioning CFG-drop saw during training — so it must be
    # recovered from the official raw .pth into
    # ``<sana_null_embeds_dir>/<model source basename>[_diffusers stripped].safetensors``
    # (key "y_embedding", [seq_len, caption_channels], fp32). When present, the
    # sana encoder uses it as the CFG unconditional for items with a blank
    # negative prompt; when absent, behavior is unchanged (encoded "" as before).
    sana_null_embeds_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DIFFUSERS_UI_SANA_NULL_EMBEDS_DIR", "sana_null_embeds")
        )
    )
    # BSF (Block-Sparse Featurizer) explorer runs (diffusers-ui-fmq): each run
    # lives in ``<bsf_dir>/<run_name>/`` with bsf_weights.safetensors,
    # config.json, stats.json and an index/ of top-patch thumbnails.
    bsf_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("DIFFUSERS_UI_BSF_DIR", "bsf"))
    )
    preview_every_n_steps: int = 1
    # Preview method: "taesd" (higher quality, uses tiny neural decoder) or
    # "approx" (linear RGB projection — fast, no extra weights required).
    preview_method: str = "taesd"
    device: str = field(default_factory=_detect_device)
    seed_device: str = 'cpu'
    # Modern-base int8 (TorchAO) load mode on low-host-RAM boxes
    # (diffusers-ui-jnh): without a device_map, diffusers materializes the
    # full bf16 weights on CPU before quantizing (~23 GB host peak for
    # Z-Image-Turbo), which the Linux OOM killer ends on ~16 GB-RAM rigs.
    # "auto" (default) switches that load to an explicit all-CUDA device_map
    # dispatch when MemAvailable is too low; "on"/"off" force the choice.
    low_ram_int8_load: str = field(
        default_factory=lambda: os.environ.get(
            "DIFFUSERS_UI_LOW_RAM_INT8_LOAD", "auto"
        )
    )

    @property
    def dtype(self) -> torch.dtype:
        if self.device == "cuda":
            # float16 is required for Flash Attention 2 on Ampere/Ada GPUs (e.g. RTX 3090)
            return torch.bfloat16
        elif self.device == "mps":
            return torch.float32
        elif self.device == "cpu":
            return torch.float32
        else:
            raise NotImplementedError(f"Unhandled device {self.device}")

    @property
    def vae_dtype(self) -> torch.dtype:
        return torch.float32


# Singleton — import this everywhere
settings = Settings()

