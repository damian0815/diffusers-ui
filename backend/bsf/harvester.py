"""Stage 1 BSF activation harvesting (diffusers-ui-fmq.3).

Turns a set of ``(image, caption)`` pairs — from a folder of companion
``.txt`` files or a diffusers-ui Gallery board — into a shuffled, sharded
``.safetensors`` dataset of SANA mid-denoising **spatial patch activations**
for BSF training (``scripts/train_bsf.py`` — fmq.4).

Math conventions (verified against the installed diffusers
``SanaPipeline.__call__``):

* Latents: ``z = vae.encode(img).latent_dist.sample() * vae.config.scaling_factor``
  — the pipeline's final decode divides by the same factor, so this is the
  distribution the transformer actually sees.
* Flow-match forward noise (``FlowMatchEulerDiscreteScheduler`` sigma
  convention, ``x_t = (1 - sigma) * x0 + sigma * noise``): with normalized
  ``t`` in ``[0, 1]`` used directly as sigma, ``z_t = (1 - t) * z_0 + t * eps``.
* The transformer's timestep argument is ``t * transformer.config.timestep_scale``
  (SANA was trained on the ``[0, scale]`` grid), NOT the normalized ``t``.

Outputs are written incrementally so an interrupted run still yields a
usable partial dataset (shards are self-contained; ``metadata.json`` is
rewritten after every flush).
"""

from __future__ import annotations

import json
import logging
import math
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file
from torch import Tensor

logger = logging.getLogger("backend.bsf.harvester")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
SANA_RESOLUTION_STEP = 32  # BaseSpec(sana).resolution_step — latents are /32


# ---------------------------------------------------------------------------
# Dataset sources
# ---------------------------------------------------------------------------


def _first_nonempty_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0].strip() if stripped else ""


def default_txt_parser(txt_path: Path) -> str:
    """Companion-caption-file parser: whole file, first non-empty line wins."""
    return _first_nonempty_line(txt_path.read_text(errors="replace"))


JSON_CAPTION_MARKER = "<<json>>"


def _caption_value_to_text(value: object, txt_path: Path) -> str:
    """Flatten one JSON caption value to text: strings pass through, tag lists
    are comma-joined, anything else is skipped (logged)."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return ", ".join(_caption_value_to_text(v, txt_path) for v in value).strip()
    if value is None:
        return ""
    logger.warning("%s: ignoring unsupported caption value %r", txt_path, value)
    return ""


def _is_json_caption_file(text: str) -> bool:
    """Marker match is case-insensitive; the payload may start on the same
    line as the marker or on the next."""
    return text[: len(JSON_CAPTION_MARKER)].lower() == JSON_CAPTION_MARKER


def _strip_json_marker(text: str) -> str:
    return text[len(JSON_CAPTION_MARKER):].strip()


def parse_json_captions(text: str, txt_path: Path) -> dict[str, str]:
    """Decode the ``<<json>>`` payload of a caption file.

    ``text`` starts with the marker (tolerated without it); everything after it
    — same line or the next — is a JSON object mapping caption label -> caption.
    """
    payload = _strip_json_marker(text) if _is_json_caption_file(text) else text.strip()
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{txt_path}: text after {JSON_CAPTION_MARKER} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"{txt_path}: expected a JSON object of caption labels, got {type(data).__name__}"
        )
    return {str(k): _caption_value_to_text(v, txt_path) for k, v in data.items()}


class CompanionCaptionParser:
    """Parser for companion ``.txt`` files in either of two layouts.

    * plain text — first non-empty line is the caption (:func:`default_txt_parser`);
    * ``<<json>>`` + a JSON object — several captions of different styles,
      keyed by caption label.

    ``caption_label`` picks which label to harvest. Without it a single-label
    file is used as-is, and a multi-label file raises ``ValueError`` listing
    its keys rather than guessing a caption style for the whole dataset.

    When the configured label is absent from one file, a caption *must* still
    be chosen: a random available label is picked per file, seeded from the
    file path so the choice is stable across reruns and across the source's
    ``len()``/``iter()`` passes (no seed plumbing, no silent empty caption).
    Occurrences are counted and reported once via :meth:`log_summary`.
    """

    def __init__(self, caption_label: str | None = None):
        self.caption_label = caption_label
        self.missing_label_files = 0
        self._warned = False

    def _pick_available_label(self, captions: dict[str, str], txt_path: Path) -> str:
        self.missing_label_files += 1
        if not self._warned:
            self._warned = True
            logger.warning(
                "caption label %r not in %s (available: %s) — picking one at random per file "
                "(counted, reported once at the end of the scan)",
                self.caption_label, txt_path, sorted(captions),
            )
        candidates = sorted(k for k, v in captions.items() if v) or sorted(captions)
        return random.Random(str(txt_path)).choice(candidates)

    def __call__(self, txt_path: Path) -> str:
        text = txt_path.read_text(errors="replace").strip()
        if not text:
            return ""
        if not _is_json_caption_file(text):
            return _first_nonempty_line(text)

        captions = parse_json_captions(text, txt_path)
        if not captions:
            logger.warning("%s: %s payload is an empty object (empty caption)", txt_path, JSON_CAPTION_MARKER)
            return ""
        if self.caption_label is None:
            if len(captions) > 1:
                raise ValueError(
                    f"{txt_path}: {JSON_CAPTION_MARKER} captions has {len(captions)} labels "
                    f"{sorted(captions)} — pass caption_label=... (--caption-label) to pick one"
                )
            label = next(iter(captions))
        elif self.caption_label in captions:
            label = self.caption_label
        else:
            label = self._pick_available_label(captions, txt_path)
        return captions[label]

    def log_summary(self) -> None:
        if self.missing_label_files:
            logger.info(
                "CompanionCaptionParser: %d caption file(s) lacked label %r (a random available label was used)",
                self.missing_label_files, self.caption_label,
            )


class CaptionImageSource:
    """Pluggable iterator of ``(image_path, caption)`` pairs."""

    def __iter__(self) -> Iterator[tuple[Path, str]]:
        raise NotImplementedError

    def __len__(self) -> int:  # optional, for progress reporting
        raise NotImplementedError


class FolderCaptionSource(CaptionImageSource):
    """Directory of images with companion ``.txt`` captions (same stem,
    case-insensitive match). Missing caption files fall back to an empty
    string and the count is logged at the end of iteration.

    Caption files may use either layout described by
    :class:`CompanionCaptionParser` (plain text, or ``<<json>>`` plus a dict of
    captions keyed by label). ``caption_label`` selects the label for the JSON
    layout; ``parse_caption`` replaces the whole parser (e.g. for a project-
    specific convention) and is mutually exclusive with ``caption_label``.
    Pairs are built once and cached, so ``len()``/``iter()`` do not re-scan.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        caption_label: str | None = None,
        parse_caption: Callable[[Path], str] | None = None,
    ):
        if parse_caption is not None and caption_label is not None:
            raise ValueError(
                "pass either caption_label or parse_caption, not both — parse_caption bypasses label selection"
            )
        self.dataset_dir = Path(dataset_dir)
        self.caption_parser = None if parse_caption is not None else CompanionCaptionParser(caption_label)
        self.parse_caption = parse_caption if parse_caption is not None else self.caption_parser
        self._cached_pairs: list[tuple[Path, str]] | None = None

    def _pairs(self) -> list[tuple[Path, str]]:
        if self._cached_pairs is not None:
            return self._cached_pairs
        txt_index: dict[str, Path] = {
            p.stem.lower(): p for p in self.dataset_dir.rglob("*.txt")
        }
        pairs: list[tuple[Path, str]] = []
        missing = 0
        for img in sorted(self.dataset_dir.rglob("*")):
            if not img.is_file() or img.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            txt = txt_index.get(img.stem.lower())
            if txt is not None:
                pairs.append((img, self.parse_caption(txt)))
            else:
                missing += 1
                pairs.append((img, ""))
        if missing:
            logger.info("FolderCaptionSource: %d image(s) without companion .txt (empty caption)", missing)
        if self.caption_parser is not None:
            self.caption_parser.log_summary()
        self._cached_pairs = pairs
        return pairs

    def __iter__(self) -> Iterator[tuple[Path, str]]:
        return iter(self._pairs())

    def __len__(self) -> int:
        return len(self._pairs())


class GalleryBoardSource(CaptionImageSource):
    """Images + prompts from a diffusers-ui gallery board.

    Reads ``gallery.db`` with the stdlib ``sqlite3`` driver (sync,
    event-loop-free — the CLI never imports the app). The board is looked up
    by ``board_id`` (UUID) first, then by exact name.
    """

    def __init__(self, db_url: str | Path, images_dir: str | Path, board_name_or_id: str):
        self.db_path = self._resolve_db_path(db_url)
        self.images_dir = Path(images_dir)
        self.board_name_or_id = board_name_or_id

    @staticmethod
    def _resolve_db_path(db_url: str | Path) -> Path:
        url = str(db_url)
        if url.startswith(("sqlite:///", "sqlite+aiosqlite:///")):
            url = url.split(":///", 1)[1]
        return Path(url)

    def _rows(self) -> list[tuple[Path, str]]:
        import sqlite3

        if not self.db_path.exists():
            raise FileNotFoundError(f"gallery database not found: {self.db_path}")
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            gallery = conn.execute(
                "SELECT id, name FROM galleries WHERE board_id = ? OR name = ? LIMIT 1",
                (self.board_name_or_id, self.board_name_or_id),
            ).fetchone()
            if gallery is None:
                raise ValueError(f"gallery board not found in {self.db_path}: {self.board_name_or_id!r}")
            rows = conn.execute(
                "SELECT image_name, prompt FROM images WHERE gallery_id = ? ORDER BY id",
                (gallery["id"],),
            ).fetchall()
        pairs: list[tuple[Path, str]] = []
        skipped = 0
        for row in rows:
            path = self.images_dir / (row["image_name"] or "")
            if not row["image_name"] or not path.exists():
                skipped += 1
                continue
            pairs.append((path, row["prompt"] or ""))
        if skipped:
            logger.info("GalleryBoardSource: skipped %d row(s) with missing files", skipped)
        return pairs

    def __iter__(self) -> Iterator[tuple[Path, str]]:
        return iter(self._rows())

    def __len__(self) -> int:
        return len(self._rows())


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class HarvestConfig:
    model_source: str                      # HF repo id, local path, or models.json key
    target_layer: str | None = None        # None -> adapter default (middle-to-late block)
    output_dir: Path | str = Path("bsf/harvest")
    timestep_min: float = 0.3
    timestep_max: float = 0.6
    patches_per_image: int = 64
    resolution: int = 1024                 # long-edge-ish target, snapped to SANA step 32
    shard_size: int = 50000
    seed: int = 42
    quantization: str | None = None
    dtype: str = "bfloat16"

    def __post_init__(self):
        self.output_dir = Path(self.output_dir)
        if not 0.0 <= self.timestep_min <= self.timestep_max <= 1.0:
            raise ValueError(
                f"require 0 <= t_min <= t_max <= 1, got [{self.timestep_min}, {self.timestep_max}]"
            )
        if self.patches_per_image < 1:
            raise ValueError(f"patches_per_image must be >= 1, got {self.patches_per_image}")
        if self.shard_size < 1:
            raise ValueError(f"shard_size must be >= 1, got {self.shard_size}")


def snap_resolution(value: int, step: int = SANA_RESOLUTION_STEP) -> int:
    """Round to the nearest multiple of ``step`` (min one step)."""
    return max(step, int(round(value / step)) * step)


# ---------------------------------------------------------------------------
# Harvester
# ---------------------------------------------------------------------------


class ActivationHarvester:
    """Runs the capture loop over a source and writes the shard dataset.

    ``pipeline`` is injected so unit tests can pass a fake;
    :func:`load_pipeline_for_harvest` builds a real one.
    """

    def __init__(self, pipeline, config: HarvestConfig):
        from backend.bsf.hooks import SanaHookAdapter

        self.pipeline = pipeline
        self.config = config
        self.adapter = SanaHookAdapter()
        self.rng = random.Random(config.seed)

    # -- pipeline plumbing ---------------------------------------------------

    def _module_for_layer(self, target_layer: str):
        return self.adapter.resolve_module(self.pipeline, target_layer)

    def resolve_target_layer(self) -> str:
        return self.config.target_layer or self.adapter.default_target_layer(self.pipeline)

    # -- single image --------------------------------------------------------

    def _preprocess(self, image_path: Path) -> tuple[Tensor, int, int]:
        """Resize + center-crop to the target square, return the CHW float
        tensor in [-1, 1] plus the (H, W) actually used."""
        size = snap_resolution(self.config.resolution)
        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        scale = size / min(w, h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)
        left, top = (new_w - size) // 2, (new_h - size) // 2
        img = img.crop((left, top, left + size, top + size))
        arr = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(size, size, 3)
        tensor = arr.permute(2, 0, 1).float() / 127.5 - 1.0
        return tensor, size, size

    @torch.no_grad()
    def encode_latents(self, image: Tensor) -> Tensor:
        """VAE-encode a CHW [-1, 1] tensor to the transformer-space ``z_0``."""
        pipeline = self.pipeline
        vae = pipeline.vae
        sample = image.unsqueeze(0).to(device=vae.device, dtype=vae.dtype)
        z_raw = vae.encode(sample).latent_dist.sample()
        scaling_factor = getattr(vae.config, "scaling_factor", None)
        if scaling_factor is not None:
            z_raw = z_raw * scaling_factor
        return z_raw

    @torch.no_grad()
    def encode_caption(self, caption: str) -> tuple[Tensor, Tensor]:
        """SANA text embeds via the pipeline's own Gemma path (no Compel —
        harvesting wants training-faithful raw semantics, and CFG is off)."""
        from backend.pipeline.compel_encoder import build_sana_prompt_embeds_native

        kwargs = build_sana_prompt_embeds_native(self.pipeline, [caption], [""], guidance_scale=1.0)
        return kwargs["prompt_embeds"], kwargs["prompt_attention_mask"]

    @torch.no_grad()
    def capture_for_image(
        self, image_path: Path, caption: str, target_layer: str
    ) -> tuple[Tensor, Tensor, float, int, int]:
        """One no-grad forward of the hooked transformer block at a random
        mid-trajectory timestep.

        Returns ``(tokens [H_p*W_p, d], coords [H_p*W_p, 2] (patch_y, patch_x),
        t, patch_grid_h, patch_grid_w)``.
        """
        config = self.config
        pipeline = self.pipeline
        z_0 = self.encode_latents(self._preprocess(image_path)[0])
        _, _, latent_h, latent_w = z_0.shape
        grid_h, grid_w = self.adapter.patch_grid_shape(pipeline, latent_h, latent_w)
        if grid_h * grid_w == 0:
            raise ValueError(f"empty patch grid for latents ({latent_h}, {latent_w})")

        t = self.rng.uniform(config.timestep_min, config.timestep_max)
        eps = torch.randn_like(z_0)
        z_t = (1.0 - t) * z_0 + t * eps

        prompt_embeds, attention_mask = self.encode_caption(caption)
        module = self._module_for_layer(target_layer)
        timestep_scale = getattr(pipeline.transformer.config, "timestep_scale", 1000.0)

        with self.adapter.capture_context(pipeline, target_layer, cond_only=False) as buffer:
            module(
                z_t.to(dtype=pipeline.transformer.dtype),
                encoder_hidden_states=prompt_embeds.to(dtype=pipeline.transformer.dtype),
                encoder_attention_mask=attention_mask,
                timestep=torch.full((1,), t * timestep_scale, device=z_t.device),
                return_dict=False,
            )
        tokens = buffer.last[0]  # batch 1, cond_only=False captured everything

        coords = torch.cartesian_prod(
            torch.arange(grid_h), torch.arange(grid_w)
        ).to(tokens.device)
        return tokens, coords, t, grid_h, grid_w

    def subsample_patches(self, tokens: Tensor, coords: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Shuffle-then-cap: up to ``patches_per_image`` random spatial rows.

        Returns ``(selected_tokens, patch_y, patch_x, local_indices)`` where
        ``local_indices`` are the row indices into the full grid (the
        unit-test hook for verifying coordinate recording).
        """
        n = tokens.shape[0]
        k = min(self.config.patches_per_image, n)
        local = sorted(self.rng.sample(range(n), k))
        idx = torch.tensor(local, device=tokens.device)
        return tokens[idx], coords[idx, 0], coords[idx, 1], idx

    # -- dataset assembly ------------------------------------------------------

    @torch.no_grad()
    def run(
        self,
        source: CaptionImageSource | Sequence[tuple[Path, str]],
        max_images: int | None = None,
        progress: Callable[[dict], None] | None = None,
    ) -> dict:
        """Harvest every ``(image, caption)`` pair; write shards + metadata.

        Pairs are shuffled with ``config.seed`` (stable across reruns) so
        shards are class-agnostic. Returns the written ``metadata.json``.
        """
        pairs = list(iter(source))
        if max_images is not None:
            pairs = pairs[:max_images]
        if not pairs:
            raise ValueError("dataset source yielded no (image, caption) pairs")
        self.rng.shuffle(pairs)

        config = self.config
        out_dir = Path(config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        target_layer = self.resolve_target_layer()

        store: dict[str, Tensor] = {}
        pending: dict[str, list[Tensor]] = {
            "activations": [], "image_idx": [], "patch_y": [], "patch_x": [], "timestep": [],
        }
        num_pending = 0
        shard_files: list[str] = []
        images_done: list[str] = []
        d = patch_grid_h = patch_grid_w = None
        stored_dtype = _stored_activation_dtype(config.dtype)
        written = 0

        def flush() -> None:
            nonlocal num_pending
            if num_pending == 0:
                return
            name = f"shard_{len(shard_files):05d}.safetensors"
            for key, chunks in pending.items():
                store[key] = torch.cat(chunks)
            save_file(store, out_dir / name)
            shard_files.append(name)
            for chunks in pending.values():
                chunks.clear()
            num_pending = 0
            # metadata is rewritten per flush: interrupted runs stay readable.
            write_metadata(target_layer, d, patch_grid_h, patch_grid_w, images_done, shard_files, written)

        def write_metadata(target_layer, d, gh, gw, images, shards, total) -> dict:
            metadata = {
                "model_base": "sana",
                "model_source": config.model_source,
                "target_layer": target_layer,
                "d": d,
                "patch_grid_h": gh,
                "patch_grid_w": gw,
                "resolution": snap_resolution(config.resolution),
                "timestep_range": [config.timestep_min, config.timestep_max],
                "patches_per_image": config.patches_per_image,
                "num_vectors": total,
                "shards": list(shards),
                "images": list(images),
            }
            (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
            return metadata

        for image_idx, (path, caption) in enumerate(pairs):
            tokens, coords, t, grid_h, grid_w = self.capture_for_image(Path(path), caption, target_layer)
            sel_tokens, sel_y, sel_x, _local = self.subsample_patches(tokens, coords)

            d = tokens.shape[1]
            patch_grid_h, patch_grid_w = grid_h, grid_w

            pending["activations"].append(sel_tokens.to(stored_dtype).cpu())
            pending["image_idx"].append(torch.full((sel_tokens.shape[0],), image_idx, dtype=torch.int64))
            pending["patch_y"].append(sel_y.cpu().to(torch.int32))
            pending["patch_x"].append(sel_x.cpu().to(torch.int32))
            pending["timestep"].append(torch.full((sel_tokens.shape[0],), t, dtype=torch.float32))
            num_pending += sel_tokens.shape[0]
            images_done.append(str(path))
            written += sel_tokens.shape[0]

            if num_pending >= config.shard_size:
                flush()
            if progress:
                progress({
                    "images_done": image_idx + 1,
                    "images_total": len(pairs),
                    "vectors": written,
                    "shards": len(shard_files),
                })

        flush()
        metadata = write_metadata(target_layer, d, patch_grid_h, patch_grid_w, images_done, shard_files, written)
        logger.info(
            "Harvest complete: %d vectors, %d shards, %d images -> %s",
            written, len(shard_files), len(images_done), out_dir,
        )
        return metadata


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _stored_activation_dtype(config_dtype: str) -> torch.dtype:
    """Activations are stored compactly: bf16/fp16 configs store fp16 (better
    mantissa than bf16 at these magnitudes, half the fp32 size)."""
    name = str(config_dtype).lower()
    if "float32" in name or name == "fp32":
        return torch.float32
    return torch.float16


def load_pipeline_for_harvest(config: HarvestConfig, device: str | None = None):
    """Resolve ``config.model_source`` and load a SANA pipeline.

    A registered ``models.json`` key wins over repo-id interpretation; a
    bare source gets a synthetic (non-persisted) ``ModelEntry`` and reuses
    the app's tested SANA load path (dtype policy, quantization, img2img
    patches are irrelevant but harmless here).
    """
    from backend.config import settings
    from backend.domain import ModelEntry
    from backend.model_registry.loader import _load_sana_pipeline

    device = device or settings.device
    entry = None
    registry_path = Path(settings.models_json)
    if registry_path.exists():
        from backend.model_registry.registry import ModelRegistry

        entry = ModelRegistry(registry_path).get(config.model_source)

    if entry is None:
        entry = ModelEntry(
            key=f"harvest-{config.model_source}",
            name=Path(config.model_source.rstrip("/")).name or config.model_source,
            base="sana",
            source=config.model_source,
            source_type="local_dir" if Path(config.model_source).is_dir() else "hf_hub",
            quantization=config.quantization,
        )
    pipeline = _load_sana_pipeline(entry)
    pipeline.eval()
    return pipeline


# Convenience for the CLI's progress line.
def format_progress(state: dict, started_elapsed: float) -> str:
    done = state["images_done"]
    total = state["images_total"]
    rate = done / started_elapsed if started_elapsed > 0 else 0.0
    eta_s = (total - done) / rate if rate > 0 else float("nan")
    return (
        f"[{done}/{total} images] {state['vectors']} vectors, "
        f"{state['shards']} shards, {rate:.2f} img/s, ETA {_fmt_seconds(eta_s)}"
    )


def _fmt_seconds(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "--:--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
