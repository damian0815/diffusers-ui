from __future__ import annotations

import json
import os
from pathlib import Path

from backend.domain import ModelEntry
from backend.model_registry.bases import BASE_SPECS

LORA_WEIGHTS_FILENAME = "pytorch_lora_weights.safetensors"

# Directories never worth descending into when hunting for training
# checkpoints (Add Composed file picker, diffusers-ui-dox).
_FILE_SCAN_SKIP_DIRS = {"__pycache__", "node_modules"}

# Cap for find_safetensors_files() results (newest files are kept).
MAX_SAFETENSORS_RESULTS = 400


def find_safetensors_files(root: Path) -> tuple[list[dict], bool]:
    """Recursive ``.safetensors`` file listing for the Add Composed picker.

    Returns ``(files, truncated)``. Each file dict has: name, path, dir,
    size_bytes, mtime (ISO 8601 UTC), and kind — a cheap *name* heuristic
    ('lora' for the diffusers marker file, else 'checkpoint'); the real
    architecture check stays at /override time. Hidden directories and noise
    (``_FILE_SCAN_SKIP_DIRS``) are pruned; results are newest-first and capped
    at ``MAX_SAFETENSORS_RESULTS``. Registry de-duplication (files already used
    as a composed model's override) is the API layer's job. Pure filesystem —
    call from a thread on big trees.
    """
    from datetime import datetime, timezone

    results: list[dict] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if not d.startswith(".") and d not in _FILE_SCAN_SKIP_DIRS)
        for fname in filenames:
            if not fname.lower().endswith(".safetensors"):
                continue
            fp = Path(dirpath) / fname
            try:
                st = fp.stat()
            except OSError:
                continue  # vanished between walk and stat, or unreadable
            results.append({
                "name": fname,
                "path": str(fp),
                "dir": str(fp.parent),
                "size_bytes": st.st_size,
                "mtime": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
                "kind": "lora" if fname == LORA_WEIGHTS_FILENAME else "checkpoint",
            })

    results.sort(key=lambda f: f["mtime"], reverse=True)
    truncated = len(results) > MAX_SAFETENSORS_RESULTS
    return results[:MAX_SAFETENSORS_RESULTS], truncated


def scan_hf_cache() -> list[ModelEntry]:
    """
    Scan ~/.cache/huggingface/hub and return a ModelEntry candidate
    for each repo that looks like a diffusers pipeline.
    Does NOT write to the registry — just returns candidates.
    """
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return []

    candidates: list[ModelEntry] = []
    try:
        cache_info = scan_cache_dir()
    except Exception:
        return []

    for repo in cache_info.repos:
        if repo.repo_type != "model":
            continue
        # Check if any snapshot contains a model_index.json (diffusers pipeline marker)
        for revision in repo.revisions:
            snapshot_path = revision.snapshot_path
            if snapshot_path and _looks_like_pipeline(Path(snapshot_path)):
                candidates.append(
                    ModelEntry(
                        key=repo.repo_id.replace("/", "--"),
                        name=repo.repo_id.split("/")[-1],
                        base=_detect_base(Path(snapshot_path)),
                        source=repo.repo_id,
                        source_type="hf_repo_id",
                    )
                )
                break  # one candidate per repo is enough

    return candidates


def scan_local_dir(directory: Path) -> list[ModelEntry]:
    """
    Recursively walk ``directory`` for three kinds of candidates:

    - diffusers pipelines, marked by a ``model_index.json`` file
    - LoRA folders, marked by a ``pytorch_lora_weights.safetensors`` file
    - standalone (bare) LoRA ``.safetensors`` files, identified by LoRA adapter
      tensor keys in the safetensors header (full checkpoints are skipped)

    Returns ModelEntry candidates. Does NOT write to the registry.
    """
    if not directory.is_dir():
        return []

    candidates: list[ModelEntry] = []
    for root, dirs, files in os.walk(directory):
        root_path = Path(root)
        if _looks_like_pipeline(root_path):
            candidates.append(_pipeline_entry(root_path))
            # Don't descend into the pipeline's submodules (unet/, vae/, …)
            dirs[:] = []
            continue
        lora_file = root_path / LORA_WEIGHTS_FILENAME
        if lora_file.is_file():
            candidates.append(_lora_entry(root_path, lora_file))
            # Don't descend into the LoRA folder's internals
            dirs[:] = []
            continue
        for fname in sorted(files):
            if not fname.lower().endswith(".safetensors"):
                continue
            weights_file = root_path / fname
            header = _read_safetensors_header(weights_file)
            if header is not None and _looks_like_lora_keys(header[0]):
                candidates.append(_bare_lora_entry(weights_file, header=header))
    return candidates


def _pipeline_entry(pipeline_dir: Path) -> ModelEntry:
    """Build a ModelEntry candidate for a diffusers pipeline directory."""
    return ModelEntry(
        key=str(pipeline_dir.resolve()),
        name=pipeline_dir.name,
        base=_detect_base(pipeline_dir),
        source=str(pipeline_dir.resolve()),
        source_type="local_path",
    )


def _lora_entry(lora_dir: Path, weights_file: Path) -> ModelEntry:
    """Build a ModelEntry candidate for a LoRA folder."""
    return ModelEntry(
        key=str(weights_file.resolve()),
        name=lora_dir.name,
        base=detect_lora_base(weights_file),
        source=str(lora_dir.resolve()),
        source_type="local_path",
        kind="lora",
    )


def _bare_lora_entry(
    weights_file: Path,
    *,
    header: tuple[list[str], dict[str, str]] | None = None,
) -> ModelEntry:
    """Build a ModelEntry candidate for a standalone LoRA ``.safetensors`` file."""
    resolved = weights_file.resolve()
    return ModelEntry(
        key=str(resolved),
        name=resolved.stem,
        base=detect_lora_base(resolved, _header=header),
        source=str(resolved),
        source_type="local_path",
        kind="lora",
    )


_LORA_KEY_MARKERS = (
    ".lora_A.",
    ".lora_B.",
    ".lora_down.",
    ".lora_up.",
    ".lora.down.",
    ".lora.up.",
    ".lora_linear_layer.down.",
    ".lora_linear_layer.up.",
    ".lokr_w1",
    ".hada_w1_a",
)


def _read_safetensors_header(
    weights_file: Path,
) -> tuple[list[str], dict[str, str]] | None:
    """Return ``(keys, metadata)`` from a safetensors header, or ``None``."""
    try:
        from safetensors import safe_open
        with safe_open(str(weights_file), framework="pt") as f:
            return list(f.keys()), dict(f.metadata() or {})
    except Exception:
        return None


def _looks_like_lora_keys(keys: list[str]) -> bool:
    """Return True if *keys* contains LoRA/LoKr/LoHa adapter weight names."""
    if not keys:
        return False
    return any(
        ("lora" in k or "lokr" in k or "hada" in k)
        and any(marker in k for marker in _LORA_KEY_MARKERS)
        for k in keys
    )


def _base_from_lora_keys(keys: list[str]) -> str | None:
    """Infer model base from LoRA tensor key signatures, or ``None``."""
    if any("noise_refiner" in k or "context_refiner" in k for k in keys):
        return "zimage"
    # Z-Image main-layer LoRAs (e.g. AI-Toolkit / ComfyUI ``diffusion_model.layers.*``)
    # may target only the main transformer blocks without touching refiner layers.
    if (
        any("feed_forward.w1" in k or "feed_forward_w1" in k for k in keys)
        and any(
            "adaLN_modulation" in k or "attention.to_q" in k or "attention_to_q" in k
            for k in keys
        )
    ):
        return "zimage"
    if any("ffn_up_gate" in k or "video_embedder" in k or "shared_block_modulation" in k
           for k in keys):
        return "openmoss"
    if any("text_fusion" in k or "txtfusion" in k or "time_mod_proj" in k or "tproj." in k
           or "_tproj" in k or "attn.wq" in k or "attn_wq" in k for k in keys):
        return "krea2"
    if any("lora_transformer" in k for k in keys):
        return "sana"
    if any("lora_te1" in k or "lora_te2" in k for k in keys):
        return "sdxl"
    if any("lora_te_text_model" in k for k in keys):
        return "sd-1"
    return None


def _base_from_lora_metadata(metadata: dict[str, str]) -> str | None:
    """Infer model base from safetensors ``__metadata__`` tags, or ``None``."""
    for field in ("ss_base_model_version", "modelspec.architecture"):
        raw = (metadata.get(field) or "").strip().lower()
        if not raw:
            continue
        if raw in BASE_SPECS:
            return raw
        for spec in BASE_SPECS.values():
            if any(pat in raw for pat in spec.name_patterns):
                return spec.id
        if any(tok in raw for tok in ("sd_v1", "sd1", "sd-1", "stable-diffusion-v1")):
            return "sd-1"
    return None


def _guess_lora_base_from_path(weights_file: Path) -> str:
    """Fallback base guess from the LoRA's filename stem (bare files) or parent dir."""
    if weights_file.name == LORA_WEIGHTS_FILENAME:
        return _guess_base_from_name(weights_file.parent.name)
    stem_lower = weights_file.stem.lower()
    for spec in BASE_SPECS.values():
        if any(pat in stem_lower for pat in spec.name_patterns):
            return spec.id
    return _guess_base_from_name(weights_file.parent.name)


def detect_lora_base(
    weights_file: Path,
    *,
    _header: tuple[list[str], dict[str, str]] | None = None,
) -> str:
    """
    Best-effort LoRA base detection from safetensors key prefixes and metadata.
    Falls back to a name-based guess when the header can't be read or has no
    recognised signature.

    Modern-base tokens (diffusers-ui-pg6) cover BOTH the raw diffusers key
    layout (module paths of the transformer class) and the community layouts
    handled by diffusers' converters — krea2 community files (ComfyUI
    ``diffusion_model.`` / AI-Toolkit ``base_model.model.``) rename
    ``text_fusion`` to ``txtfusion`` and ``time_mod_proj`` to ``tproj``, and
    use ``attn.wq`` where the diffusers model says ``attn.to_q``. Order is
    distinctive-token-first; zimage/openmoss/krea2 signatures cannot collide
    with the sana kohya prefix.
    """
    header = _header if _header is not None else _read_safetensors_header(weights_file)
    if header is None:
        return _guess_lora_base_from_path(weights_file)

    keys, metadata = header
    return (
        _base_from_lora_keys(keys)
        or _base_from_lora_metadata(metadata)
        or _guess_lora_base_from_path(weights_file)
    )


def _looks_like_pipeline(path: Path) -> bool:
    """Return True if path contains model_index.json."""
    return (path / "model_index.json").exists()


# Detection rules are declared per-base in backend/model_registry/bases.py and
# projected into the lookup tables below. BASE_SPECS is ordered
# newest/most-specific first, which preserves the old hand-written ordering
# guarantees:
#   - file signatures are STRONGER than any class-name string (MOSS-Image's
#     index may not name a diffusers-known class), so they are checked first;
#   - explicit class names stay ahead of the "transformer" sana heuristic
#     (Krea 2 and MOSS-Image both carry a transformer component and would
#     otherwise be silently classified as sana).
_PIPELINE_FILE_SIGNATURES: dict[str, str] = {
    fname: spec.id
    for spec in BASE_SPECS.values()
    for fname in spec.file_signatures
}

_CLASS_NAME_BASES: dict[str, str] = {
    class_name: spec.id
    for spec in BASE_SPECS.values()
    for class_name in spec.class_names
}


def _detect_base(pipeline_dir: Path) -> str:
    """
    Determine the model base by inspecting the pipeline's ``model_index.json``.
    Falls back to heuristic name-based guessing if the file can't be read.
    """
    index_path = pipeline_dir / "model_index.json"
    # File signature beats everything, even an unreadable index file.
    for fname, base in _PIPELINE_FILE_SIGNATURES.items():
        if (pipeline_dir / fname).is_file():
            return base
    try:
        with open(index_path) as f:
            index = json.load(f)
    except Exception:
        return _guess_base_from_name(pipeline_dir.name)

    # Explicit pipeline class name first — Krea 2 / MOSS-Image both carry a
    # "transformer" component and the sana heuristic below would misdetect them.
    # WanPipeline / WanImageToVideoPipeline are shared between Wan 2.2 5B and
    # Wan 2.1: disambiguate via directory name patterns if it names wan2.1/wan21.
    class_base = _CLASS_NAME_BASES.get(index.get("_class_name"))
    if class_base:
        if class_base == "wan22_5b":
            dir_lower = pipeline_dir.name.lower()
            wan21 = BASE_SPECS.get("wan21")
            if wan21 and any(pat in dir_lower for pat in wan21.name_patterns):
                return "wan21"
        return class_base

    # SANA pipelines use a transformer instead of a UNet
    if "transformer" in index:
        return "sana"

    # SDXL has two text encoders; SD1/2 have only one
    if "text_encoder_2" in index:
        return "sdxl"

    # SD1 vs SD2: check the unet config's cross_attention_dim
    try:
        unet_cfg_path = pipeline_dir / "unet" / "config.json"
        with open(unet_cfg_path) as f:
            unet_cfg = json.load(f)
        # SD2 uses 1024-dim cross attention; SD1 uses 768
        if unet_cfg.get("cross_attention_dim") == 1024:
            return "sd-2"
    except Exception:
        pass

    return "sd-1"


def _guess_base_from_name(name: str) -> str:
    """Fallback heuristic: guess the model base from the name/repo-id.

    Loops over BASE_SPECS in their declared specificity order (newest /
    most-specific first) checking each base's ``name_patterns`` substrings —
    keep the custom-base specs above the sana/xl substring guesses so future
    bases cannot be swallowed by them. ``sd-1`` is the fallback.
    """
    name_lower = name.lower()
    for spec in BASE_SPECS.values():
        if any(pat in name_lower for pat in spec.name_patterns):
            return spec.id
    return "sd-1"

