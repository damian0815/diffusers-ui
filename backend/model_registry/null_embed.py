"""SANA trained-CFG-null (``y_embedding``) sidecars: probe, extract, install.

Why this module exists (diffusers-ui-0p6)
-----------------------------------------
SANA's CFG-drop unconditional is the transformer's ``y_embedder.y_embedding``
buffer — NOT Gemma's encoding of ``""``. The HF ``_diffusers`` repos drop that
buffer (``convert_sana_to_diffusers.py`` pops ``y_embedder.y_embedding``) and
diffusers' ``SanaTransformer2DModel`` has no such parameter, so the only place
the vector exists is the **raw** ``.pth`` next to the official repo. The loader
(``loader._attach_sana_null_embed``) reads a recovered copy from
``settings.sana_null_embeds_dir/<stem>.safetensors``; this module is how that
file gets there without asking the user to run Python by hand.

Efficiency (the whole point of the tiering)
-------------------------------------------
A raw SANA ``.pth`` is ~6.4 GB, but the tensor we need is 2.7 MB. Tiers, cheapest
first — see ``install``:

1. ``cache``   — a ``.pth`` already in the local HF cache (typical on a box that
                 has ever downloaded the model). Zero network.
2. ``range``   — HTTP **range reads** of just the target storage member out of the
                 remote zip: PyTorch saves are uncompressed zip archives whose
                 ``<prefix>/data.pkl`` maps every state-dict key to a storage id,
                 so we read the central directory (~31 KB), ``data.pkl`` (~75 KB)
                 and the one member (~2.76 MB). Measured against
                 ``Efficient-Large-Model/SANA1.5_1.6B_1024px``: 2.87 MB total, and
                 byte-identical to the hand-made sidecar (sha256 of the tensor
                 matches). Requires stored (uncompressed) members — the usual case.
3. ``download``— explicit opt-in only: fetch the whole ``.pth``, slice it out, then
                 delete it. Used when range reads can't resolve the member (an
                 exotic checkpoint), never silently.
4. ``copy``    — clone an existing sidecar (correct for merges / composed entries
                 that inherit a base transformer; recorded as derived in provenance).

Everything writes a ``<stem>.json`` provenance file alongside the weights
(repo, file, key, shape, dtype, sha256, method) so a sidecar can be audited later.
No network happens at import, and every tier is a no-op when the sidecar exists.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickletools
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Key inside the sidecar (loader contract) and inside the raw checkpoint.
SIDECAR_KEY = "y_embedding"
CHECKPOINT_KEYS = ("y_embedder.y_embedding",)
# A range-read member is only plausible below this (the tensor is ~2.7 MB).
_MAX_RANGE_BYTES = 64 * 1024 * 1024
# fp32 is what the official checkpoints store; the gate is a divisibility check.
_DEFAULT_ITEMSIZE = 4

_STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE"}
ProgressFn = Callable[[str], None]


class NullEmbedError(Exception):
    """Actionable failure: no tier could produce a valid sidecar."""


# ── naming: ONE rule shared with the loader ────────────────────────────────

def _source_stems(source: str) -> list[str]:
    """Canonical sidecar stem for a model source, then the legacy alias.

    The stem is the source basename with the ``_diffusers`` suffix stripped: the
    raw checkpoint the buffer comes from has no such suffix.
    """
    stem = Path(str(source or "")).name or str(source or "")
    out = [stem.removesuffix("_diffusers")]
    if stem not in out:
        out.append(stem)
    return [s for s in out if s]


def sidecar_root(root: Path | None = None) -> Path:
    return Path(root) if root is not None else Path(settings_sana_dir())


def settings_sana_dir() -> Path:
    from backend.config import settings
    return Path(settings.sana_null_embeds_dir)


def sidecar_candidates(source: str, root: Path | None = None) -> list[Path]:
    """Readable sidecar paths for a source, canonical first (deterministic)."""
    base = sidecar_root(root)
    return [base / f"{stem}.safetensors" for stem in _source_stems(source)]


def sidecar_write_path(source: str, root: Path | None = None) -> Path:
    """Where a newly extracted sidecar goes (the canonical stripped stem)."""
    stems = _source_stems(source)
    return sidecar_root(root) / f"{stems[0]}.safetensors"


def provenance_path(sidecar: Path) -> Path:
    return sidecar.with_suffix(".json")


def read_provenance(sidecar: Path) -> dict | None:
    path = provenance_path(sidecar)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:  # corrupt provenance must not hide usable weights
        logger.warning("SANA null provenance %s unreadable: %s", path, exc)
        return None


def list_sidecars(root: Path | None = None) -> list[dict]:
    """Every sidecar already in the directory (feeds the copy-from picker)."""
    base = sidecar_root(root)
    out = []
    if not base.is_dir():
        return out
    for path in sorted(base.glob("*.safetensors")):
        out.append({
            "stem": path.stem,
            "file": path.name,
            "size_bytes": path.stat().st_size,
            "provenance": read_provenance(path),
        })
    return out


# ── probing (no network) ───────────────────────────────────────────────────

@dataclass
class Probe:
    """What we can tell about one model's null-embed situation, cheaply."""
    source: str
    stem: str
    path: str
    exists: bool = False
    size_bytes: int | None = None
    provenance: dict | None = None
    caption_channels: int | None = None
    cached_pth: str | None = None      # free extraction source, tier 1
    repos: list[str] = field(default_factory=list)  # repos to look in, in order

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "stem": self.stem,
            "path": self.path,
            "exists": self.exists,
            "size_bytes": self.size_bytes,
            "provenance": self.provenance,
            "caption_channels": self.caption_channels,
            "cached_pth": self.cached_pth,
            "repos": self.repos,
        }


def _candidate_repos(source: str) -> list[str]:
    """Repos that may hold the raw ``.pth``: the source itself, then its
    ``_diffusers``-stripped twin (where the official checkpoint lives)."""
    src = str(source or "")
    if "/" not in src:
        return []                      # a local path, not an HF repo id
    out = [src]
    stripped = src.removesuffix("_diffusers")
    if stripped != src:
        out.append(stripped)
    return out


def expected_caption_channels(source: str, *, token: str | None = None,
                              allow_remote: bool = False) -> int | None:
    """``transformer/config.json``'s ``caption_channels`` — the buffer's width.

    Needed to reshape the storage member (``numel / caption_channels`` rows). Read
    from the cheapest place available: the local pipeline dir, then the HF cache.
    The remote fallback (a single <2 KB config) is opt-in via ``allow_remote`` so
    the Models-page status probe never touches the network; ``install`` sets it.
    Returns None only if no source is reachable — callers must then refuse rather
    than write a mis-shaped sidecar.
    """
    src = str(source or "")
    # local_path installs keep the pipeline on disk.
    local = Path(src) / "transformer" / "config.json"
    candidates = ([local] if local.is_file() else []) + _cached_configs(src)
    for cfg in candidates:
        value = _caption_channels_in(cfg)
        if value:
            return value
    if allow_remote:
        return _remote_caption_channels(src, token=token)
    return None


def _caption_channels_in(path: Path) -> int | None:
    try:
        value = json.loads(Path(path).read_text()).get("caption_channels")
    except Exception:
        return None
    return value if isinstance(value, int) and value > 0 else None


def _remote_caption_channels(source: str, *, token: str | None = None) -> int | None:
    """One small config file per candidate repo — never the checkpoint."""
    for repo in _candidate_repos(source):
        try:
            from huggingface_hub import HfFileSystem

            fs = HfFileSystem(token=token)
            with fs.open(f"hf://{repo}/transformer/config.json", "rb") as fh:
                value = _caption_channels_in_json(fh.read())
            if value:
                return value
        except Exception as exc:
            logger.debug("SANA null: caption_channels not readable for %s: %s", repo, exc)
    return None


def _caption_channels_in_json(raw: bytes) -> int | None:
    try:
        value = json.loads(raw.decode("utf-8")).get("caption_channels")
    except Exception:
        return None
    return value if isinstance(value, int) and value > 0 else None


def _cached_configs(source: str) -> list[Path]:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return []
    out = []
    for repo in _candidate_repos(source):
        try:
            hit = try_to_load_from_cache(repo, "transformer/config.json")
        except Exception:
            continue
        if isinstance(hit, str):
            out.append(Path(hit))
    return out


def find_cached_pth(source: str) -> Path | None:
    """A raw ``.pth`` for this model that is ALREADY on disk (tier 1).

    Looks at the local pipeline dir first (single-file installs), then the HF
    cache snapshots of each candidate repo.
    """
    src = str(source or "")
    local_dir = Path(src)
    if local_dir.is_dir():
        hit = _first_pth(local_dir)
        if hit:
            return hit
    for path in _cached_pths(src):
        if path.is_file():
            return path
    return None


def _first_pth(directory: Path) -> Path | None:
    """Prefer ``checkpoints/*.pth`` (official layout), then anything shallower."""
    if not directory.is_dir():
        return None
    found: list[tuple[int, int, Path]] = []
    for path in directory.rglob("*.pth"):
        if not path.is_file():
            continue
        depth = len(path.relative_to(directory).parts)
        bonus = 0 if path.parent.name == "checkpoints" else 1
        # Smallest file wins: the buffer lives in the transformer checkpoint, and
        # a stray optimizer dump would be needlessly expensive to open.
        found.append((bonus + depth, path.stat().st_size, path))
    if not found:
        return None
    found.sort(key=lambda t: (t[0], t[1]))
    return found[0][2]


def _cached_pths(source: str) -> list[Path]:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        cache_root = Path(os.environ.get("HF_HUB_CACHE", HF_HUB_CACHE))
    except Exception:
        return []
    out = []
    for repo in _candidate_repos(source):
        repo_dir = cache_root / f"models--{repo.replace('/', '--')}"
        out.append(_first_pth(repo_dir))
    return [p for p in out if p is not None]


def probe(source: str) -> Probe:
    """Current state for one model source: sidecar present? free options?"""
    stems = _source_stems(source)
    candidates = sidecar_candidates(source)
    present = next((p for p in candidates if p.is_file()), None)
    cached = find_cached_pth(source)      # one filesystem walk
    return Probe(
        source=str(source),
        stem=stems[0],
        path=str(candidates[0]),
        exists=present is not None,
        size_bytes=present.stat().st_size if present else None,
        provenance=read_provenance(present) if present else None,
        caption_channels=expected_caption_channels(source),
        cached_pth=str(cached) if cached else None,
        repos=_candidate_repos(source),
    )


# ── the extraction itself ─────────────────────────────────────────────────

def _text(value: Any) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _pkl_member(names: set[str]) -> str | None:
    """The archive's ``<prefix>/data.pkl`` (torch names the prefix after the run)."""
    return next((n for n in sorted(names) if n.endswith("/data.pkl")), None)


def find_storage_member(zf: zipfile.ZipFile, names: set[str], key: str) -> tuple[str | None, str]:
    """Locate the zip member holding ``key``'s storage, by range-reading nothing.

    torch's ``data.pkl`` stores, for every tensor: the state-dict key string, then
    ``_rebuild_tensor_v2(storage_wrapper(<storage-id>, dtype, loc, numel), …)`` — so
    the next string token after the key is the storage id, and the bytes live at
    ``<prefix>/data/<storage-id>``. Memoised (shared) storages break that, so every
    candidate in a small window is accepted only if it resolves to a real, plausible
    member; ``_tensor_from_bytes`` then re-validates shape.

    Returns ``(member, reason)`` — member is None on failure, reason explains why.
    """
    pkl = _pkl_member(names)
    if pkl is None:
        return None, "no <prefix>/data.pkl — not a PyTorch zip checkpoint"
    prefix = pkl.rsplit("/", 1)[0]
    raw = zf.open(pkl).read()
    ops = [(o[0].name, o[1]) for o in pickletools.genops(raw)]
    hits = [i for i, (name, arg) in enumerate(ops)
            if name in _STRING_OPS and _text(arg) == key]
    if not hits:
        return None, f"{key!r} not present in data.pkl"
    for i in hits:
        for name, arg in ops[i + 1:i + 12]:
            if name not in _STRING_OPS:
                continue
            member = f"{prefix}/data/{_text(arg)}"
            if member not in names:
                continue
            info = zf.getinfo(member)
            if info.compress_type != zipfile.ZIP_STORED:
                continue  # compressed: a range read wouldn't be the tensor
            if not (0 < info.file_size <= _MAX_RANGE_BYTES):
                continue
            return member, ""
    return None, f"no plausible storage member for {key!r} (memoised storage?)"


def _tensor_from_bytes(blob: bytes, caption_channels: int | None) -> "torch.Tensor":
    """Bytes → [seq, caption_channels] fp32 tensor, or a clear refusal.

    The fp32 assumption is checked, not trusted: the buffer must tile exactly into
    ``caption_channels`` columns and hold finite values. A sidecar whose width is
    wrong is silently dropped by the loader, so an unknown width aborts here
    instead of writing something that can never be used.
    """
    import torch

    if not caption_channels:
        raise NullEmbedError(
            "caption_channels is unknown for this model, so the buffer cannot be "
            "shaped — install/load the model once (it caches transformer/config.json) "
            "or point at a local .pth")
    if len(blob) % _DEFAULT_ITEMSIZE:
        raise NullEmbedError(f"storage member is {len(blob)} bytes — not a multiple of 4")
    flat = torch.frombuffer(bytearray(blob), dtype=torch.float32)
    if not torch.isfinite(flat).all():
        raise NullEmbedError("storage member is not finite fp32 — wrong dtype or an "
                             "incomplete read")
    if flat.numel() % caption_channels:
        raise NullEmbedError(
            f"{flat.numel()} values do not tile caption_channels={caption_channels}")
    return flat.view(-1, caption_channels)


def _extract_from_zip(zf: zipfile.ZipFile, *, caption_channels: int | None,
                      provenance: dict) -> "torch.Tensor":
    names = set(zf.namelist())
    last_reason = ""
    for key in CHECKPOINT_KEYS:
        member, reason = find_storage_member(zf, names, key)
        if member is None:
            last_reason = reason
            continue
        blob = zf.open(member).read()   # one ranged read for this member
        tensor = _tensor_from_bytes(blob, caption_channels)
        provenance.update({"source_key": key, "member": member, "bytes": len(blob)})
        return tensor
    raise NullEmbedError(f"could not range-extract the trained null: {last_reason}")


def extract_from_pth(pth_path: Path, *, caption_channels: int | None = None,
                     provenance: dict | None = None) -> "torch.Tensor":
    """Slice the buffer out of a LOCAL ``.pth`` without loading 6.4 GB into RAM."""
    provenance = provenance if provenance is not None else {}
    with Path(pth_path).open("rb") as fh:
        with zipfile.ZipFile(fh) as zf:
            provenance["source_file"] = str(pth_path)
            return _extract_from_zip(zf, caption_channels=caption_channels,
                                     provenance=provenance)


def extract_from_repo(repo: str, path: str, *, token: str | None = None,
                      block_size: int = 1 << 20,
                      caption_channels: int | None = None,
                      progress: ProgressFn | None = None,
                      provenance: dict | None = None) -> "torch.Tensor":
    """Slice the buffer out of a REMOTE ``.pth`` with HTTP range reads only.

    ``huggingface_hub.HfFileSystem`` hands us a seekable file whose reads become
    ranged GETs, so ``zipfile`` fetches the central directory, ``data.pkl`` and the
    one storage member — megabytes, not gigabytes.
    """
    from huggingface_hub import HfFileSystem

    provenance = provenance if provenance is not None else {}
    if progress:
        progress(f"range-reading {repo}:{path}")
    fs = HfFileSystem(token=token)
    with fs.open(f"hf://{repo}/{path}", "rb", block_size=block_size) as remote:
        with zipfile.ZipFile(remote) as zf:
            provenance.update({"source_repo": repo, "source_file": path})
            return _extract_from_zip(zf, caption_channels=caption_channels,
                                     provenance=provenance)


def find_remote_pth(repos: list[str], *, token: str | None = None,
                    stem: str = "") -> tuple[str, str, int | None]:
    """(repo, path, size_bytes) of the raw ``.pth`` in the first repo that has one.

    Prefers ``checkpoints/<stem>.pth``, then any ``*.pth`` — and returns the size
    so the UI can say what a full download would cost.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise NullEmbedError("huggingface_hub is not installed") from exc

    api = HfApi(token=token)
    fallback: tuple[str, str, int | None] | None = None
    for repo in repos:
        try:
            siblings = api.model_info(repo, files_metadata=True).siblings or []
        except Exception as exc:
            logger.debug("SANA null: repo %s not listable: %s", repo, exc)
            continue
        for sib in siblings:
            name = sib.rfilename
            if not name.endswith(".pth"):
                continue
            size = getattr(sib, "size", None)
            if name.startswith("checkpoints/") and (not stem or Path(name).stem == stem):
                return repo, name, size
            if fallback is None:
                fallback = (repo, name, size)
        if fallback is not None:
            return fallback
    raise NullEmbedError(
        "no .pth found in " + (", ".join(repos) or "any candidate repo") +
        " — pass pth_path (a local checkpoint) or install from a repo that ships one")


def _download_pth(repo: str, path: str, *, token: str | None = None,
                  progress: ProgressFn | None = None) -> Path:
    """Tier 3: the expensive path. Caller deletes the file afterwards."""
    from huggingface_hub import hf_hub_download

    if progress:
        progress(f"downloading {repo}:{path} (multi-GB)")
    return Path(hf_hub_download(repo_id=repo, filename=path, token=token))


# ── writing ────────────────────────────────────────────────────────────────

def write_sidecar(tensor: "torch.Tensor", dest: Path, *, provenance: dict,
                  caption_channels: int | None = None) -> dict:
    """Save ``<stem>.safetensors`` (fp32, key ``y_embedding``) + provenance JSON."""
    import torch
    from safetensors.torch import save_file

    if caption_channels and tensor.ndim == 2 and tensor.shape[1] != caption_channels:
        raise NullEmbedError(f"extracted shape {tuple(tensor.shape)} does not match "
                             f"caption_channels={caption_channels}")
    tensor = tensor.to(torch.float32).contiguous()
    digest = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file({SIDECAR_KEY: tensor}, str(dest))
    record = {
        **provenance,
        "source_key": provenance.get("source_key") or SIDECAR_KEY,
        "shape": list(tensor.shape),
        "dtype": "torch.float32",
        "sha256": digest,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    provenance_path(dest).write_text(json.dumps(record, indent=1, sort_keys=True))
    logger.info("SANA trained CFG null (y_embedding, %s) written to %s",
                tuple(tensor.shape), dest)
    return record


def _check_copy_shape(src: Path, caption_channels: int | None) -> None:
    """A copied sidecar must fit the target model's text-encoder width."""
    if not caption_channels:
        return
    from safetensors import safe_open

    with safe_open(str(src), framework="pt") as handle:
        shape = handle.get_slice(SIDECAR_KEY).get_shape()
    if len(shape) != 2 or shape[1] != caption_channels:
        raise NullEmbedError(
            f"{src.name} has shape {shape} but this model expects "
            f"caption_channels={caption_channels} — the trained null is "
            f"per-checkpoint, not interchangeable")


# ── install orchestration ──────────────────────────────────────────────────

def install(source: str, *, pth_path: str | None = None, copy_from: str | None = None,
            token: str | None = None, allow_download: bool = False,
            root: Path | None = None, progress: ProgressFn | None = None) -> dict:
    """Produce this model's sidecar using the cheapest tier that applies.

    Idempotent: returns the existing file untouched when it is already there
    (``method="already-present"``). Raises NullEmbedError with an actionable
    message; never downloads gigabytes without ``allow_download``.
    """
    def say(msg: str) -> None:
        logger.info("SANA null embed: %s", msg)
        if progress:
            progress(msg)

    dest = sidecar_write_path(source, root)
    existing = next((p for p in sidecar_candidates(source, root) if p.is_file()), None)
    if existing is not None and not copy_from:
        say(f"already present: {existing.name}")
        return {"method": "already-present", "path": str(existing),
                "provenance": read_provenance(existing)}

    # The width decides the reshape, so a remote config read is fair here (a few
    # hundred bytes) — unlike the status probe, which stays offline.
    caption_channels = expected_caption_channels(source, token=token, allow_remote=True)

    if copy_from:
        base = sidecar_root(root)
        src = Path(copy_from)
        if not src.is_absolute():
            src = base / (copy_from if copy_from.endswith(".safetensors")
                          else f"{copy_from}.safetensors")
        src = src.resolve()
        if not src.is_file() or src.parent != base.resolve():
            # Contained in the sidecar dir: no path traversal out of it.
            raise NullEmbedError(f"copy source {copy_from!r} is not a sidecar in {base}")
        _check_copy_shape(src, caption_channels)
        say(f"copying {src.name} → {dest.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
        record = dict(read_provenance(src) or {})
        record.update({"method": "copy", "derived_from": src.name})
        return {"method": "copy", "path": str(dest),
                "provenance": write_sidecar_record_only(dest, record)}

    provenance: dict = {"method": "", "source_repo": None}

    # tier 1 — a checkpoint that is already on disk costs nothing.
    local = Path(pth_path) if pth_path else find_cached_pth(source)
    if local is not None:
        if pth_path and not local.is_file():
            raise NullEmbedError(f"no such file: {local}")
        provenance["method"] = "cache"
        say(f"extracting from cached checkpoint {local.name}")
        tensor = extract_from_pth(local, caption_channels=caption_channels,
                                  provenance=provenance)
        return {"method": "cache", "path": str(dest),
                "provenance": write_sidecar(tensor, dest, provenance=provenance,
                                            caption_channels=caption_channels)}

    # tiers 2/3 — need the repo layout.
    repos = _candidate_repos(source)
    if not repos:
        raise NullEmbedError(
            f"{source!r} is a local path with no .pth beside it — pass pth_path "
            f"or copy_from")
    repo, path, size = find_remote_pth(repos, token=token, stem=_source_stems(source)[0])
    provenance.update({"source_repo": repo, "source_file": path,
                       "checkpoint_bytes": size})
    try:
        # tier 2 — the efficient one: only the bytes we need cross the wire.
        tensor = extract_from_repo(repo, path, token=token,
                                   caption_channels=caption_channels,
                                   progress=progress, provenance=provenance)
        provenance["method"] = "range"
        return {"method": "range", "path": str(dest),
                "provenance": write_sidecar(tensor, dest, provenance=provenance,
                                            caption_channels=caption_channels)}
    except NullEmbedError as exc:
        if not allow_download:
            raise NullEmbedError(f"{exc}; re-run with allow_download to fetch the "
                                 f"whole checkpoint") from exc
    # tier 3 — full download, then the same slice, then clean up.
    provenance["method"] = "download"
    downloaded = _download_pth(repo, path, token=token, progress=progress)
    try:
        tensor = extract_from_pth(downloaded, caption_channels=caption_channels,
                                  provenance=provenance)
    finally:
        if not os.environ.get("DIFFUSERS_UI_KEEP_PTH"):
            try:
                downloaded.unlink()
            except OSError:
                logger.warning("SANA null embed: could not delete %s", downloaded)
    return {"method": "download", "path": str(dest),
            "provenance": write_sidecar(tensor, dest, provenance=provenance,
                                        caption_channels=caption_channels)}


def write_sidecar_record_only(dest: Path, record: dict) -> dict:
    """Persist provenance for a byte-for-byte copy (weights are already written)."""
    provenance_path(dest).write_text(json.dumps(record, indent=1, sort_keys=True))
    return record


# ── background jobs ────────────────────────────────────────────────────────

@dataclass
class Job:
    """One in-flight sidecar install, polled by the Models page."""
    source: str
    state: str = "running"          # running | done | error
    step: str = "starting"          # latest progress line (also the UI's label)
    result: dict | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def snapshot(self) -> dict:
        return {"source": self.source, "state": self.state, "step": self.step,
                "result": self.result, "error": self.error,
                "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1)}


class JobRunner:
    """Runs ``install`` off the event loop, one job per source.

    A thread (not asyncio) because the work is blocking HTTP + zip + safetensors;
    the API only ever reads the snapshot, so the UI can poll it cheaply.
    """

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def start(self, source: str, **kwargs: Any) -> Job:
        with self._lock:
            current = self._jobs.get(source)
            if current is not None and current.state == "running":
                raise JobBusy(source)
            job = Job(source=source)
            self._jobs[source] = job
        thread = threading.Thread(target=self._run, args=(job, kwargs),
                                  name=f"sana-null-{job.source}", daemon=True)
        thread.start()
        return job

    def _run(self, job: Job, kwargs: Any) -> None:
        def report(msg: str) -> None:
            with self._lock:
                job.step = msg
        try:
            result = install(job.source, progress=report, **kwargs)
        except Exception as exc:  # surfaced to the UI as job.error
            logger.exception("SANA null embed install failed for %s", job.source)
            with self._lock:
                job.state, job.error, job.finished_at = "error", str(exc), time.time()
            return
        with self._lock:
            job.state, job.result, job.step = "done", result, "written"
            job.finished_at = time.time()

    def get(self, source: str) -> Job | None:
        with self._lock:
            return self._jobs.get(source)

    def clear(self, source: str) -> None:
        with self._lock:
            self._jobs.pop(source, None)

    def reset(self) -> None:
        """Test hook."""
        with self._lock:
            self._jobs.clear()


class JobBusy(Exception):
    """A job for this source is already running."""


jobs = JobRunner()
