from __future__ import annotations

import io
import json
import math
import base64
import asyncio
import logging
import threading
import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    import torch

from backend import resources
from backend.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TAESD location — <repo>/taesd/ in a checkout, backend/_assets/taesd/ in an
# installed wheel (see backend/resources.py).
# ---------------------------------------------------------------------------

_TAESD_DIR = resources.taesd_dir()

_vendored_taesd_module = None


def _load_vendored_taesd():
    """Import the vendored ``taesd.py`` by file path (cached).

    Loaded explicitly rather than via ``import taesd``: the file lives in a
    data directory (not a package), and the bare name ``taesd`` is also used
    by unrelated packages on PyPI — a sys.path-based import would be fragile.
    """
    global _vendored_taesd_module
    if _vendored_taesd_module is None:
        spec = importlib.util.spec_from_file_location(
            "vendored_taesd", _TAESD_DIR / "taesd.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load vendored taesd.py from {_TAESD_DIR}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _vendored_taesd_module = module
    return _vendored_taesd_module


# ---------------------------------------------------------------------------
# Latent → RGB preview helpers
# (technique by @erucipe / @keturn / @torridgristle / @StAlKeR7779)
# ---------------------------------------------------------------------------

# SD 1.x per-channel RGB projection factors (updated for v1.5 by @torridgristle)
_SD1_LATENT_RGB_FACTORS = [
    #    R        G        B
    [0.3444, 0.1385, 0.0670],   # L1
    [0.1247, 0.4027, 0.1494],   # L2
    [-0.3192, 0.2513, 0.2103],  # L3
    [-0.1307, -0.1874, -0.7445],  # L4
]

# SDXL per-channel RGB projection factors (by @StAlKeR7779)
_SDXL_LATENT_RGB_FACTORS = [
    #    R        G        B
    [0.3816, 0.4930, 0.5320],
    [-0.3753, 0.1631, 0.1739],
    [0.1770, 0.3588, -0.2048],
    [-0.4350, -0.2644, -0.4289],
]

# Optional spatial-smoothing kernel applied after the SDXL projection
_SDXL_SMOOTH_MATRIX = [
    [0.0358, 0.0964, 0.0358],
    [0.0964, 0.4711, 0.0964],
    [0.0358, 0.0964, 0.0358],
]


def _sample_to_lowres_estimated_image(
    samples: torch.Tensor,
    latent_rgb_factors: torch.Tensor,
    smooth_matrix: torch.Tensor | None = None,
) -> Image.Image:
    """
    Project a latent sample to a low-resolution RGB preview via a linear
    colour-factor matrix, with an optional smoothing convolution pass.

    Args:
        samples:            shape (1, C, H, W) — single latent from step callback
        latent_rgb_factors: (C, 3) projection matrix
        smooth_matrix:      optional (3, 3) spatial smoothing kernel

    Returns:
        PIL Image (RGB).
    """
    latent_image = samples[0].permute(1, 2, 0) @ latent_rgb_factors  # H×W×3

    if smooth_matrix is not None:
        import torch
        latent_image = latent_image.unsqueeze(0).permute(3, 0, 1, 2)  # 3×1×H×W
        latent_image = torch.nn.functional.conv2d(
            latent_image,
            smooth_matrix.reshape((1, 1, 3, 3)),
            padding=1,
        )
        latent_image = latent_image.permute(1, 2, 3, 0).squeeze(0)  # H×W×3

    latents_ubyte = (
        ((latent_image + 1) / 2)  # scale -1..1 → 0..1
        .clamp(0, 1)
        .mul(0xFF)
        .byte()
    ).cpu()

    return Image.fromarray(latents_ubyte.numpy())


def _latents_to_approx_image(latents: torch.Tensor, *, is_sdxl: bool = False) -> bytes:
    """
    Linear RGB-projection approximation (no neural decoder required).
    Fast but lower quality — used as fallback when TAESD is unavailable.
    """
    import torch
    with torch.no_grad():
        if is_sdxl:
            rgb_factors = torch.tensor(
                _SDXL_LATENT_RGB_FACTORS,
                dtype=latents.dtype,
                device=latents.device,
            )
            smooth = torch.tensor(
                _SDXL_SMOOTH_MATRIX,
                dtype=latents.dtype,
                device=latents.device,
            )
            img = _sample_to_lowres_estimated_image(latents, rgb_factors, smooth)
        else:
            rgb_factors = torch.tensor(
                _SD1_LATENT_RGB_FACTORS,
                dtype=latents.dtype,
                device=latents.device,
            )
            img = _sample_to_lowres_estimated_image(latents, rgb_factors)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=60)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# TAESD-style decoder — lazy-loaded, one instance per (variant, device) pair
# ---------------------------------------------------------------------------

_taesd_cache: dict = {}       # (variant, device_str) → nn.Sequential
_taesd_lock = threading.Lock()

# Latent channels of the TAE-family tiny decoders added by diffusers-ui-j2a.
_TINY_LATENT_CHANNELS = {"taef1": 16, "taef2": 32, "taew21": 16}

# Variants whose preview decodes the scheduler's denoised estimate x̂₀
# (the worker must stash it via a temporary scheduler.step wrapper).
X0_STASH_VARIANTS = ("vae", *sorted(_TINY_LATENT_CHANNELS))


def _load_taesd_decoder(variant: str, device: str):
    """
    Load (or return a cached) TAESD-style decoder for *variant* on *device*.

    variant: "sd1"   → taesd_decoder.pth      Decoder(4)                    — 4-ch, 8× upscale
             "sdxl"  → taesdxl_decoder.pth    Decoder(4)                    — 4-ch, 8× upscale
             "sana"  → taesana_decoder.pth    F32Decoder(32)                — 32-ch, 32× upscale
             "taef1" → taef1_decoder.pth      Decoder(16)                   — FLUX.1 latents
             "taef2" → taef2_decoder.pth      Decoder(32, midblock GN)      — FLUX.2 latents
             "taew21"→ taew2_1_decoder.pth    TAEW21Decoder()               — Wan 2.1 latents
    (taef*/taew21 weights + architectures vendored in taesd/ — madebyollin, MIT.)
    """
    key = (variant, device)
    if key in _taesd_cache:
        return _taesd_cache[key]

    with _taesd_lock:
        if key in _taesd_cache:          # double-checked
            return _taesd_cache[key]

        _weight_map = {
            "sdxl":   "taesdxl_decoder.pth",
            "sana":   "taesana_decoder.pth",
            "sd1":    "taesd_decoder.pth",
            "taef1":  "taef1_decoder.pth",
            "taef2":  "taef2_decoder.pth",
            "taew21": "taew2_1_decoder.pth",
        }
        weight_name = _weight_map.get(variant, "taesd_decoder.pth")
        weight_path = _TAESD_DIR / weight_name

        try:
            _taesd_module = _load_vendored_taesd()
            # One constructor per latent space; SANA is 32× upscale, taef2
            # needs the FLUX.2 group-norm midblock, taew21 is the ported
            # video-TAE decoder (backend/pipeline/taehv_decoder.py).
            if variant == "sana":
                dec = _taesd_module.F32Decoder(latent_channels=32)
            elif variant == "taef1":
                dec = _taesd_module.Decoder(latent_channels=16)
            elif variant == "taef2":
                dec = _taesd_module.Decoder(latent_channels=32, use_midblock_gn=True)
            elif variant == "taew21":
                from backend.pipeline.taehv_decoder import TAEW21Decoder
                dec = TAEW21Decoder(latent_channels=16)
            else:
                dec = _taesd_module.Decoder(latent_channels=4)
            dec = dec.to(device)
            dec.requires_grad_(False)
            # taef2/taew21 ship fp16 weights; the decode path feeds fp32.
            dec.float()
            import torch
            state = torch.load(weight_path, map_location=device, weights_only=True)
            if variant == "taew21":
                dec.load_tae_state_dict(state)
            else:
                dec.load_state_dict(state)
            dec.eval()
            _taesd_cache[key] = dec
            logger.info("Loaded TAESD decoder (%s) from %s", variant, weight_path)
            return dec
        except Exception as exc:
            logger.warning(
                "Could not load TAESD decoder from %s: %s — falling back to approx preview",
                weight_path, exc,
            )
            return None


def _latents_to_taesd_image(latents: torch.Tensor, *, variant: str = "sd1") -> bytes | None:
    """
    Decode latents with TAESD and return JPEG bytes, or return None if the
    decoder could not be loaded (caller falls back to approx).
    """
    device = str(latents.device)
    dec = _load_taesd_decoder(variant, device)
    if dec is None:
        return None

    import torch
    with torch.no_grad():
        # Decoder outputs roughly [0, 1] RGB; clamp for safety.
        rgb = dec(latents.float()).clamp(0, 1)   # (1, 3, H, W)

    rgb_np = rgb[0].permute(1, 2, 0).mul(255).byte().cpu().numpy()
    img = Image.fromarray(rgb_np, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _placeholder_jpeg() -> bytes:
    """Tiny gray JPEG returned when a preview cannot be produced (never fatal)."""
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (64, 64, 64)).save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Pre-decode space conversion — pipeline latent space → the tensor the
# pipeline's *own* (full-size) VAE receives, mirroring each pipeline's final
# decode block. Only the full-VAE fallback needs this; the TAE-family tiny
# decoders consume raw diffusion latents (see _latents_to_tiny_image).
# ---------------------------------------------------------------------------


def _latents_to_pre_vae(latents: torch.Tensor, pipeline, *,
                        height: int | None = None,
                        width: int | None = None) -> torch.Tensor | None:
    """
    Return the tensor the live ``pipeline`` hands to ``pipeline.vae.decode``
    for its final image — or None when the pipeline exposes no VAE.

    Three normalization regimes, each mirroring the pipeline code verbatim:

    * Batch-norm per channel (FLUX.2-shaped VAEs, e.g. MOSS's
      ``AutoencoderKLFlux2``): ``z = z * sqrt(bn.running_var + eps) +
      bn.running_mean``, then — when the VAE itself expects a quarter of the
      channels (diffusion latents are 2×2-patchified) — the exact
      reshape/permute from ``pipeline_moss_image.py``'s decode block.
    * latents_mean / latents_std lists (Qwen-Image / Wan-family VAEs, e.g.
      krea2): ``z = z * std + mean`` (the pipeline's double inversion
      ``z / (1/std) + mean`` written directly).
    * Scalar ``scaling_factor``/``shift_factor`` (zimage, SD-era): the
      existing ``z = z / scaling + shift`` inversion.
    """
    vae = getattr(pipeline, "vae", None)
    if vae is None:
        return None
    x = latents
    if x.ndim == 3 and hasattr(pipeline, "_unpack_latents"):
        # packed patch-token sequence (krea2) → spatial (usually 5-D) tensor
        x = pipeline._unpack_latents(x, height, width)
    elif x.ndim == 3:
        # FLUX.2 Klein packs with a plain row-major flatten (no _unpack_latents
        # method) — reshape it back so the bn inversion below matches on the
        # channel axis (diffusers-ui-2xi.4, the full-VAE fallback path).
        x = _flux2_unpack_packed(x, pipeline, height, width)
    x = x.to(vae.dtype)
    cfg = vae.config
    bn = getattr(vae, "bn", None)
    bn_eps = getattr(cfg, "batch_norm_eps", None)
    if bn is not None and bn_eps is not None \
            and getattr(bn, "running_mean", None) is not None \
            and x.shape[1] == bn.running_mean.numel():
        import torch
        view = (1, -1) + (1,) * (x.ndim - 2)
        x = (x * torch.sqrt(bn.running_var.view(view) + bn_eps).to(x)
             + bn.running_mean.view(view).to(x))
        want = getattr(cfg, "latent_channels", None)
        if want and x.ndim == 4 and x.shape[1] == 4 * want:
            b, c, h, w = x.shape
            x = x.reshape(b, c // 4, 2, 2, h, w).permute(
                0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        return x
    mean = getattr(cfg, "latents_mean", None)
    std = getattr(cfg, "latents_std", None)
    if mean is not None and std is not None and x.shape[1] == len(mean):
        import torch
        view = (1, -1) + (1,) * (x.ndim - 2)
        std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(view)
        mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(view)
        return x * std_t + mean_t
    scaling = getattr(cfg, "scaling_factor", None)
    shift = getattr(cfg, "shift_factor", None)
    if scaling:
        x = x / scaling
    if shift is not None:
        x = x + shift
    return x


# ---------------------------------------------------------------------------
# Full-VAE preview — fallback for latent spaces, and the shipped path for
# rows whose space has no tiny decoder
# ---------------------------------------------------------------------------


def _latents_to_vae_image(latents: torch.Tensor, pipeline, *,
                          height: int | None = None,
                          width: int | None = None) -> bytes | None:
    """
    Decode a latent with the pipeline's own (already GPU-resident) VAE.

    Used for the ``"vae"`` preview variant (diffusers-ui-bi4) and as the
    fallback when a tiny decoder is unavailable or fails. The worker feeds
    this the scheduler's denoised estimate (x̂₀), so the decode sees
    near-clean latents — exactly what the final image decode sees; the
    normalization is applied by :func:`_latents_to_pre_vae`, mirroring the
    pipeline's own final decode.

    Args:
        latents:  shape (1, C, H, W) latent (or (1, S, C·p²) packed, for
                  token-patchified pipelines like krea2) in pipeline space
        pipeline: the live pipeline object (must expose ``.vae``)
        height/width: final image size, needed to unpack packed latents

    Returns:
        JPEG bytes, or None when no VAE is available / the decode failed.
    """
    vae = getattr(pipeline, "vae", None)
    if vae is None:
        return None
    try:
        import torch
        with torch.no_grad():
            x = _latents_to_pre_vae(latents, pipeline, height=height, width=width)
            rgb = vae.decode(x, return_dict=False)[0]        # ~[-1, 1]
            if rgb.ndim == 5:                                 # video-style VAE
                rgb = rgb[:, :, 0]
            rgb = (rgb.float() / 2 + 0.5).clamp(0, 1)
        rgb_np = rgb[0].permute(1, 2, 0).mul(255).byte().cpu().numpy()
        img = Image.fromarray(rgb_np, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    except Exception as exc:
        logger.warning("VAE preview decode failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# TAE-family tiny-decoder previews (diffusers-ui-j2a)
# ---------------------------------------------------------------------------

# taew2_1 is the heaviest of the tiny decoders (~2GB peak at 1024² per
# InvokeAI's measurements) — cap decoded frames at this pixel long edge by
# downscaling the latent grid first (InvokeAI caps its preview likewise).
_TAEW21_MAX_EDGE_PX = 512

# Variants handled by _latents_to_tiny_image, ordered by latent channels.
_TINY_VARIANTS = tuple(sorted(_TINY_LATENT_CHANNELS))


def _flux2_unpack_packed(x: torch.Tensor, pipeline,
                         height: int | None,
                         width: int | None) -> torch.Tensor:
    """Inverse of ``Flux2KleinPipeline._pack_latents``: the 3-D sampling
    latents ``(B, hh*ww, 128)`` → the 4-D patchified grid ``(B, 128, hh, ww)``
    (diffusers-ui-2xi.4).

    Klein's final decode uses ``_unpack_latents_with_ids`` — but step
    callbacks never see the position ids. That is unnecessary here: the
    packing is a plain row-major flatten of the grid, so a reshape inverts it
    EXACTLY. The grid mirrors the pipeline's own math
    (``prepare_latents``): ``dim → 2*(dim // (vae_scale_factor*2))`` latent
    dims, then the 2×2 patchify halves them again.

    Returns ``x`` unchanged when the shape cannot be reconciled (dims
    unknown/contradictory) — the decode then fails and the caller falls back,
    exactly like every other structural mismatch here.
    """
    if x.ndim != 3:
        return x
    b, seq, ch = x.shape
    vsf = getattr(pipeline, "vae_scale_factor", None)
    if not vsf:
        blocks = getattr(getattr(pipeline, "vae", None), "config", None)
        blocks = getattr(blocks, "block_out_channels", None) if blocks else None
        vsf = 2 ** (len(blocks) - 1) if blocks else 8
    if height and width:
        hh = (2 * (int(height) // (vsf * 2))) // 2
        ww = (2 * (int(width) // (vsf * 2))) // 2
        if hh > 0 and ww > 0 and hh * ww == seq:
            return x.permute(0, 2, 1).reshape(b, ch, hh, ww)
        # snapped dims and the token count disagree (e.g. a non-16-multiple
        # output) — only a square fallback below can save this frame
    side = math.isqrt(seq)
    if side * side == seq:
        return x.permute(0, 2, 1).reshape(b, ch, side, side)
    return x


def _tiny_decoder_input(latents: torch.Tensor, variant: str, pipeline,
                        height: int | None = None,
                        width: int | None = None) -> torch.Tensor:
    """
    Bring x̂₀ into the *structural* shape the tiny net expects — WITHOUT any
    normalization inversion.

    Every TAESD-family decoder is distilled against the diffusion model's
    own latent space: madebyollin publishes the drop-in AutoencoderTiny
    configs with ``scaling_factor=1.0, shift_factor=0.0`` (so pipelines
    "invert" to a no-op), the official TAEF2 wrapper installs an *identity*
    BatchNorm to neutralize the pipeline's bn denormalization before
    ``vae.decode``, and the taehv README states it outright ("TAEHV does not
    use any latent scales / shifts … encodes / decodes exactly what
    diffusion models use"). Applying the real VAE's normalization here is
    the documented failure mode (dark / oversaturated frames).

    Structural handling only:
    * taew21 (krea2): packed (B, S, C·p²) token sequences → unpack via the
      pipeline's own ``_unpack_latents`` → 4-D spatial grid.
    * taef2 (openmoss): diffusion latents are 2×2-patchified (B, 128, h, w)
      → unpatchify to the VAE grid (B, 32, 2h, 2w) — the reshape/permute
      from ``pipeline_moss_image.py``, minus its bn denormalization.
      FLUX.2 Klein also targets this space but samples packed 3-D
      (B, h*w, 128) token sequences → those are reshaped to the 4-D patchified
      grid FIRST via ``_flux2_unpack_packed`` (diffusers-ui-2xi.4).
    * taef1 (zimage): latents are already (B, 16, h, w).
    """
    x = latents
    if variant == "taew21":
        if x.ndim == 3 and hasattr(pipeline, "_unpack_latents"):
            x = pipeline._unpack_latents(x, height, width)
        if x.ndim == 5:
            x = x[:, :, 0]
    elif variant == "taef2":
        want = _TINY_LATENT_CHANNELS["taef2"]
        if x.ndim == 3:
            # FLUX.2 Klein: (B, S, 4·want) packed tokens → (B, 4·want, h, w)
            x = _flux2_unpack_packed(x, pipeline, height, width)
        if x.ndim == 4 and x.shape[1] == 4 * want:
            b, c, h, w = x.shape
            x = x.reshape(b, c // 4, 2, 2, h, w).permute(
                0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    return x


def _taew21_fit_latents(latents: torch.Tensor) -> torch.Tensor:
    """Downscale a (B, 16, h, w) latent grid so the decoded frame's long
    edge stays within _TAEW21_MAX_EDGE_PX. Bilinear on latents is fine for a
    preview — the tiny decoder's output is already soft by design."""
    h, w = latents.shape[-2], latents.shape[-1]
    if max(h, w) * 8 <= _TAEW21_MAX_EDGE_PX:
        return latents
    import torch
    scale = _TAEW21_MAX_EDGE_PX / (max(h, w) * 8)
    return torch.nn.functional.interpolate(
        latents, scale_factor=scale, mode="bilinear", align_corners=False)


def _latents_to_tiny_image(latents: torch.Tensor, *, variant: str,
                           pipeline=None, height: int | None = None,
                           width: int | None = None) -> bytes | None:
    """
    Decode x̂₀ with the TAE-family tiny decoder for *variant*; JPEG q85.
    Returns None on any failure (missing weights, bad shapes) — the caller
    falls back to the full-VAE path. Never touches ``pipeline.vae.decode``.
    """
    try:
        x = _tiny_decoder_input(latents, variant, pipeline, height, width)
        if variant == "taew21":
            x = _taew21_fit_latents(x)
        dec = _load_taesd_decoder(variant, str(x.device))
        if dec is None:
            return None
        import torch
        with torch.no_grad():
            # Decoder outputs roughly [0, 1] RGB; clamp for safety.
            rgb = dec(x.float()).clamp(0, 1)               # (1, 3, H, W)
        rgb_np = rgb[0].permute(1, 2, 0).mul(255).byte().cpu().numpy()
        img = Image.fromarray(rgb_np, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    except Exception as exc:
        logger.warning("TAE %s preview decode failed: %s", variant, exc)
        return None


def latents_to_preview_image(
    latents: torch.Tensor,
    *,
    is_sdxl: bool = False,
    variant: str | None = None,
    pipeline=None,
    height: int | None = None,
    width: int | None = None,
) -> bytes:
    """
    Convert a latent tensor to a preview JPEG.

    Dispatches to the appropriate decoder for ``variant``:

    * ``"sd1"`` / ``"sdxl"`` / ``"sana"`` — TAESD (higher quality) or the
      linear-approximation method, per ``settings.preview_method``.
    * ``"taef1"`` / ``"taef2"`` / ``"taew21"`` — TAE-family tiny decoders
      for the 16/32-ch flow-match spaces (diffusers-ui-j2a). On any failure
      falls back to the full-VAE decode of the same x̂₀, then to a
      placeholder. Never fatal. (``pipeline`` is only needed for that
      fallback / structural unpacking — the tiny decode itself never calls
      ``pipeline.vae.decode``.)
    * ``"vae"`` — always decodes with the pipeline's own VAE (``pipeline``
      kwarg required; no TAESD / approx path exists for those latent
      spaces).

    Args:
        latents:  shape (1, C, H, W) — single-item latent from a step
                  callback or scheduler stash; may be a packed (1, S, C′)
                  token sequence for pipelines that patchify latents
        is_sdxl:  select SDXL weights / projection factors when True
                  (ignored when *variant* is given explicitly)
        variant:  decoder key from BaseSpec.capabilities.preview_variant
        pipeline: the live diffusers pipeline (for "vae" and the tiny-decoder
                  fallback / packed-latent unpacking)
        height:   final image height (needed to unpack packed latents)
        width:    final image width  (needed to unpack packed latents)

    Returns:
        JPEG bytes suitable for WebSocket transmission.
    """
    if variant is None:
        variant = "sdxl" if is_sdxl else "sd1"

    if variant == "vae":
        result = _latents_to_vae_image(
            latents, pipeline, height=height, width=width) if pipeline is not None else None
        return result if result is not None else _placeholder_jpeg()

    if variant in _TINY_VARIANTS:
        result = _latents_to_tiny_image(
            latents, variant=variant, pipeline=pipeline, height=height, width=width)
        if result is None:
            # weights missing / decode failed → full-VAE fallback → placeholder
            result = _latents_to_vae_image(
                latents, pipeline, height=height, width=width) if pipeline is not None else None
        return result if result is not None else _placeholder_jpeg()

    if settings.preview_method == "taesd":
        result = _latents_to_taesd_image(latents, variant=variant)
        if result is not None:
            return result
        # Fall through to approx if TAESD is unavailable

    # Approx does not support SANA's 32-channel latents — return empty 1×1 JPEG
    if variant == "sana":
        return _placeholder_jpeg()

    return _latents_to_approx_image(latents, is_sdxl=(variant == "sdxl"))


class PreviewBroadcaster:
    """
    Maintains a set of active WebSocket connections and broadcasts
    preview frames to all of them.

    Sends are fire-and-forget (asyncio.create_task).  If a connection still has
    a send in-flight when the next frame arrives the new frame is silently
    dropped for that client — this prevents slow consumers from stalling the
    worker while keeping latency near-zero for fast consumers.
    """

    def __init__(self):
        self._connections: set = set()
        self._sending: set = set()    # connections with a send currently in-flight

    def add(self, ws) -> None:
        self._connections.add(ws)

    def remove(self, ws) -> None:
        self._connections.discard(ws)
        self._sending.discard(ws)

    async def _deliver(self, ws, payload: str) -> None:
        """Single-connection fire-and-forget send."""
        try:
            await ws.send_text(payload)
        except Exception:
            # Connection died — evict it.
            self._connections.discard(ws)
        finally:
            self._sending.discard(ws)

    async def broadcast(
        self,
        item_id: int,
        step: int,
        total_steps: int,
        jpeg_bytes: bytes,
    ) -> None:
        """Broadcast a preview frame to all connected clients."""
        if not self._connections:
            return
        payload = json.dumps({
            "type": "preview",
            "item_id": item_id,
            "step": step,
            "total_steps": total_steps,
            "image_b64": base64.b64encode(jpeg_bytes).decode(),
        })
        for ws in list(self._connections):
            if ws in self._sending:
                continue          # client hasn't drained last frame — drop this one
            self._sending.add(ws)
            asyncio.create_task(self._deliver(ws, payload))

    async def broadcast_event(self, event_type: str, data: dict) -> None:
        """Broadcast a domain event to all connected clients (fire-and-forget).

        Unlike preview frames, events are never dropped — each connected client
        gets its own send task regardless of in-flight state.
        """
        if not self._connections:
            return
        payload = json.dumps({"type": "event", "event": event_type, "data": data})
        for ws in list(self._connections):
            asyncio.create_task(self._deliver(ws, payload))

