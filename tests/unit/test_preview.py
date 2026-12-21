"""Unit tests for backend/pipeline/preview.py"""
import asyncio
import io
import pytest
import torch
from PIL import Image
from backend.pipeline import preview
from backend.pipeline.preview import latents_to_preview_image, PreviewBroadcaster


# ── "vae" variant (diffusers-ui-bi4): full-VAE decode previews ─────────────

class _FakeVAEConfig:
    def __init__(self, scaling_factor=2.0, shift_factor=0.5):
        self.scaling_factor = scaling_factor
        self.shift_factor = shift_factor


class _FakeVAE:
    dtype = torch.float32

    def __init__(self, config=None, fail=False):
        self.config = config if config is not None else _FakeVAEConfig()
        self.fail = fail
        self.decode_input = None

    def decode(self, x, return_dict=False):
        self.decode_input = x
        if self.fail:
            raise RuntimeError("CUDA out of memory (simulated)")
        # full-frame mid grey in the pipeline's [-1, 1] output convention
        return (torch.zeros(1, 3, 16, 16),)


class _FakePipe:
    def __init__(self, vae):
        self.vae = vae


def test_vae_variant_decodes_and_returns_valid_jpeg():
    vae = _FakeVAE()
    latents = torch.randn(1, 16, 8, 8)
    result = latents_to_preview_image(
        latents, variant="vae", pipeline=_FakePipe(vae)
    )
    img = Image.open(io.BytesIO(result))
    assert img.format == "JPEG"
    assert img.mode == "RGB"
    assert img.size == (16, 16)


def test_vae_variant_inverts_scaling_and_shift():
    """Must mirror ZImagePipeline's final decode: x/scaling + shift."""
    vae = _FakeVAE(_FakeVAEConfig(scaling_factor=2.0, shift_factor=0.5))
    latents = torch.randn(1, 16, 8, 8)
    latents_to_preview_image(latents, variant="vae", pipeline=_FakePipe(vae))
    expected = (latents / 2.0) + 0.5
    assert torch.allclose(vae.decode_input, expected)


def test_vae_variant_handles_missing_config_attrs():
    class _NoAffineConfig:
        scaling_factor = None
        shift_factor = None

    vae = _FakeVAE(_NoAffineConfig())
    latents = torch.randn(1, 16, 8, 8)
    latents_to_preview_image(latents, variant="vae", pipeline=_FakePipe(vae))
    assert torch.equal(vae.decode_input, latents)


def test_vae_variant_without_pipeline_returns_placeholder():
    result = latents_to_preview_image(
        torch.randn(1, 16, 8, 8), variant="vae", pipeline=None
    )
    img = Image.open(io.BytesIO(result))
    assert img.format == "JPEG"
    assert img.size == (8, 8)


def test_vae_variant_decode_failure_is_nonfatal():
    vae = _FakeVAE(fail=True)
    result = latents_to_preview_image(
        torch.randn(1, 16, 8, 8), variant="vae", pipeline=_FakePipe(vae)
    )
    img = Image.open(io.BytesIO(result))
    assert img.format == "JPEG"
    assert img.size == (8, 8)  # gray placeholder, never fatal


# ── TAE-family tiny-decoder variants (diffusers-ui-j2a) ─────────────────────

class _RecorderDecoder:
    """Stand-in for a loaded tiny decoder: records inputs, emits gray RGB."""

    def __init__(self, upscale=8):
        self.inputs = []
        self.upscale = upscale

    def __call__(self, x):
        self.inputs.append(x)
        return torch.zeros(1, 3, x.shape[-2] * self.upscale, x.shape[-1] * self.upscale)


class _ExplodingVAE:
    """pipeline.vae whose decode must NEVER be called on a tiny-decoder path."""
    dtype = torch.float32
    config = None

    def decode(self, *a, **k):
        raise AssertionError("full-VAE decode called during tiny-preview path")


class _TinyPipe:
    vae = _ExplodingVAE()


class _PackedPipe(_TinyPipe):
    """krea2-style: scheduler-space latents are (B, S, C·p²) token sequences."""

    def _unpack_latents(self, latents, height, width):
        b, _s, c = latents.shape
        lh, lw = height // 8, width // 8
        return latents.view(b, lh // 2, lw // 2, c // 4, 2, 2) \
            .permute(0, 3, 1, 4, 2, 5).reshape(b, c // 4, 1, lh, lw)


def _stub_decoder(monkeypatch, variant, dec):
    monkeypatch.setitem(preview._taesd_cache, (variant, "cpu"), dec)


def test_taef1_feeds_raw_diffusion_latents(monkeypatch):
    """The TAE net consumes x̂₀ UNCHANGED — no scaling/shift inversion (its
    published AutoencoderTiny configs carry scaling_factor=1.0/shift=0.0)."""
    dec = _RecorderDecoder()
    _stub_decoder(monkeypatch, "taef1", dec)
    latents = torch.randn(1, 16, 6, 5)
    preview.latents_to_preview_image(latents, variant="taef1", pipeline=_TinyPipe())
    assert dec.inputs and torch.equal(dec.inputs[0], latents.float())


def test_taef2_unpatchifies_without_denormalizing():
    """(B,128,h,w) MOSS latents → (B,32,2h,2w) VAE grid via the exact
    pipeline_moss_image.py reshape — but NO batch-norm denormalization."""
    x = torch.arange(1 * 128 * 4 * 4, dtype=torch.float32).reshape(1, 128, 4, 4)
    got = preview._tiny_decoder_input(x, "taef2", None)
    want = x.reshape(1, 32, 2, 2, 4, 4).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, 8, 8)
    assert got.shape == (1, 32, 8, 8)
    assert torch.equal(got, want)
    # already-unpatchified latents pass through untouched
    y = torch.randn(1, 32, 8, 8)
    assert preview._tiny_decoder_input(y, "taef2", None) is y


# ── FLUX.2 Klein packed 3-D latents (diffusers-ui-2xi.4) ────────────────────

class _KleinPipe:
    """Flux2KleinPipeline-shaped stub: f8 VAE (vae_scale_factor 8), latents
    sampled as (B, hh*ww, 128) packed token sequences."""
    vae_scale_factor = 8


def test_taef2_unpacks_flux2_packed_tokens():
    """(B, S, 128) → (B,128,hh,ww) → unpatchified (B,32,2hh,2ww) — the exact
    inverse of the pipeline's row-major _pack_latents, no ids needed. Output
    dims: 256×256 with vsf 8 → grid 16×16."""
    x = torch.randn(1, 16 * 16, 128)
    got = preview._tiny_decoder_input(x, "taef2", _KleinPipe(),
                                      height=256, width=256)
    assert got.shape == (1, 32, 32, 32)
    # equality against the hand-inverted pipeline math
    grid = x.permute(0, 2, 1).reshape(1, 128, 16, 16)
    want = grid.reshape(1, 32, 2, 2, 16, 16).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, 32, 32)
    assert torch.equal(got, want)


def test_taef2_flux2_packed_non_square_grid():
    """1024×512 → grids 64×32 — the sequence length only factorizes with BOTH
    dims, proving the reshape uses the snapped output aspect, not a guess."""
    x = torch.randn(1, 64 * 32, 128)
    got = preview._tiny_decoder_input(x, "taef2", _KleinPipe(),
                                      height=1024, width=512)
    assert got.shape == (1, 32, 128, 64)


def test_taef2_flux2_packed_square_fallback_without_dims():
    """No height/width (worker edge case) — a perfect-square token count still
    unpacks; the 4096=64×64 grid of a 1024² run."""
    x = torch.randn(1, 64 * 64, 128)
    got = preview._tiny_decoder_input(x, "taef2", _KleinPipe())
    assert got.shape == (1, 32, 128, 128)


def test_taef2_flux2_packed_unreconcilable_passes_through():
    """Token count contradicts every grid → return unchanged; the decode then
    fails and the caller falls back (never a silent scramble)."""
    x = torch.randn(1, 33, 128)
    got = preview._tiny_decoder_input(x, "taef2", _KleinPipe(),
                                      height=256, width=256)
    assert got is x


def test_flux2_packed_unpack_for_full_vae_fallback():
    """The full-VAE fallback path must see the same unpack: 128-ch grid feeds
    the batch-norm inversion + pipeline-style unpatchify to 32 ch."""
    class _Bn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.running_mean = torch.zeros(128)
            self.running_var = torch.ones(128)

    class _Cfg:
        batch_norm_eps = 1e-4
        latent_channels = 32
        scaling_factor = None
        shift_factor = None
        latents_mean = None
        latents_std = None

    class _BnVAE:
        dtype = torch.float32
        config = _Cfg()
        bn = _Bn()

    class _Pipe:
        vae = _BnVAE()
        vae_scale_factor = 8

    x = torch.randn(1, 16 * 16, 128)
    out = preview._latents_to_pre_vae(x, _Pipe(), height=256, width=256)
    assert out.shape == (1, 32, 32, 32)


def test_taew21_unpacks_packed_latents(monkeypatch):
    dec = _RecorderDecoder()
    _stub_decoder(monkeypatch, "taew21", dec)
    latents = torch.randn(1, 32 * 16, 64)     # (B, tokens, C·p²), 64×32 latent grid
    preview.latents_to_preview_image(
        latents, variant="taew21", pipeline=_PackedPipe(), height=512, width=256,
    )
    assert dec.inputs and dec.inputs[0].shape == (1, 16, 64, 32)


def test_taew21_caps_decoded_long_edge():
    big = torch.randn(1, 16, 128, 96)         # 1024×768 px
    small = preview._taew21_fit_latents(big)
    assert max(small.shape[-2:]) * 8 <= preview._TAEW21_MAX_EDGE_PX
    ok = torch.randn(1, 16, 60, 60)           # 480 px — passes through
    assert preview._taew21_fit_latents(ok) is ok


@pytest.mark.parametrize("variant,shape", [
    ("taef1", (1, 16, 4, 4)),    # Decoder(16), 8× → 32×32
    ("taef2", (1, 128, 2, 2)),   # unpatchify → Decoder(32, GN), 8× → 32×32
    ("taew21", (1, 16, 4, 4)),   # ported TAEHV decoder, 8× → 32×32
])
def test_tiny_variants_decode_with_vendored_weights(variant, shape):
    """End-to-end with the REAL vendored weights: valid JPEG, and the full
    VAE is never touched (an _ExplodingVAE would have raised — the placeholder
    or an error would surface instead of the expected frame size)."""
    preview._taesd_cache.pop((variant, "cpu"), None)  # don't share stubs
    result = latents_to_preview_image(
        torch.randn(*shape), variant=variant, pipeline=_TinyPipe(),
        height=512, width=512,
    )
    img = Image.open(io.BytesIO(result))
    assert img.format == "JPEG" and img.mode == "RGB"
    assert img.size == (32, 32)


def test_tiny_variant_missing_weights_falls_back_to_full_vae(monkeypatch):
    _stub_decoder(monkeypatch, "taef1", None)     # simulate missing weights
    vae = _FakeVAE()
    result = latents_to_preview_image(
        torch.randn(1, 16, 8, 8), variant="taef1", pipeline=_FakePipe(vae)
    )
    assert Image.open(io.BytesIO(result)).format == "JPEG"
    assert vae.decode_input is not None           # the full-VAE fallback ran


def test_tiny_variant_decode_failure_is_nonfatal(monkeypatch):
    class _Boom:
        def __call__(self, x):
            raise RuntimeError("simulated decode OOM")
    _stub_decoder(monkeypatch, "taef1", _Boom())
    result = latents_to_preview_image(
        torch.randn(1, 16, 8, 8), variant="taef1", pipeline=None
    )
    img = Image.open(io.BytesIO(result))
    assert img.format == "JPEG" and img.size == (8, 8)  # placeholder


def test_returns_bytes():
    latents = torch.randn(1, 4, 64, 80)
    result = latents_to_preview_image(latents)
    assert isinstance(result, bytes)
    assert len(result) > 0


def test_output_is_valid_jpeg():
    latents = torch.randn(1, 4, 64, 80)
    result = latents_to_preview_image(latents)
    img = Image.open(io.BytesIO(result))
    assert img.format == "JPEG"


def test_output_is_rgb():
    latents = torch.randn(1, 4, 64, 80)
    result = latents_to_preview_image(latents)
    img = Image.open(io.BytesIO(result))
    assert img.mode == "RGB"


def test_handles_all_zeros():
    latents = torch.zeros(1, 4, 64, 80)
    result = latents_to_preview_image(latents)
    assert isinstance(result, bytes)
    assert len(result) > 0


def test_handles_large_values():
    latents = torch.randn(1, 4, 64, 80) * 1000
    result = latents_to_preview_image(latents)
    assert isinstance(result, bytes)


@pytest.mark.asyncio
async def test_broadcaster_add_and_remove():
    broadcaster = PreviewBroadcaster()

    class FakeWs:
        messages = []
        async def send_text(self, msg):
            self.messages.append(msg)

    ws = FakeWs()
    broadcaster.add(ws)
    assert ws in broadcaster._connections
    broadcaster.remove(ws)
    assert ws not in broadcaster._connections


@pytest.mark.asyncio
async def test_broadcaster_sends_to_all_connections():
    broadcaster = PreviewBroadcaster()

    class FakeWs:
        def __init__(self):
            self.messages = []
        async def send_text(self, msg):
            self.messages.append(msg)

    ws1, ws2 = FakeWs(), FakeWs()
    broadcaster.add(ws1)
    broadcaster.add(ws2)
    await broadcaster.broadcast(item_id=1, step=5, total_steps=20, jpeg_bytes=b"fake")
    await asyncio.sleep(0)
    assert len(ws1.messages) == 1
    assert len(ws2.messages) == 1


@pytest.mark.asyncio
async def test_broadcaster_removes_dead_connections():
    broadcaster = PreviewBroadcaster()

    class DeadWs:
        async def send_text(self, msg):
            raise RuntimeError("connection closed")

    ws = DeadWs()
    broadcaster.add(ws)
    await broadcaster.broadcast(item_id=1, step=1, total_steps=10, jpeg_bytes=b"x")
    await asyncio.sleep(0)
    assert ws not in broadcaster._connections


