"""Unit tests for Normalized Attention Guidance (diffusers-ui-cx3).

Three contract surfaces:
  * ``apply_nag`` — pure math: identity short-circuits, L1 clamp bound,
    shape/device/dtype preservation (bf16 without NaN).
  * ``nag_context`` — install/restore of the transformer hook on the REAL
    (tiny, random-init, CPU) ``ZImageTransformer2DModel``, including the
    exception path and the inert no-op cases.
  * ``_should_use_nag`` / ``get_critical_params`` — the activation truth table
    and batch grouping, so blank-negative and CFG>1 items never share a batch
    with (or pay the overhead of) active-NAG items.
"""
import pytest
import torch
from types import SimpleNamespace

from diffusers import ZImageTransformer2DModel

from backend.domain import CriticalParams, make_params
from backend.model_registry.bases import spec_for, spec_to_public_dict
from backend.pipeline.batcher import get_critical_params, nag_requested
from backend.pipeline.nag import _SEQ_MULTI_OF, apply_nag, nag_context
from backend.pipeline.worker import _should_use_nag


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------

def tiny_zimage(n_layers: int = 2) -> ZImageTransformer2DModel:
    """Random-init Z-Image transformer with a RoPE-consistent tiny config:
    head_dim = dim/n_heads = 8 = sum(axes_dims) (each part even, so the complex
    frequency count matches head_dim//2), temporal axis long enough for the
    32-padded caption offset."""
    return ZImageTransformer2DModel(
        dim=32, n_layers=n_layers, n_refiner_layers=1, n_heads=4, n_kv_heads=4,
        cap_feat_dim=16, qk_norm=True, axes_dims=[4, 2, 2],
        axes_lens=[128, 16, 16],
    )


def _call(transformer, x, t, caps):
    return transformer(x, t, caps, return_dict=False)[0]


def _one_row_inputs():
    torch.manual_seed(0)
    x = [torch.randn(16, 1, 8, 8)]
    t = torch.tensor([0.5])
    pos = [torch.randn(5, 16)]
    neg = [torch.randn(7, 16)]
    return x, t, pos, neg


# ---------------------------------------------------------------------------
# apply_nag — pure math
# ---------------------------------------------------------------------------

def test_apply_nag_identity_when_scale_one_or_alpha_zero():
    zp = torch.randn(2, 6, 32)
    zn = torch.randn(2, 6, 32)
    assert apply_nag(zp, zn, scale=1.0, tau=2.5, alpha=0.25) is zp
    assert apply_nag(zp, zn, scale=0.5, tau=2.5, alpha=0.25) is zp   # below range
    assert apply_nag(zp, zn, scale=3.0, tau=2.5, alpha=0.0) is zp    # exact no-op
    assert apply_nag(zp, zn, scale=3.0, tau=2.5, alpha=-1.0) is zp


def test_apply_nag_enforces_l1_clamp_bound():
    """With alpha=1 the output is the clamped Z_hat itself, so per-token L1
    drift must be strictly bounded by tau even at an extreme scale."""
    torch.manual_seed(1)
    zp = torch.randn(4, 10, 64)
    zn = torch.randn(4, 10, 64) * 5.0
    for scale in (2.0, 10.0, 100.0):
        out = apply_nag(zp, zn, scale=scale, tau=2.5, alpha=1.0)
        ratio = out.abs().sum(-1) / (zp.abs().sum(-1) + 1e-6)
        assert torch.all(ratio <= 2.5 + 1e-3), f"scale={scale} max ratio {ratio.max()}"


def test_apply_nag_preserves_shape_dtype_and_stays_finite():
    zp = torch.randn(2, 10, 32, dtype=torch.bfloat16)
    zn = torch.randn(2, 10, 32, dtype=torch.bfloat16)
    out = apply_nag(zp, zn, scale=100.0, tau=2.5, alpha=0.25)
    assert out.shape == zp.shape
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all(), "bf16 path produced NaN/inf"


def test_apply_nag_moves_toward_negative_when_scale_below_one():
    """scale is clamped off below 1.0 (no-op), NOT inverted — guards against a
    future refactor silently turning the short-circuit into extrapolation-
    toward-negative."""
    zp = torch.randn(1, 4, 16)
    zn = torch.randn(1, 4, 16)
    out = apply_nag(zp, zn, scale=0.5, tau=2.5, alpha=0.5)
    assert torch.equal(out, zp)


def test_seq_multi_of_matches_diffusers_transformer():
    """The hook's own sequence padding math must track the model constant."""
    from diffusers.models.transformers import transformer_z_image as tz
    assert _SEQ_MULTI_OF == tz.SEQ_MULTI_OF


# ---------------------------------------------------------------------------
# nag_context — real (tiny) transformer hook install/restore
# ---------------------------------------------------------------------------

def test_nag_context_guides_and_restores_tiny_transformer():
    t = tiny_zimage()
    pipe = SimpleNamespace(transformer=t)
    x, tv, pos, neg = _one_row_inputs()
    with torch.no_grad():
        baseline = _call(t, x, tv, pos)[0].clone()
        with nag_context(pipe, "zimage", neg, scale=3.0, tau=2.5, alpha=0.25) as st:
            guided = _call(t, x, tv, pos)[0].clone()
    assert st is not None and st.applied, "NAG hook never ran"
    assert not torch.allclose(guided, baseline), "guided output identical to baseline"
    # Restored: no instance-level forwards/markers, no pre-hooks left.
    for block in t.layers:
        assert "forward" not in block.__dict__
        assert "_nag_installed_marker" not in block.__dict__
    assert not t._forward_pre_hooks
    with torch.no_grad():
        after = _call(t, x, tv, pos)[0]
    assert torch.equal(after, baseline), "post-context output diverged"


def test_nag_context_restores_on_exception():
    t = tiny_zimage()
    pipe = SimpleNamespace(transformer=t)
    x, tv, pos, neg = _one_row_inputs()
    with torch.no_grad():
        baseline = _call(t, x, tv, pos)[0].clone()
        with pytest.raises(RuntimeError):
            with nag_context(pipe, "zimage", neg, scale=3.0, tau=2.5, alpha=0.25):
                _call(t, x, tv, pos)
                raise RuntimeError("GenerationCancelled-like")
        after = _call(t, x, tv, pos)[0]
    for block in t.layers:
        assert "forward" not in block.__dict__
    assert not t._forward_pre_hooks
    assert torch.equal(after, baseline)


def test_nag_context_with_negative_equal_to_positive_is_near_neutral():
    """If the negative conditioning equals the positive one, Z_neg ≈ Z_pos on
    the image queries (the negative branch is a separate context_refiner pass,
    so it's numerically close, not bitwise equal), and the guided output must
    deviate from the baseline FAR LESS than a genuinely different negative."""
    t = tiny_zimage()
    pipe = SimpleNamespace(transformer=t)
    x, tv, pos, neg = _one_row_inputs()
    with torch.no_grad():
        baseline = _call(t, x, tv, pos)[0].clone()
        with nag_context(pipe, "zimage", pos, scale=3.0, tau=2.5, alpha=0.5):
            neutral = _call(t, x, tv, pos)[0].clone()
        with nag_context(pipe, "zimage", neg, scale=3.0, tau=2.5, alpha=0.5):
            real = _call(t, x, tv, pos)[0]
    neutral_dev = (neutral - baseline).abs().mean().item()
    real_dev = (real - baseline).abs().mean().item()
    assert neutral_dev < real_dev * 0.25, (neutral_dev, real_dev)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(scale=1.0, tau=2.5, alpha=0.25),   # scale <= 1.0 → off
        dict(scale=3.0, tau=2.5, alpha=0.0),    # alpha <= 0.0 → off
    ],
)
def test_nag_context_inert_for_off_settings(kwargs):
    t = tiny_zimage()
    pipe = SimpleNamespace(transformer=t)
    x, tv, pos, neg = _one_row_inputs()
    with torch.no_grad():
        with nag_context(pipe, "zimage", neg, **kwargs) as st:
            assert st is None
            assert not t._forward_pre_hooks
            out = _call(t, x, tv, pos)
        assert not any("forward" in b.__dict__ for b in t.layers)


def test_nag_context_inert_for_empty_negative():
    t = tiny_zimage()
    pipe = SimpleNamespace(transformer=t)
    x, tv, pos, _ = _one_row_inputs()
    with torch.no_grad():
        baseline = _call(t, x, tv, pos)[0].clone()
        with nag_context(pipe, "zimage", [], scale=3.0, tau=2.5, alpha=0.25) as st:
            assert st is None
            out = _call(t, x, tv, pos)[0]
    assert torch.equal(out, baseline)


def test_nag_context_rejects_unknown_base():
    pipe = SimpleNamespace(transformer=tiny_zimage())
    with pytest.raises(ValueError, match="no attention hook"):
        with nag_context(pipe, "sana", [torch.randn(4, 16)],
                         scale=3.0, tau=2.5, alpha=0.25):
            pass  # pragma: no cover — context entry must raise


def test_nag_context_batch_and_cfg_doubled_rows():
    """Two-row batch with ragged negatives, and the CFG-doubled row layout
    (2·B rows, positive half first), must both run without NaN."""
    t = tiny_zimage()
    pipe = SimpleNamespace(transformer=t)
    torch.manual_seed(2)
    x2 = [torch.randn(16, 1, 8, 8), torch.randn(16, 1, 8, 8)]
    tv2 = torch.tensor([0.5, 0.5])
    pos2 = [torch.randn(5, 16), torch.randn(41, 16)]
    neg2 = [torch.randn(3, 16), torch.randn(40, 16)]  # padded 32 vs 64 → mask path
    with torch.no_grad():
        with nag_context(pipe, "zimage", neg2, scale=2.0, tau=2.5, alpha=0.25) as st:
            out = _call(t, x2, tv2, pos2)
        assert st.applied and all(torch.isfinite(o).all() for o in out)
        # CFG-doubled: the pipeline feeds [latents, latents] with
        # [prompt_embeds, negative_prompt_embeds].
        with nag_context(pipe, "zimage", neg2, scale=2.0, tau=2.5, alpha=0.25) as st:
            out4 = _call(t, x2 + x2, torch.tensor([0.5] * 4), pos2 + neg2)
        assert st.applied and all(torch.isfinite(o).all() for o in out4)
    assert not t._forward_pre_hooks


# ---------------------------------------------------------------------------
# capability wiring (Step 1 regression bar)
# ---------------------------------------------------------------------------

def test_nag_capability_declared_and_served():
    assert spec_for("zimage").capabilities.nag is True
    for base in ("krea2", "openmoss", "sana", "sdxl", "sd-2", "sd-1"):
        assert spec_for(base).capabilities.nag is False, base
    assert spec_to_public_dict(spec_for("zimage"))["capabilities"]["nag"] is True
    assert spec_to_public_dict(spec_for("sana"))["capabilities"]["nag"] is False


# ---------------------------------------------------------------------------
# activation truth table + batching (Step 2/5)
# ---------------------------------------------------------------------------

def _caps(nag: bool):
    return SimpleNamespace(nag=nag)


@pytest.mark.parametrize(
    "nag_cap,cfg,negative,nag_scale,want",
    [
        (True, 0.0, "furry", 3.0, True),     # turbo happy path
        (True, 1.0, "furry", 3.0, True),     # explicit CFG-1 edge of the window
        (True, 4.0, "furry", 3.0, False),    # real CFG run: no stacking
        (True, 0.0, "", 3.0, False),         # blank negative
        (True, 0.0, "   ", 3.0, False),      # whitespace-only negative
        (True, 0.0, "furry", 1.0, False),    # knob at off
        (False, 0.0, "furry", 3.0, False),   # base without the capability
    ],
)
def test_should_use_nag_truth_table(nag_cap, cfg, negative, nag_scale, want):
    params = make_params(cfg=cfg, negative_prompt=negative, nag_scale=nag_scale)
    assert _should_use_nag(_caps(nag_cap), params) is want


def test_nag_requested_is_params_only_half():
    """batcher.nag_requested is the capability-free half of the predicate —
    it must agree with the worker version whenever caps.nag is True."""
    params = make_params(cfg=0.0, negative_prompt="blue", nag_scale=2.0)
    assert nag_requested(params) is True
    assert _should_use_nag(_caps(True), params) is True
    assert _should_use_nag(_caps(False), params) is False


def _crit(**over):
    return get_critical_params(make_params(**over))


def test_critical_params_separate_active_nag_from_blank_negative():
    active = _crit(cfg=0.0, negative_prompt="blue", nag_scale=3.0)
    blank = _crit(cfg=0.0, negative_prompt="", nag_scale=3.0)
    assert active != blank
    assert active.nag_active is True and blank.nag_active is False


def test_critical_params_separate_different_nag_strengths():
    a = _crit(cfg=0.0, negative_prompt="blue", nag_scale=2.0)
    b = _crit(cfg=0.0, negative_prompt="blue", nag_scale=5.0)
    assert a != b, "items with different nag_scale must not share a batch"


def test_critical_params_ignore_inert_nag_values_for_inactive_items():
    """Blank-negative items still batch together even if a client sent them
    wildly different (unused) nag values."""
    a = _crit(cfg=7.5, negative_prompt="", nag_scale=1.5, nag_tau=3.0, nag_alpha=0.9)
    b = _crit(cfg=7.5, negative_prompt="", nag_scale=9.0, nag_tau=1.1, nag_alpha=0.1)
    assert a == b
    assert isinstance(a, CriticalParams)


def test_critical_params_keep_matching_active_items_together():
    a = _crit(cfg=0.0, negative_prompt="blue", nag_scale=3.0, nag_tau=2.5, nag_alpha=0.25)
    b = _crit(cfg=0.0, negative_prompt="(blue:0.5)", nag_scale=3.0, nag_tau=2.5, nag_alpha=0.25)
    assert a == b, "same NAG config, different prompt text — must share a batch"


def test_queue_row_without_nag_columns_uses_defaults():
    """A pre-migration DB row (NULL nag columns) restores with domain defaults."""
    from backend.queue.store import _row_to_domain

    row = SimpleNamespace(
        prompt="p", negative_prompt="", seed=1, width=64, height=64, steps=8,
        cfg=0.0, cfg_rescale_multiplier=0.0, sampler="euler_flowmatch_dynshift",
        model_key="k", board_id=None, prediction_type=None,
        null_conditioning=None,
        nag_scale=None, nag_tau=None, nag_alpha=None,
        lora_keys=None, lora_strengths=None,
        item_id=7, status="pending", output_image_name=None, error=None,
        priority_value=1, created_at=None,
    )
    item = _row_to_domain(row)
    assert item.params.nag_scale == 3.0
    assert item.params.nag_tau == 2.5
    assert item.params.nag_alpha == 0.25


@pytest.mark.asyncio
async def test_inline_migration_adds_nag_columns_to_legacy_tables():
    """Databases from before cx3 gain the three images columns and three
    queue_items columns with safe defaults, idempotently."""
    from sqlalchemy import inspect as sa_inspect, text as sa_text

    from backend.gallery.db import _apply_inline_migrations
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import StaticPool

    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as conn:
        await conn.execute(sa_text(
            "CREATE TABLE images (id INTEGER PRIMARY KEY, image_name VARCHAR)"
        ))
        await conn.execute(sa_text(
            "CREATE TABLE queue_items (id INTEGER PRIMARY KEY, item_id INTEGER)"
        ))
        await conn.run_sync(_apply_inline_migrations)
        img_cols = await conn.run_sync(
            lambda c: {col["name"] for col in sa_inspect(c).get_columns("images")}
        )
        qi_cols = await conn.run_sync(
            lambda c: {col["name"] for col in sa_inspect(c).get_columns("queue_items")}
        )
        # Idempotent second run.
        await conn.run_sync(_apply_inline_migrations)
        rows = (await conn.execute(sa_text(
            "SELECT nag_scale, nag_tau, nag_alpha FROM queue_items"
        ))).fetchall()
    assert {"nag_scale", "nag_tau", "nag_alpha"} <= img_cols
    assert {"nag_scale", "nag_tau", "nag_alpha"} <= qi_cols
    assert rows == []  # migration runs on an empty table — only schema matters
    await engine.dispose()
