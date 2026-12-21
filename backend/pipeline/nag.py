"""Normalized Attention Guidance (NAG) — diffusers-ui-cx3.

Implements Chen et al., "Normalized Attention Guidance: Universal Negative
Guidance for Diffusion Models": negative prompting for CFG-free runs
(guidance-distilled models like Z-Image-Turbo run at cfg=0 where the pipeline
never sees a negative conditioning) by extrapolating inside the transformer's
per-layer attention features instead of the output-velocity space:

    1. extrapolate   Z̃ = Z_pos + (scale - 1) · (Z_pos - Z_neg)
    2. L1 ratio      R  = ‖Z̃‖₁ / (‖Z_pos‖₁ + eps)     (per token, feature dim)
    3. clamp         Ẑ  = Z̃ · (clamp(R, max=tau) / (R + eps))
    4. blend         Z  = alpha · Ẑ + (1 - alpha) · Z_pos

The norm bound (3) keeps the guided features close to the unguided manifold,
so NAG runs across *all* denoising steps without collapsing a distilled turbo
trajectory.  alpha <= 0 or scale <= 1 make the whole operation an exact no-op.

## Hook design (Z-Image, the only base declaring ``capabilities.nag`` today)

``ZImageTransformer2DModel`` is a single-stream DiT: each main block runs one
self-attention over the unified sequence ``[image_tokens, positive_text_tokens]``
(diffusers' ``transformer_z_image.py`` builds it in ``patchify_and_embed`` /
``_build_unified_sequence``, basic mode).  To obtain Z_pos *and* Z_neg without
corrupting the positive stream this module:

* precomputes the negative text conditioning ONCE per generation by running the
  model's own ``cap_embedder`` + ``context_refiner`` on the negative prompt
  embeddings (exactly the preparation the transformer applies to positive
  captions before the main layers), and
* temporarily replaces each main block's bound ``forward`` with a wrapper that
  (a) reproduces the original block math, so the positive pass — the pipeline's
  own ``ZSingleStreamAttnProcessor`` — runs untouched, and (b) adds one extra
  attention computation for *image queries* attending to
  ``[image_tokens, negative_text_tokens]``, applies ``apply_nag`` to the image
  slice of the attention output, and leaves the text-token slice alone.

The negative text rows are norm- and adaLN-modulated identically to the
positive stream (``attention_norm1(x) * scale_msa``), and carry their own RoPE
coordinates starting where positive captions start, so from the image tokens'
point of view the negative branch is the same kind of conditioning the model
was trained on.  When CFG is active (0 < cfg ≤ 1, the activation window is
cfg ≤ 1.0) the pipeline doubles the transformer batch with positive rows first;
only the positive half is guided — the uncond half already answers to the
negative prompt.

Layers: all main blocks (``transformer.n_layers``). The official
ChenDarYen/Normalized-Attention-Guidance and ComfyUI-NAG reference work also
guides the full stack by default.

Everything installed by ``nag_context`` is removed in a ``finally`` block, so a
``GenerationCancelled``, an OOM, or any other raise leaves the resident
pipeline byte-for-byte in its pre-call state (the next plain run must not
silently keep paying NAG overhead).
"""
from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Callable, Iterator

import torch

# Re-match the transformer's own sequence padding constant instead of importing
# the (heavy) module — tests/unit/test_nag.py asserts the value never drifts.
_SEQ_MULTI_OF = 32
# Z-Image basic-mode patch sizes (ZImageTransformer2DModel defaults, which the
# pipeline never overrides).
_DEFAULT_PATCH = 2
_DEFAULT_F_PATCH = 1

logger = logging.getLogger(__name__)

# Bases whose attention layout this module knows how to hook. Krea 2 can opt in
# later once an equivalent processor wrapper exists (the capability row already
# stays False there).
_SUPPORTED_BASES = ("zimage",)


def apply_nag(
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    *,
    scale: float,
    tau: float,
    alpha: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Guided attention features from the positive/negative pair.

    Operates per token along the LAST (feature) dimension; shape, device and
    dtype of *z_pos* are preserved. The norm division runs in float32 — bf16
    L1 sums over thousands of features underflow to 0 and the ratio then
    produces NaNs. Short-circuits to *z_pos* (exact no-op) when scale <= 1.0
    or alpha <= 0.0.
    """
    if scale <= 1.0 or alpha <= 0.0:
        return z_pos

    orig_dtype = z_pos.dtype
    zp = z_pos.to(torch.float32)
    zn = z_neg.to(torch.float32)

    # 1. Extrapolate away from the negative-conditioned features.
    z_tilde = zp + (scale - 1.0) * (zp - zn)

    # 2/3. Bound the drift: rescale every token whose extrapolated L1 norm
    # exceeded tau back down to exactly tau (tokens below tau untouched).
    norm_pos = zp.abs().sum(dim=-1, keepdim=True)
    ratio = z_tilde.abs().sum(dim=-1, keepdim=True) / (norm_pos + eps)
    z_hat = z_tilde * (ratio.clamp(max=tau) / (ratio + eps))

    # 4. Blend back toward the unguided output — the "refine" step.
    guided = alpha * z_hat + (1.0 - alpha) * zp
    return guided.to(orig_dtype)


# ---------------------------------------------------------------------------
# Hook state + plumbing
# ---------------------------------------------------------------------------

def _apply_rotary_emb(x_in: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Complex RoPE exactly as ZSingleStreamAttnProcessor applies it (kept in
    sync with diffusers' transformer_z_image.py — the model's own
    ``rope_embedder`` output format)."""
    with torch.amp.autocast("cuda", enabled=False):
        x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.unsqueeze(2)
        x_out = torch.view_as_real(x * freqs_cis).flatten(3)
        return x_out.type_as(x_in)


@dataclass
class _NagState:
    """Per-generation NAG configuration shared by the transformer pre-hook
    and every wrapped block forward."""

    scale: float
    tau: float
    alpha: float
    transformer: object
    negative_prompt_embeds: list[torch.Tensor]
    # Filled lazily on the first transformer call (see _pre_hook): refined
    # negative text rows [B, L_neg, dim], their complex freqs, per-row valid
    # lengths. Kept as None until the model is actually run so a pipeline that
    # never reaches the transformer (e.g. an early error, or a test double) does
    # no GPU work and does not need a real transformer.
    neg_h: torch.Tensor | None = None
    neg_freqs: torch.Tensor | None = None
    neg_seqlens: list[int] | None = None
    # Filled by the pre-hook at every transformer call; None disables NAG for
    # that call (an unexpected sequence layout).
    x_len: int | None = None
    kv_mask: torch.Tensor | None = None   # [B, 1, 1, x_len + L_neg] bool
    applied: bool = False

    @property
    def neg_rows(self) -> int:
        return len(self.negative_prompt_embeds)

    def refine_once(self) -> None:
        """Prepare the negative text conditioning on first use (idempotent).
        Runs the transformer's own cap_embedder + context_refiner — real GPU
        work, so it happens lazily inside the first denoising step rather than
        at context entry."""
        if self.neg_h is None:
            self.neg_h, self.neg_freqs, self.neg_seqlens = _refine_negative_caps(
                self.transformer, self.negative_prompt_embeds
            )

    def begin_forward(self, x: object, patch_size: int, f_patch_size: int) -> None:
        """Measure the image-token slice from the latent list the transformer
        is about to patchify. Any layout this module cannot reason about
        leaves x_len None → every block falls back to its original forward."""
        self.x_len = None
        self.kv_mask = None
        if self.neg_h is None:  # refine_once() must run first
            return
        if not isinstance(x, (list, tuple)) or not x:
            return  # a pre-patchified tensor or omni-mode nesting: not ours
        if isinstance(x[0], (list, tuple)):
            return  # omni mode — different sequence layout, no negative-row mapping
        bsz = len(x)
        if bsz != self.neg_rows and bsz != 2 * self.neg_rows:
            return  # batch neither matches the negative rows (+CFG double): bail
        try:
            lengths: list[int] = []
            for latent in x:
                _, f, h, w = latent.shape
                lengths.append((f // f_patch_size) * (h // patch_size) * (w // patch_size))
        except (AttributeError, ValueError):
            return
        x_lens = [n + (-n) % _SEQ_MULTI_OF for n in lengths]
        if len(set(x_lens)) != 1:
            return  # ragged image grids would break the shared [:, :x_len] slice
        self.x_len = x_lens[0]
        # Keys/values are [image tokens, neg text tokens]; every image column
        # is valid (basic mode attends its internal pads too, as the positive
        # pass does). Only per-row text padding must be masked.
        assert self.neg_seqlens is not None
        if len(set(self.neg_seqlens)) == 1:
            self.kv_mask = None
        else:
            max_neg = self.neg_h.shape[1]
            valid = torch.zeros(self.neg_rows, max_neg,
                                dtype=torch.bool, device=self.neg_h.device)
            for i, n in enumerate(self.neg_seqlens):
                valid[i, :n] = True
            lead = torch.ones(self.neg_rows, self.x_len, dtype=torch.bool,
                              device=self.neg_h.device)
            self.kv_mask = torch.cat([lead, valid], dim=1)[:, None, None, :]

    def usable(self, n_rows: int, seq_len: int) -> bool:
        """True when the current layer input matches what begin_forward
        measured (still valid inside the main-block stack)."""
        return (
            self.x_len is not None
            and self.neg_h is not None
            and self.x_len < seq_len
            and n_rows in (self.neg_rows, 2 * self.neg_rows)
        )


def _refine_negative_caps(
    transformer, negative_prompt_embeds: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Prepare negative caption embeddings exactly the way the transformer
    prepares positive captions: per-row pad-to-SEQ_MULTI_OF (repeating the last
    row), cap_embedder, cap_pad_token replacement + RoPE + batch padding via
    ``_prepare_sequence``, then the ``context_refiner`` blocks.

    Returns (refined [B, L_neg, dim], complex freqs [B, L_neg, head_dim/2],
    per-row valid lengths).
    """
    device = transformer.cap_pad_token.device
    feats: list[torch.Tensor] = []
    pos_ids: list[torch.Tensor] = []
    pad_masks: list[torch.Tensor] = []
    for emb in negative_prompt_embeds:
        emb = emb.to(device=device)
        length = int(emb.shape[0])
        padded, ids, mask, _, _ = transformer._pad_with_ids(
            emb, (length + (-length) % _SEQ_MULTI_OF, 1, 1), (1, 0, 0), device
        )
        feats.append(padded)
        pos_ids.append(ids)
        pad_masks.append(mask)

    seqlens = [int(f.shape[0]) for f in feats]
    with torch.no_grad():
        embedded = transformer.cap_embedder(torch.cat(feats, dim=0))
        h, freqs, attn_mask, item_seqlens, _ = transformer._prepare_sequence(
            list(embedded.split(seqlens, dim=0)), pos_ids, pad_masks,
            transformer.cap_pad_token, None, device,
        )
        for layer in transformer.context_refiner:
            h = layer(h, attn_mask, freqs)
    return h, freqs, [int(n) for n in item_seqlens]


def _project_heads(attn, module: Callable[[torch.Tensor], torch.Tensor],
                   features: torch.Tensor):
    """``to_*`` projection → per-head view — mirroring the unflatten order
    inside ZSingleStreamAttnProcessor (QK norms are applied by the caller at
    the same point the stock processor applies them)."""
    return module(features).unflatten(-1, (attn.heads, -1))


def _make_nag_block_forward(
    block, orig_forward: Callable, state: _NagState,
    attention_backend, parallel_config,
) -> Callable:
    """Replacement bound forward for one main Z-Image block. Falls back to the
    untouched original for any call the hook state cannot describe."""

    def nagged_forward(
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        freqs_cis: torch.Tensor,
        adaln_input: torch.Tensor | None = None,
        noise_mask: torch.Tensor | None = None,
        adaln_noisy: torch.Tensor | None = None,
        adaln_clean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noise_mask is not None or adaln_input is None or not state.usable(x.shape[0], x.shape[1]):
            return orig_forward(
                x, attn_mask, freqs_cis, adaln_input,
                noise_mask, adaln_noisy, adaln_clean,
            )
        state.applied = True

        # ── original block math (modulation=True branch of ZImageTransformerBlock) ──
        mod = block.adaLN_modulation(adaln_input)
        scale_msa, gate_msa, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(4, dim=2)
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

        normed = block.attention_norm1(x) * scale_msa
        attn_out = block.attention(normed, attention_mask=attn_mask, freqs_cis=freqs_cis)

        # ── negative-conditioned attention pass over [image, negative text] ──
        x_len = state.x_len
        neg_rows = state.neg_rows
        attn = block.attention
        heads = attn.heads

        img = normed[:neg_rows, :x_len]
        query = _project_heads(attn, attn.to_q, img)
        key = _project_heads(attn, attn.to_k, img)
        value = _project_heads(attn, attn.to_v, img)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        freqs_img = freqs_cis[:neg_rows, :x_len]
        query = _apply_rotary_emb(query, freqs_img)
        key = _apply_rotary_emb(key, freqs_img)

        # Negative text: same input transform as positive text (norm1 + adaLN
        # gain), its own RoPE coordinates.
        neg_in = state.neg_h[:neg_rows]
        neg_normed = block.attention_norm1(neg_in) * scale_msa[:neg_rows]
        k_cap = _project_heads(attn, attn.to_k, neg_normed)
        v_cap = _project_heads(attn, attn.to_v, neg_normed)
        if attn.norm_k is not None:
            k_cap = attn.norm_k(k_cap)
        k_cap = _apply_rotary_emb(k_cap, state.neg_freqs[:neg_rows])

        from diffusers.models.attention_dispatch import dispatch_attention_fn

        z_neg = dispatch_attention_fn(
            query,
            torch.cat([key, k_cap], dim=1),
            torch.cat([value, v_cap], dim=1),
            attn_mask=state.kv_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=attention_backend,
            parallel_config=parallel_config,
        ).flatten(2, 3)
        z_neg = z_neg.to(query.dtype)
        z_neg = attn.to_out[0](z_neg)
        if len(attn.to_out) > 1:  # dropout (no-op in eval)
            z_neg = attn.to_out[1](z_neg)

        attn_out[:neg_rows, :x_len] = apply_nag(
            attn_out[:neg_rows, :x_len], z_neg,
            scale=state.scale, tau=state.tau, alpha=state.alpha,
        )

        x = x + gate_msa * block.attention_norm2(attn_out)
        x = x + gate_mlp * block.ffn_norm2(block.feed_forward(block.ffn_norm1(x) * scale_mlp))
        return x

    return nagged_forward


@contextlib.contextmanager
def nag_context(
    pipeline,
    base: str,
    negative_prompt_embeds: list[torch.Tensor],
    *,
    scale: float,
    tau: float,
    alpha: float,
) -> Iterator[_NagState | None]:
    """Install NAG on ``pipeline.transformer`` for the duration of the block.

    Yields the hook ``_NagState`` — ``state.applied`` reports whether any
    transformer call actually ran through the guided path, which the worker
    records into the gallery metadata (a render NAG could not hook must not
    claim it used NAG). Raises for bases without a hook implementation; a
    pipeline whose transformer does not look like the expected Z-Image model,
    or empty ``negative_prompt_embeds``, degrades to an inert no-op context.
    """
    if base not in _SUPPORTED_BASES:
        raise ValueError(f"NAG has no attention hook for base {base!r}")
    if not negative_prompt_embeds or scale <= 1.0 or alpha <= 0.0:
        yield None
        return

    transformer = getattr(pipeline, "transformer", None)
    if not all(
        hasattr(transformer, attr)
        for attr in ("layers", "context_refiner", "cap_embedder", "cap_pad_token",
                     "_pad_with_ids", "_prepare_sequence")
    ):
        raise RuntimeError(
            "NAG expects a ZImageTransformer2DModel-like transformer "
            "(layers / context_refiner / cap_embedder); got "
            f"{type(transformer).__name__}"
        )

    state = _NagState(
        scale=scale, tau=tau, alpha=alpha, transformer=transformer,
        negative_prompt_embeds=list(negative_prompt_embeds),
    )

    def _pre_hook(model, args, kwargs):
        # Prepare the negative text conditioning once, on the first real
        # forward — a refine failure surfaces as a generation error here, with
        # the hooks already installed but harmless (contextlib finally removes
        # them). begin_forward then measures the sequence layout.
        x = args[0] if args else kwargs.get("x")
        try:
            state.refine_once()
        except Exception:
            logger.exception("NAG negative conditioning preparation failed")
            raise
        state.begin_forward(
            x,
            int(kwargs.get("patch_size", _DEFAULT_PATCH)),
            int(kwargs.get("f_patch_size", _DEFAULT_F_PATCH)),
        )

    hook_handle = transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    patched: list[object] = []
    try:
        for block in transformer.layers:
            processor = block.attention.processor
            if getattr(block, "_nag_installed_marker", None) is not None:
                # Nested nag_context on the same resident pipeline: outer wins,
                # this inner context stays inert rather than double-wrapping.
                continue
            block.forward = _make_nag_block_forward(
                block, block.forward, state,
                getattr(processor, "_attention_backend", None),
                getattr(processor, "_parallel_config", None),
            )
            block._nag_installed_marker = state
            patched.append(block)
        yield state
    finally:
        hook_handle.remove()
        for block in patched:
            # Remove the instance attributes so the class methods govern again.
            block.__dict__.pop("forward", None)
            block.__dict__.pop("_nag_installed_marker", None)
