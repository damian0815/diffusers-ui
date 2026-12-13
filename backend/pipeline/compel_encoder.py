"""
Compel-based prompt encoding for SD 1.x / 2.x, SDXL, SANA and Z-Image pipelines.

Compel (https://github.com/damian0815/compel) enables:
  - Weighted prompt syntax: (term:1.5), (term:0.8), (term--)
  - Prompts longer than 77 tokens via chunked encoding
    (requires truncate_long_prompts=False)
  - Blending / conjunction of multiple prompts

Usage (SD 1.x / 2.x):
    kwargs = build_prompt_embeds(pipeline, prompts, neg_prompts, is_sdxl=False)
    pipeline(**kwargs, width=..., ...)

Usage (SDXL):
    kwargs = build_prompt_embeds(pipeline, prompts, neg_prompts, is_sdxl=True)
    pipeline(**kwargs, width=..., ...)

Usage (SANA):
    kwargs = build_sana_prompt_embeds(pipeline, prompts, neg_prompts,
                                      use_trained_null=[...])  # per-item CFG null
    pipeline(**kwargs, width=..., ...)

Usage (Z-Image):
    kwargs = build_zimage_prompt_embeds(pipeline, prompts, neg_prompts)
    pipeline(**kwargs, width=..., ...)
"""
from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def build_prompt_embeds(
    pipeline,
    prompts: list[str],
    neg_prompts: list[str],
    *,
    is_sdxl: bool,
) -> dict:
    """
    Encode *prompts* and *neg_prompts* with the matching CompelFor* wrapper
    and return a kwargs dict ready to be unpacked into the diffusers pipeline.

    For SD 1.x / 2.x the dict contains:
        prompt_embeds, negative_prompt_embeds

    For SDXL the dict additionally contains:
        pooled_prompt_embeds, negative_pooled_prompt_embeds

    The *prompt* / *negative_prompt* string keys are intentionally absent so
    that diffusers uses the pre-computed embeddings path and does not re-encode.

    Both wrappers encode positives and negatives in a *single* Compel call.
    With truncate_long_prompts=False that call pads every conditioning to a
    common sequence length; encoding the two lists separately (the old SD1/SD2
    approach) lets their sequence lengths diverge when prompts have different
    lengths, which the pipeline cannot accept as a single batch.

    Args:
        pipeline:    a loaded diffusers pipeline with tokenizer(s) and
                     text_encoder(s) available.
        prompts:     positive prompt strings, one per batch item.
        neg_prompts: negative prompt strings, same length as *prompts*.
        is_sdxl:     True for SDXL (dual-encoder), False for SD 1.x / 2.x.

    Returns:
        dict of pipeline keyword arguments.
    """
    from compel import CompelForSD, CompelForSDXL

    wrapper_cls = CompelForSDXL if is_sdxl else CompelForSD
    conditioning = wrapper_cls(pipeline)(prompts, negative_prompt=neg_prompts)

    kwargs = {
        "prompt_embeds": conditioning.embeds,
        "negative_prompt_embeds": conditioning.negative_embeds,
    }
    if is_sdxl:
        kwargs["pooled_prompt_embeds"] = conditioning.pooled_embeds
        kwargs["negative_pooled_prompt_embeds"] = conditioning.negative_pooled_embeds
    return kwargs


def _trained_null_rows(
    neg_prompts: list[str],
    use_trained_null: "list[bool] | None",
) -> list[int]:
    """Batch rows whose negative should become the trained CFG null.

    A row qualifies when it is blank (nothing to honour) *and* its item asked
    for the trained null (diffusers-ui-gs7). ``use_trained_null=None`` means
    every item asked — the pre-switch behaviour.
    """
    flags = (
        use_trained_null
        if use_trained_null is not None
        else [True] * len(neg_prompts)
    )
    return [i for i, (n, wanted) in enumerate(zip(neg_prompts, flags))
            if wanted and not n.strip()]


def apply_sana_trained_null(
    kwargs: dict,
    y_null: "torch.Tensor | None",
    neg_prompts: list[str],
    use_trained_null: "list[bool] | None" = None,
) -> None:
    """Override blank-item negative rows with the model's trained CFG null.

    SANA's CFG-drop unconditional during training is the transformer's
    ``y_embedding`` buffer, not Gemma's encoding of ``""`` —
    ``CaptionEmbedder.token_drop`` swaps whole caption rows to
    ``y_embedding[:caption_len]`` and keeps the sample's own caption mask.
    This mirrors that: every batch item whose negative string is blank has its
    ``negative_prompt_embeds`` row replaced with the null sequence sliced (or,
    defensively, tiled) to the common sequence length, and its
    ``negative_prompt_attention_mask`` row replaced with the *positive* mask row
    so cross-attention reads the same y_embedding prefix the model was trained
    on. Items with a real (non-blank) negative prompt keep the Compel-encoded
    negative untouched.

    The per-generation null choice (diffusers-ui-gs7) is the third axis: an item
    that asked for the classic empty-string negative keeps the encoded ``""``
    row even when its negative is blank, so the swap is opt-out per row.

    Mutates *kwargs* in place; no-ops when *y_null* is ``None`` or no row is
    selected.

    Args:
        kwargs:      the dict produced by ``build_sana_prompt_embeds``.
        y_null:      [seq, caption_channels] tensor in text-encoder space
                     (pre caption_projection), as attached by the loader.
        neg_prompts: negative prompt strings, one per batch item.
        use_trained_null: per-item flags (same length as *neg_prompts*) saying
                     whether that item asked for the trained null; ``None``
                     means "every item did" (the pre-switch behaviour).
    """
    if y_null is None:
        return
    rows = _trained_null_rows(neg_prompts, use_trained_null)
    if not rows:
        return

    prompt_embeds = kwargs["prompt_embeds"]
    seq_len = prompt_embeds.shape[1]

    y = y_null.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)
    if y.shape[0] < seq_len:  # longer than the trained null grid: tile it
        reps = -(-seq_len // y.shape[0])
        y = y.repeat(reps, 1)
    y_seq = y[:seq_len]

    idx = torch.as_tensor(rows, device=prompt_embeds.device)
    kwargs["negative_prompt_embeds"][idx] = y_seq.unsqueeze(0)
    kwargs["negative_prompt_attention_mask"][idx] = \
        kwargs["prompt_attention_mask"][idx]


def build_sana_prompt_embeds_native(
    pipeline,
    prompts: list[str],
    neg_prompts: list[str],
    use_trained_null: "list[bool] | None" = None,
    *,
    guidance_scale: float = 0.0,
    complex_human_instruction: "list[str] | None" = None,
    max_sequence_length: int = 300,
    clean_caption: bool = False,
) -> dict:
    """Encode with the pipeline's OWN text-encoder path, then apply the trained null.

    The trained null is a property of the *conditioning tensors*, not of Compel: it
    can only be injected where we hold ``negative_prompt_embeds`` ourselves. So a
    model with Compel switched off still gets it — we just reproduce exactly what
    ``SanaPipeline.__call__`` would have computed by calling its public
    ``encode_prompt`` with the same arguments, override the blank rows, and hand the
    result back (``__call__`` skips its own encoding when embeds are supplied).

    Same prompt semantics as the raw-string path: no weighted syntax, no Compel
    long-prompt chunking.

    Args:
        pipeline:    a loaded ``SanaPipeline`` (or ``SanaPAGPipeline``).
        prompts:     positive prompt strings, one per batch item.
        neg_prompts: negative prompt strings, same length as *prompts*.
        use_trained_null: per-item CFG-null choice (diffusers-ui-gs7).
        guidance_scale:   the run's CFG; at <=1 the pipeline has no uncond branch,
                     so no negative embeddings are produced or overridden.
        complex_human_instruction / max_sequence_length / clean_caption: must mirror
                     what the worker passes to ``__call__`` (diffusers' own defaults,
                     with ``complex_human_instruction=None`` per ``_CALL_EXTRAS``).

    Returns:
        dict of pipeline keyword arguments.
    """
    do_cfg = guidance_scale > 1.0
    (prompt_embeds, prompt_attention_mask,
     negative_prompt_embeds, negative_prompt_attention_mask) = pipeline.encode_prompt(
        prompts,
        do_cfg,
        negative_prompt=neg_prompts,
        num_images_per_prompt=1,
        device=pipeline._execution_device,
        clean_caption=clean_caption,
        max_sequence_length=max_sequence_length,
        complex_human_instruction=complex_human_instruction,
    )

    kwargs = {
        "prompt": None,
        "negative_prompt": None,
        "prompt_embeds": prompt_embeds,
        "prompt_attention_mask": prompt_attention_mask,
        "negative_prompt_embeds": negative_prompt_embeds,
        "negative_prompt_attention_mask": negative_prompt_attention_mask,
    }
    if do_cfg:
        y_null = getattr(pipeline, "_sana_null_embed", None)
        apply_sana_trained_null(kwargs, y_null, neg_prompts, use_trained_null)
        if y_null is None and _trained_null_rows(neg_prompts, use_trained_null):
            logger.warning(
                "SANA trained CFG null requested but no y_embedding sidecar is attached to "
                "this model (see settings.sana_null_embeds_dir) — blank negatives use the "
                "encoded empty string instead."
            )
    return kwargs


def build_sana_prompt_embeds(
    pipeline,
    prompts: list[str],
    neg_prompts: list[str],
    use_trained_null: "list[bool] | None" = None,
) -> dict:
    """
    Encode *prompts* and *neg_prompts* for a SANA pipeline using
    ``CompelForSana`` (which supports Gemma, SANA's text encoder).

    ``CompelForSana`` returns a ``LabelledConditioning`` whose
    ``attention_mask`` / ``negative_attention_mask`` map to the SanaPipeline
    kwargs *prompt_attention_mask* / *negative_prompt_attention_mask* (note
    the ``prompt_`` prefix).

    ``prompt`` / ``negative_prompt`` are forwarded as ``None`` so the
    pre-computed embeddings path is used: ``SanaPAGPipeline.__call__`` defaults
    ``negative_prompt`` to ``""`` (not ``None``) and would otherwise trip its
    "cannot forward both negative_prompt and negative_prompt_embeds" guard.

    Args:
        pipeline:    a loaded ``SanaPipeline`` (or ``SanaPAGPipeline``).
        prompts:     positive prompt strings, one per batch item.
        neg_prompts: negative prompt strings, same length as *prompts*.
        use_trained_null: per-item CFG-null choice (diffusers-ui-gs7) — True for
                     items that asked for the trained ``y_embedding`` instead of
                     the encoded empty string; ``None`` = all items did.

    Returns:
        dict of pipeline keyword arguments.
    """
    from compel import CompelForSana

    cond = CompelForSana(pipeline)(prompts, negative_prompt=neg_prompts)
    kwargs = {
        "prompt": None,
        "negative_prompt": None,
        "prompt_embeds": cond.embeds,
        "negative_prompt_embeds": cond.negative_embeds,
        "prompt_attention_mask": cond.attention_mask,
        "negative_prompt_attention_mask": cond.negative_attention_mask,
    }
    # If a trained CFG null (y_embedding) was recovered for this model, use it
    # for blank-negative items instead of the encoded "" string (diffusers-ui-vus),
    # limited to the rows whose item actually asked for it (diffusers-ui-gs7).
    y_null = getattr(pipeline, "_sana_null_embed", None)
    apply_sana_trained_null(kwargs, y_null, neg_prompts, use_trained_null)
    if y_null is None and _trained_null_rows(neg_prompts, use_trained_null):
        # The switch can only be honoured when a sidecar was recovered for this
        # exact model — say so rather than silently returning "" negatives.
        logger.warning(
            "SANA trained CFG null requested but no y_embedding sidecar is attached to this "
            "model (see settings.sana_null_embeds_dir) — blank negatives use the encoded "
            "empty string instead."
        )
    return kwargs


def build_zimage_prompt_embeds(
    pipeline,
    prompts: list[str],
    neg_prompts: list[str],
) -> dict:
    """
    Encode *prompts* and *neg_prompts* for a Z-Image pipeline using
    ``CompelForZImage`` (compel >= 2.7 — Qwen3 text encoder; diffusers-ui-xt4).

    Unlike the CLIP/Gemma builders, ``ZImagePipeline`` consumes a **list of
    unpadded per-row embedding tensors** and no attention masks: its own
    ``_encode_prompt`` trims pad rows before returning. ``CompelForZImage``
    reproduces that path exactly — Qwen3 chat template (``enable_thinking=True``,
    the pipeline's hard-coded value), penultimate non-normalized hidden states,
    truncation at ``max_sequence_length=512`` (the pipeline default; long prompts
    are TRUNCATED here, not chunked — same semantics as the raw-string path) —
    and wraps the PARSED branches so template control tokens stay unweighted
    while ``(term:1.5)``/``++`` syntax and ``.blend()``/``.and()`` keep working.

    ``prompt`` / ``negative_prompt`` are forwarded as ``None`` so the pipeline
    skips its internal encoding (its guard at ``prompt_embeds is not None and
    prompt is None`` reads exactly these keys).

    Args:
        pipeline:    a loaded ``ZImagePipeline``.
        prompts:     positive prompt strings, one per batch item.
        neg_prompts: negative prompt strings, same length as *prompts*.

    Returns:
        dict of pipeline keyword arguments.
    """
    from compel import CompelForZImage

    cond = CompelForZImage(pipeline)(prompts, negative_prompt=neg_prompts)
    return {
        "prompt": None,
        "negative_prompt": None,
        "prompt_embeds": cond.embeds,
        "negative_prompt_embeds": cond.negative_embeds,
    }
