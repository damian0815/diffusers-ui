from __future__ import annotations

from typing import Callable, Sequence, Union

from backend.domain import GenerationParams, QueueItem, CriticalParams


def normalize_lora_pairs(
    lora_keys: Sequence[str],
    lora_strengths: Sequence[float],
) -> tuple[tuple[str, float], ...]:
    """Return canonical sorted ``(filename, float(strength))`` pairs.

    Pads missing strengths with ``1.0``, deduplicates repeated keys (first
    entry wins), and sorts by filename so order-only differences still batch
    together while any strength difference splits the batch.
    """
    seen: dict[str, float] = {}
    for i, key in enumerate(lora_keys):
        if key not in seen:
            strength = float(lora_strengths[i]) if i < len(lora_strengths) else 1.0
            seen[key] = strength
    return tuple(sorted(seen.items()))


def nag_requested(params: GenerationParams) -> bool:
    """The params half of NAG activation (diffusers-ui-cx3), without the
    capability check: a CFG-free run that asks for real negative guidance.
    The base must additionally declare ``capabilities.nag`` for it to actually
    run — see ``worker._should_use_nag``. Keep the two halves in ONE place:
    batch grouping (below) and the worker both read this."""
    return (
        params.cfg <= 1.0
        and params.nag_scale > 1.0
        and bool((params.negative_prompt or "").strip())
    )


def get_critical_params(params: GenerationParams) -> CriticalParams:
    """
    Extract the params that must match for two items to be batched together.
    Items with different critical params require separate pipeline calls.
    """
    active = nag_requested(params)
    lora_pairs = normalize_lora_pairs(params.lora_keys, params.lora_strengths)
    return CriticalParams(
        width=params.width,
        height=params.height,
        steps=params.steps,
        cfg=params.cfg,
        cfg_rescale_multiplier=params.cfg_rescale_multiplier,
        sampler=params.sampler,
        model_key=params.model_key,
        # One init image / one strength per pipeline call (the worker hands the
        # batch a SINGLE shared image= — bases read it as one reference or edit
        # source for the whole call, diffusers-ui-2xi.2), so both must match.
        # Without an init image strength is inert: normalise it to the default
        # so inert differences never split a text-to-image batch (same rule as
        # the inactive NAG values below).
        init_image=params.init_image,
        strength=params.strength if params.init_image else 0.75,
        # Extra references (diffusers-ui-2xi.5) are ORDER-sensitive conditioning
        # for the one shared pipeline call; inert without a source image, so
        # group on () there (the strength normalisation rule again).
        reference_images=(
            tuple(params.reference_images) if params.init_image else ()),
        lora_keys=tuple(k for k, _ in lora_pairs),
        lora_strengths=tuple(s for _, s in lora_pairs),
        # NAG state (diffusers-ui-cx3): one attention-processor config per
        # pipeline call. Inactive items group with the fixed sentinel values so
        # an inert difference never splits a batch, while active items split on
        # every real NAG hyper-parameter (and never group with inactive ones).
        nag_active=active,
        nag_scale=params.nag_scale if active else 1.0,
        nag_tau=params.nag_tau if active else 2.5,
        nag_alpha=params.nag_alpha if active else 0.25,
        num_frames=params.num_frames,
        fps=params.fps,
    )


def group_into_batches(
    items: list[QueueItem],
    max_size: Union[int, Callable[[CriticalParams], int]] = 0,
) -> list[list[QueueItem]]:
    """
    Group items by critical params *and priority rank*, preserving queue order
    within each group.  Returns a list of groups; each group can be sent to
    the pipeline as one batch.  Chunking by rank guarantees a batch never
    mixes priority levels.

    Args:
        items:    flat list of pending QueueItems from the queue.
        max_size: if an int > 0, split any group that exceeds this size into
                  chunks of at most *max_size* items.
                  If callable, it is called with the group's CriticalParams and
                  should return the maximum batch size for that group (0 =
                  unlimited).  This allows per-resolution limits derived from
                  empirical memory measurements.

    Example:
        [A(512x512, rank 1), B(768x768, rank 1), C(512x512, rank 2)] →
        [[A], [B], [C]]    (A and C share params but not rank)
    """
    seen: dict[tuple[CriticalParams, int], list[QueueItem]] = {}
    for item in items:
        key = (get_critical_params(item.params), item.priority_value)
        seen.setdefault(key, []).append(item)

    result: list[list[QueueItem]] = []
    for (crit, _rank), group in seen.items():
        limit: int = max_size(crit) if callable(max_size) else max_size
        if limit > 0 and len(group) > limit:
            for i in range(0, len(group), limit):
                result.append(group[i : i + limit])
        else:
            result.append(group)

    return result
