"""Unit tests for backend/pipeline/batcher.py"""
import pytest
from backend.pipeline.batcher import group_into_batches, get_critical_params
from backend.domain import QueueItem, make_params


def make_item(**overrides):
    return QueueItem(params=make_params(**overrides))


def test_empty_input():
    assert group_into_batches([]) == []


def test_same_critical_params_grouped_together():
    a, b = make_item(), make_item()
    groups = group_into_batches([a, b])
    assert len(groups) == 1
    assert len(groups[0]) == 2


def test_different_sizes_separate_groups():
    a = make_item(width=512)
    b = make_item(width=768)
    groups = group_into_batches([a, b])
    assert len(groups) == 2


def test_different_model_keys_separate_groups():
    a = make_item(model_key="model_a")
    b = make_item(model_key="model_b")
    groups = group_into_batches([a, b])
    assert len(groups) == 2


def test_different_samplers_separate_groups():
    a = make_item(sampler="euler_a")
    b = make_item(sampler="ddim")
    groups = group_into_batches([a, b])
    assert len(groups) == 2


def test_preserves_order_within_group():
    items = [make_item() for _ in range(5)]
    groups = group_into_batches(items)
    assert groups[0] == items


def test_three_different_models_three_groups():
    a = make_item(model_key="m1")
    b = make_item(model_key="m2")
    c = make_item(model_key="m1")
    groups = group_into_batches([a, b, c])
    assert len(groups) == 2
    # m1 group should contain both a and c
    m1_group = next(g for g in groups if g[0].params.model_key == "m1")
    assert len(m1_group) == 2
    assert m1_group[0].item_id == a.item_id
    assert m1_group[1].item_id == c.item_id


def test_different_priority_ranks_never_share_a_batch():
    """A batch never mixes priority levels — same params, different rank."""
    a = QueueItem(params=make_params(), priority_value=1)
    b = QueueItem(params=make_params(), priority_value=2)
    c = QueueItem(params=make_params(), priority_value=1)
    groups = group_into_batches([a, b, c])
    assert [g[0].priority_value for g in groups] == [1, 2]
    assert {i.item_id for i in groups[0]} == {a.item_id, c.item_id}
    assert groups[1] == [b]


def test_get_critical_params_extracts_correctly():
    params = make_params(width=768, steps=30, cfg=9.0, model_key="xyz")
    cp = get_critical_params(params)
    assert cp.width == 768
    assert cp.steps == 30
    assert cp.cfg == 9.0
    assert cp.model_key == "xyz"


def test_different_lora_strengths_separate_groups():
    """Items with the same LoRA files but different strengths must never batch."""
    a = make_item(lora_keys=["a.safetensors", "b.safetensors"], lora_strengths=[1.0, 0.5])
    b = make_item(lora_keys=["a.safetensors", "b.safetensors"], lora_strengths=[0.0, 1.0])
    groups = group_into_batches([a, b])
    assert len(groups) == 2


def test_same_loras_reordered_grouped_together():
    """Order-only differences in lora_keys/lora_strengths still share a batch."""
    a = make_item(lora_keys=["a.safetensors", "b.safetensors"], lora_strengths=[0.4, 0.8])
    b = make_item(lora_keys=["b.safetensors", "a.safetensors"], lora_strengths=[0.8, 0.4])
    groups = group_into_batches([a, b])
    assert len(groups) == 1
    assert len(groups[0]) == 2


def test_missing_lora_strengths_default_to_one():
    a = make_item(lora_keys=["a.safetensors"], lora_strengths=[])
    b = make_item(lora_keys=["a.safetensors"], lora_strengths=[1.0])
    assert get_critical_params(a.params) == get_critical_params(b.params)


# ── img2img / reference grouping (diffusers-ui-2xi.2) ─────────────────────

def test_different_init_images_separate_groups():
    """ONE shared image= reaches the pipeline call, so items with different
    sources must never batch together."""
    a = make_item(init_image="one.png")
    b = make_item(init_image="two.png")
    groups = group_into_batches([a, b])
    assert len(groups) == 2


def test_same_source_different_strength_separate_groups():
    a = make_item(init_image="one.png", strength=0.4)
    b = make_item(init_image="one.png", strength=0.9)
    assert len(group_into_batches([a, b])) == 2


def test_strength_is_inert_without_a_source_image():
    """Text-to-image items differ only in an unused strength → one batch
    (inactive differences never split, the NAG sentinel rule)."""
    a = make_item(strength=0.4)
    b = make_item(strength=0.9)
    groups = group_into_batches([a, b])
    assert len(groups) == 1
    assert len(groups[0]) == 2


# ── multi-reference grouping (diffusers-ui-2xi.5) ─────────────────────────

def test_different_reference_images_separate_groups():
    a = make_item(init_image="o.png", reference_images=["x.png"])
    b = make_item(init_image="o.png", reference_images=["y.png"])
    assert len(group_into_batches([a, b])) == 2


def test_reference_order_matters_for_grouping():
    """Klein concatenates references along the sequence — the ORDER is part of
    the conditioning, so reordered sets never share a call."""
    a = make_item(init_image="o.png", reference_images=["x.png", "y.png"])
    b = make_item(init_image="o.png", reference_images=["y.png", "x.png"])
    assert len(group_into_batches([a, b])) == 2


def test_references_inert_without_primary_group_together():
    a = make_item(reference_images=["x.png"])   # no init_image → inert
    b = make_item()
    assert len(group_into_batches([a, b])) == 1


