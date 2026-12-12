"""Unit tests for the BSF layer hook adapters (diffusers-ui-fmq.2).

CPU-only: a fake SANA-shaped transformer stands in for a real pipeline,
covering tensor and tuple block outputs under CFG (2*B) and non-CFG (B)
batch shapes.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from backend.bsf.hooks import SanaHookAdapter, hook_adapter_for_base


class FakeBlock(nn.Module):
    """Identity-ish block: adds a fixed offset so capture equality is exact,
    and returns a tensor or a (tensor, other) tuple like real variants do."""

    def __init__(self, return_tuple: bool = False, offset: float = 0.25):
        super().__init__()
        self.return_tuple = return_tuple
        self.offset = offset
        self.call_count = 0

    def forward(self, hidden_states, *args, **kwargs):
        self.call_count += 1
        out = hidden_states + self.offset
        return (out, "extra") if self.return_tuple else out


class FakeConfig:
    def __init__(self, patch_size: int):
        self.patch_size = patch_size


class FakeTransformer(nn.Module):
    def __init__(self, num_blocks: int, return_tuple: bool = False, patch_size: int = 1):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(
            [FakeBlock(return_tuple=return_tuple, offset=0.1 * (i + 1)) for i in range(num_blocks)]
        )
        self.config = FakeConfig(patch_size)


class FakePipeline:
    def __init__(self, transformer):
        self.transformer = transformer


@pytest.fixture()
def adapter():
    return SanaHookAdapter()


def make_input(batch: int, seq: int = 6, dim: int = 4, dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    return torch.randn(batch, seq, dim, dtype=dtype)


# ---------------------------------------------------------------------------
# Layer listing / resolution / grid
# ---------------------------------------------------------------------------


def test_list_and_default_target_layers(adapter):
    pipeline = FakePipeline(FakeTransformer(28))
    layers = adapter.list_target_layers(pipeline)
    assert len(layers) == 28
    assert layers[0] == "transformer.transformer_blocks.0"
    assert adapter.default_target_layer(pipeline) == "transformer.transformer_blocks.18"
    assert pipeline.transformer.transformer_blocks[18] is adapter.resolve_module(
        pipeline, adapter.default_target_layer(pipeline)
    )


def test_resolve_rejects_bad_layers(adapter):
    pipeline = FakePipeline(FakeTransformer(4))
    for bad in ("unet.blocks.0", "transformer.transformer_blocks.x", "transformer.transformer_blocks.9"):
        with pytest.raises(ValueError):
            adapter.resolve_module(pipeline, bad)
    with pytest.raises(ValueError):
        adapter.list_target_layers(object())  # no transformer at all


def test_patch_grid_shape(adapter):
    pipeline = FakePipeline(FakeTransformer(4, patch_size=2))
    assert adapter.patch_grid_shape(pipeline, 32, 24) == (16, 12)
    with pytest.raises(ValueError):
        adapter.patch_grid_shape(FakePipeline(nn.Module()), 32, 24)  # no config.patch_size


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("return_tuple", [False, True])
def test_capture_cond_only_even_batch_grabs_second_half(adapter, return_tuple):
    block = FakeBlock(return_tuple=return_tuple, offset=0.5)
    pipeline = FakePipeline(FakeTransformer(1))
    pipeline.transformer.transformer_blocks[0] = block

    x = make_input(4)  # CFG: [uncond x2, cond x2]
    with adapter.capture_context(pipeline, "transformer.transformer_blocks.0") as buf:
        out = block(x)

    expected = (x + 0.5)[2:]
    torch.testing.assert_close(buf.last, expected)
    # The module output itself is untouched by capture.
    out_after = block(x)
    torch.testing.assert_close(_first(out_after), x + 0.5)
    assert all(t.requires_grad is False for t in buf.captures)


def test_capture_odd_batch_and_cond_only_false_take_all_rows(adapter):
    pipeline = FakePipeline(FakeTransformer(1, return_tuple=False))
    block = pipeline.transformer.transformer_blocks[0]
    x = make_input(3)  # non-CFG batch
    with adapter.capture_context(pipeline, "transformer.transformer_blocks.0") as buf:
        block(x)
    torch.testing.assert_close(buf.last, x + 0.1)

    x4 = make_input(4)
    with adapter.capture_context(
        pipeline, "transformer.transformer_blocks.0", cond_only=False
    ) as buf:
        block(x4)
    torch.testing.assert_close(buf.last, x4 + 0.1)


def test_capture_accumulates_per_forward(adapter):
    pipeline = FakePipeline(FakeTransformer(1))
    block = pipeline.transformer.transformer_blocks[0]
    with adapter.capture_context(pipeline, "transformer.transformer_blocks.0") as buf:
        block(make_input(2))
        block(make_input(2, seed=1))
    assert len(buf.captures) == 2
    buf.clear()
    assert not buf.captures
    with pytest.raises(RuntimeError):
        _ = buf.last


# ---------------------------------------------------------------------------
# Steering
# ---------------------------------------------------------------------------


def _first(output):
    return output[0] if isinstance(output, tuple) else output


@pytest.mark.parametrize("return_tuple", [False, True])
def test_steering_modifies_only_cond_half(adapter, return_tuple):
    pipeline = FakePipeline(FakeTransformer(1, return_tuple=return_tuple))
    block = pipeline.transformer.transformer_blocks[0]
    x = make_input(4)
    delta = torch.ones(2, x.shape[1], x.shape[2])

    with adapter.steering_context(
        pipeline, "transformer.transformer_blocks.0", lambda tokens: delta
    ):
        out = block(x)

    out_t = _first(out)
    base = x + 0.1
    torch.testing.assert_close(out_t[:2], base[:2])          # uncond untouched
    torch.testing.assert_close(out_t[2:], base[2:] + 1.0)    # cond steered
    assert isinstance(out, tuple) == return_tuple
    if return_tuple:
        assert out[1] == "extra"                             # rest of signature intact


def test_steering_preserves_dtype_and_device(adapter):
    pipeline = FakePipeline(FakeTransformer(1))
    block = pipeline.transformer.transformer_blocks[0]
    x = make_input(2, dtype=torch.float16)
    with adapter.steering_context(
        pipeline,
        "transformer.transformer_blocks.0",
        lambda tokens: torch.ones_like(tokens, dtype=torch.float32),  # deliberately fp32
    ):
        out = block(x)
    assert out.dtype == torch.float16
    assert out.device == x.device


def test_steering_none_delta_leaves_output_unchanged(adapter):
    pipeline = FakePipeline(FakeTransformer(1))
    block = pipeline.transformer.transformer_blocks[0]
    x = make_input(2)
    with adapter.steering_context(
        pipeline, "transformer.transformer_blocks.0", lambda tokens: None
    ):
        out = block(x)
    torch.testing.assert_close(_first(out), x + 0.1)


def test_steering_delta_fn_receives_cond_tokens_only(adapter):
    pipeline = FakePipeline(FakeTransformer(1))
    block = pipeline.transformer.transformer_blocks[0]
    x = make_input(4)
    seen = []

    def delta_fn(tokens):
        seen.append(tokens.shape)
        return None

    with adapter.steering_context(pipeline, "transformer.transformer_blocks.0", delta_fn):
        block(x)
    assert seen == [(2, x.shape[1], x.shape[2])]


# ---------------------------------------------------------------------------
# Hook hygiene — no leaked forward hooks
# ---------------------------------------------------------------------------


def test_hooks_removed_on_normal_exit_and_exception(adapter):
    pipeline = FakePipeline(FakeTransformer(1))
    block = pipeline.transformer.transformer_blocks[0]

    with adapter.capture_context(pipeline, "transformer.transformer_blocks.0"):
        assert len(block._forward_hooks) == 1
    assert len(block._forward_hooks) == 0

    with pytest.raises(RuntimeError, match="boom"):
        with adapter.capture_context(pipeline, "transformer.transformer_blocks.0"):
            raise RuntimeError("boom")
    assert len(block._forward_hooks) == 0

    def boom(_tokens):
        raise ValueError("kaboom")

    with pytest.raises(ValueError, match="kaboom"):
        with adapter.steering_context(pipeline, "transformer.transformer_blocks.0", boom):
            block(make_input(2))
    assert len(block._forward_hooks) == 0

    with adapter.steering_context(pipeline, "transformer.transformer_blocks.0", boom):
        pass
    assert len(block._forward_hooks) == 0


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_hook_adapter_registry():
    assert isinstance(hook_adapter_for_base("sana"), SanaHookAdapter)
    for base in ("zimage", "krea2", "openmoss", "sd-1", "sdxl"):
        with pytest.raises(NotImplementedError, match="No BSF layer hook adapter"):
            hook_adapter_for_base(base)
