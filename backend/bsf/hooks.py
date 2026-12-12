"""Layer hook adapters for BSF capture/steering (diffusers-ui-fmq.2).

All model-specific knowledge (where the DiT blocks live, how the patch grid
relates to latents, what a block returns) is isolated here behind
:class:`LayerHookAdapter`. The BSF math (:mod:`backend.bsf.model`) and the
explorer services never touch SANA internals directly, so adding a new base
means adding one adapter subclass — no changes to the gate/steering logic or
the UI.

CFG batching convention (diffusers): conditional and unconditional streams
are concatenated along the batch dim as ``[uncond, cond]``. With
``cond_only=True`` (the default for exploration — we never want to steer the
negative branch) a batch that splits evenly is treated as CFG and only its
second half is captured/steered; an odd batch is a plain batch and all rows
are used.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Callable, Iterator

import torch
from torch import nn


class CaptureBuffer:
    """Yielded by ``capture_context``; accumulates conditional patch tokens
    (shape [B_cond, H_patch * W_patch, d]) for every forward pass of the
    hooked layer while the context is active."""

    def __init__(self) -> None:
        self.captures: list[torch.Tensor] = []

    @property
    def last(self) -> torch.Tensor:
        if not self.captures:
            raise RuntimeError("no activations captured yet — run a forward pass first")
        return self.captures[-1]

    def clear(self) -> None:
        self.captures.clear()


def _block_output_tensor(output) -> torch.Tensor:
    """diffusers transformer blocks return either a tensor or a tuple whose
    first element is the hidden-states tensor."""
    return output[0] if isinstance(output, tuple) else output


def _cond_slice_start(batch_size: int, cond_only: bool) -> int:
    """Row index where the conditional activations begin.

    CFG doubles the batch as [uncond, cond]; only an evenly divisible batch
    can be a CFG pair, odd batches are single-stream (no CFG) runs.
    """
    if cond_only and batch_size % 2 == 0:
        return batch_size // 2
    return 0


class LayerHookAdapter(ABC):
    """Interface for capturing / injecting activations at one transformer
    layer of a loaded diffusers pipeline."""

    model_base: str

    @abstractmethod
    def default_target_layer(self, pipeline) -> str:
        """Dot-path of the recommended exploration layer for this pipeline."""

    @abstractmethod
    def list_target_layers(self, pipeline) -> list[str]:
        """Dot-paths of all hookable transformer blocks, in order."""

    @abstractmethod
    def resolve_module(self, pipeline, target_layer: str) -> nn.Module:
        """Return the submodule for a dot-path target layer."""

    @abstractmethod
    def patch_grid_shape(self, pipeline, latent_h: int, latent_w: int) -> tuple[int, int]:
        """(H_patch, W_patch) of the activation token grid for given latents."""

    @contextmanager
    def capture_context(
        self, pipeline, target_layer: str, cond_only: bool = True
    ) -> Iterator[CaptureBuffer]:
        """Record the hooked layer's output tokens while the context holds.

        The buffer receives ``[B_cond, L, d]`` tensors (detached, output
        untouched); the forward hook is always removed on exit, including on
        exception.
        """
        buffer = CaptureBuffer()
        module = self.resolve_module(pipeline, target_layer)

        def _record(_m, _inputs, output):
            x = _block_output_tensor(output)
            buffer.captures.append(x[_cond_slice_start(x.shape[0], cond_only):].detach())

        handle = module.register_forward_hook(_record)
        try:
            yield buffer
        finally:
            handle.remove()

    @contextmanager
    def steering_context(
        self,
        pipeline,
        target_layer: str,
        delta_fn: Callable[[torch.Tensor], torch.Tensor | None],
        cond_only: bool = True,
    ) -> Iterator[None]:
        """Inject causal deltas into the hooked layer's conditional tokens.

        ``delta_fn`` receives the conditional output tokens
        ``[B_cond, L, d]`` and returns a delta of the same shape, or ``None``
        to leave this forward pass untouched. The modified copy preserves the
        hooked module's return signature (tensor vs tuple), dtype and device;
        the unconditional half is never modified.
        """
        module = self.resolve_module(pipeline, target_layer)

        def _steer(_m, _inputs, output):
            x = _block_output_tensor(output)
            start = _cond_slice_start(x.shape[0], cond_only)
            delta = delta_fn(x[start:])
            if delta is None:
                return None  # PyTorch treats None as "output unchanged"
            new_x = x.clone()
            new_x[start:] += delta.to(device=x.device, dtype=x.dtype)
            if isinstance(output, tuple):
                return (new_x,) + tuple(output[1:])
            return new_x

        handle = module.register_forward_hook(_steer)
        try:
            yield
        finally:
            handle.remove()


class SanaHookAdapter(LayerHookAdapter):
    """SANA DiT (``transformer.transformer_blocks[i]``, e.g. block 18 of 28
    on SANA1.5-1.6B — the middle-to-late range where spatial semantics
    concentrate). Block outputs are pure image patch tokens
    [B, H_patch * W_patch, C]."""

    model_base = "sana"

    # Fraction of block depth used as the default exploration layer.
    _DEFAULT_DEPTH_FRACTION = 0.65

    def _blocks(self, pipeline) -> nn.ModuleList:
        transformer = getattr(pipeline, "transformer", None)
        blocks = getattr(transformer, "transformer_blocks", None)
        if blocks is None:
            raise ValueError(
                "pipeline has no transformer.transformer_blocks — is a SANA model loaded?"
            )
        return blocks

    def list_target_layers(self, pipeline) -> list[str]:
        return [f"transformer.transformer_blocks.{i}" for i in range(len(self._blocks(pipeline)))]

    def default_target_layer(self, pipeline) -> str:
        n = len(self._blocks(pipeline))
        idx = min(int(n * self._DEFAULT_DEPTH_FRACTION), n - 1)
        return f"transformer.transformer_blocks.{idx}"

    def resolve_module(self, pipeline, target_layer: str) -> nn.Module:
        prefix = "transformer.transformer_blocks."
        if not target_layer.startswith(prefix):
            raise ValueError(
                f"target layer must look like '{prefix}<i>', got {target_layer!r}"
            )
        try:
            idx = int(target_layer[len(prefix):])
        except ValueError:
            raise ValueError(f"target layer index is not an integer: {target_layer!r}") from None
        blocks = self._blocks(pipeline)
        if not 0 <= idx < len(blocks):
            raise ValueError(f"target layer index {idx} out of range for {len(blocks)} blocks")
        return blocks[idx]

    def patch_grid_shape(self, pipeline, latent_h: int, latent_w: int) -> tuple[int, int]:
        patch_size = getattr(getattr(pipeline, "transformer", None), "config", None)
        patch_size = getattr(patch_size, "patch_size", None) if patch_size is not None else None
        if patch_size is None:
            raise ValueError("could not read transformer.config.patch_size from the pipeline")
        return latent_h // patch_size, latent_w // patch_size


_ADAPTERS: dict[str, type[LayerHookAdapter]] = {
    "sana": SanaHookAdapter,
    # zimage / krea2 / openmoss adapters land with future work (fmq epic note 1).
}


def hook_adapter_for_base(base: str) -> LayerHookAdapter:
    """Return a fresh adapter for a registered model base id."""
    adapter_cls = _ADAPTERS.get(base)
    if adapter_cls is None:
        raise NotImplementedError(
            f"No BSF layer hook adapter for base {base!r} yet "
            f"(registered: {sorted(_ADAPTERS)})"
        )
    return adapter_cls()
