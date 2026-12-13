"""MLX-affine dequantization primitives (diffusers-ui-r5y).

Reads community repos that arrive **already 8-bit quantized** in the MLX affine
format (e.g. ``mzbac/Z-Image-Turbo-8bit``) and turns them into a dense
diffusers state dict, so the loader can build a working pipeline from a 7.7 GB
download instead of a 33 GB bf16 one plus a quantize-on-load pass.

Ported verbatim in semantics from EveryDream2trainer ``model/mlx_affine.py``
(bd EveryDream2trainer-8pz, verified against the real shards on 2026-12-11 —
see that repo's ``doc/PREQUANT_MLX_AFFINE.md``).

Storage format of one quantized ``nn.Linear`` weight ``[out, in]`` — THREE
tensors under the ordinary diffusers key names:

``<name>.weight``  U32  ``[out, in // 4]``
    4 unsigned 8-bit codes packed little-endian per 32-bit word (byte0 = the
    first code along the input dim).
``<name>.scales``  F32  ``[out, ceil(in / group_size)]``
``<name>.biases``  F32  ``[out, ceil(in / group_size)]``
    The per-group minimum — MLX affine is *asymmetric*, codes are unsigned in
    ``[0, 2**bits)``.

Dequantization is ``weight = q.float() * scales + biases`` (group-broadcast).
Everything else (norm weights, biases, embedders, patch projections) is stored
as plain F32 under its usual key and passes through untouched — measured
bit-identical to the dense reference repo.

Two facts are load-bearing and were measured, not assumed:

1. **Little-endian, UNSIGNED.** The signed-int8 and big-endian hypotheses give
   2.13 and 1.42 relative L2 against the dense checkpoint; this layout gives
   0.0048 (pure int8/group-32 round-trip error). Do not "simplify"
   :func:`unpack_u32_to_uint8`.
2. **Key names are already diffusers-style**, so no prefix mapping is needed —
   only the U32→dense step differs.

This module is deliberately pure ``torch`` + ``safetensors``: no diffusers, no
torchao, no MLX imports, so it unit-tests on CPU with zero downloads (mirrors
the sibling ``null_embed`` probe module, which is likewise network-free by
design on the read path).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from safetensors.torch import safe_open

#: safetensors hands a U32 tensor back in whatever 32-bit integer type the torch
#: build has: modern torch (>= 2.15) has a native ``uint32`` and uses it, older
#: builds materialize the same bytes as ``int32``. Both are the same MLX packing
#: — the code order comes from the raw bytes, so the signed view needs only a
#: reinterpretation, never a conversion.
_PACKED_DTYPES = (torch.int32, torch.uint32)

#: The safetensors header dtype strings corresponding to :data:`_PACKED_DTYPES`.
_PACKED_HEADER_DTYPES = ("U32", "I32")


def unpack_u32_to_uint8(packed: torch.Tensor) -> torch.Tensor:
    """Split an MLX-packed ``[out, in // 4]`` uint32 tensor into the
    ``[out, in]`` uint8 code tensor.

    The on-file byte order is little-endian (byte0 = code 0). Reading the raw
    buffer as ``uint8`` reproduces file byte order on any platform, so no
    endianness fixup is needed here.

    Args:
        packed: contiguous 2-D uint32 or int32 tensor (safetensors picks the
            signed or unsigned view of the same U32 storage depending on the
            torch build — see :data:`_PACKED_DTYPES`).

    Returns:
        uint8 tensor of shape ``[out, packed.shape[1] * 4]``.
    """
    if packed.ndim != 2:
        raise ValueError(f"expected a 2-D packed weight, got shape {tuple(packed.shape)}")
    if packed.dtype == torch.uint32:
        # Reinterpretation, not conversion: same bytes, signed view, so the
        # uint8 path below has one implementation for both torch generations.
        packed = packed.view(torch.int32)
    elif packed.dtype != torch.int32:
        raise ValueError(
            f"expected a uint32 or int32-viewed tensor (MLX U32 packing), got {packed.dtype}"
        )
    return packed.contiguous().view(torch.uint8).reshape(packed.shape[0], -1)


def dequant_affine(
    q: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    group_size: int | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize MLX affine uint8 codes: ``w = q.float() * scales + biases``,
    with each scale/bias broadcast over its input-dim group.

    Args:
        q: uint8 codes ``[out, in]`` (e.g. from :func:`unpack_u32_to_uint8`).
        scales: F32 ``[out, groups]``.
        biases: F32 ``[out, groups]`` — the per-group minimum.
        group_size: elements per group; inferred as ``in // groups`` when
            omitted. The LAST group may be shorter when ``in`` is not divisible
            by the group size — the group count is read from
            ``scales.shape[1]``, never assumed from ``in // group_size``.
        out_dtype: dtype of the returned dense tensor.

    Returns:
        Dense tensor ``[out, in]`` in *out_dtype*.
    """
    if q.ndim != 2:
        raise ValueError(f"expected 2-D codes, got shape {tuple(q.shape)}")
    if scales.shape != biases.shape:
        raise ValueError(
            f"scales {tuple(scales.shape)} and biases {tuple(biases.shape)} must match")
    out, length = q.shape
    groups = scales.shape[1]
    if scales.shape[0] != out:
        raise ValueError(f"scales rows {scales.shape[0]} != out features {out}")
    if group_size is None:
        group_size = length // groups
    if group_size * groups < length:
        raise ValueError(
            f"group_size {group_size} x groups {groups} does not cover {length} input features")

    expanded_scales = scales.float().repeat_interleave(group_size, dim=1)[:, :length]
    expanded_biases = biases.float().repeat_interleave(group_size, dim=1)[:, :length]
    return (q.to(torch.float32) * expanded_scales + expanded_biases).to(out_dtype)


def load_prequant_safetensors_dir(
    repo_dir: str | Path,
    out_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Dequantize every MLX-affine weight triple under *repo_dir* into a
    diffusers-compatible dense state dict.

    Classification (per the mzbac format):

    - ``<name>.weight`` with U32/I32 dtype **and** ``<name>.scales`` +
      ``<name>.biases`` siblings → unpack + :func:`dequant_affine` to a dense
      ``<name>.weight``.
    - every other tensor (F32 weights/biases, norms, embedders) → passed through
      unchanged.
    - the ``.scales`` / ``.biases`` pseudo-keys are dropped.

    Group size is read from the stored tensors, so no ``quantization.json`` is
    needed here (that file is only used for *detection*, see
    ``loader._detect_mlx_affine``).

    Args:
        repo_dir: directory containing ``*.safetensors`` shards (searched
            non-recursively — this is one pipeline subfolder).
        out_dtype: dtype for dequantized weights.

    Returns:
        ``{param_name: dense_cpu_tensor}``, ready for ``load_state_dict``.

    Raises:
        FileNotFoundError: no ``*.safetensors`` file under *repo_dir* — the
            caller picked the wrong subfolder (or the wrong repo entirely).
    """
    paths = sorted(Path(repo_dir).glob("*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"no *.safetensors files under {str(repo_dir)!r}")

    # Header-only pass first: one triple's .weight/.scales/.biases may land in
    # different shards, so classification must see the union of all keys.
    index: dict[str, tuple[Path, str]] = {}  # key -> (shard path, header dtype)
    for path in paths:
        with safe_open(path, framework="pt") as handle:
            for key in handle.keys():
                index[key] = (path, handle.get_slice(key).get_dtype())

    handles: dict[Path, Any] = {}

    def handle(path: Path):
        if path not in handles:
            handles[path] = safe_open(path, framework="pt")
        return handles[path]

    try:
        state: dict[str, torch.Tensor] = {}
        for key, (path, dtype) in index.items():
            if key.endswith((".scales", ".biases")):
                continue  # consumed together with their .weight triple
            base = key[: -len(".weight")] if key.endswith(".weight") else None
            if (base is not None and dtype in _PACKED_HEADER_DTYPES
                    and f"{base}.scales" in index and f"{base}.biases" in index):
                q = unpack_u32_to_uint8(handle(path).get_tensor(key))
                state[key] = dequant_affine(
                    q,
                    handle(index[f"{base}.scales"][0]).get_tensor(f"{base}.scales"),
                    handle(index[f"{base}.biases"][0]).get_tensor(f"{base}.biases"),
                    out_dtype=out_dtype)
            else:
                state[key] = handle(path).get_tensor(key)
    finally:
        for opened in handles.values():
            opened.__exit__(None, None, None)
    return state
