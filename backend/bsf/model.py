"""Core Block-Sparse Featurizer (BSF) math (diffusers-ui-fmq.1).

Pure PyTorch, GPU-free: the same module is imported by the harvest/train CLIs
(``scripts/harvest_activations.py``, ``scripts/train_bsf.py``) and by the
backend inspection/steering services, so the gate semantics, the decoder
post-optimizer constraint and the steering delta math live in exactly one
place.

Layout conventions (Goodfire BSF-Vision style):

* An activation ``x`` (a spatial patch token of a SANA DiT block, dim ``d``)
  is encoded to block-sparse coordinates ``z`` of shape ``[..., G, b]``:
  ``G`` blocks of ``b`` channels each, with only the ``k`` largest-norm
  blocks kept (hard Block Top-k gate).
* The decoder ``D`` is ``[G*b, d]``; block ``g`` occupies rows
  ``g*b .. (g+1)*b`` and maps ``z_g`` back to activation space. With
  orthonormal decoder rows (see :meth:`BlockSparseFeaturizer.project_decoder_blocks_`)
  any ``R in O(b)`` applied to ``z_g`` is a distance-preserving isometry of
  ``x_hat`` — this is what makes the UI's rotation puck a clean causal
  intervention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class BSFConfig:
    """Architecture hyper-parameters of a BSF.

    ``d``: activation dimensionality (DiT hidden size at the hooked layer).
    ``num_blocks`` (G): number of ``b``-wide blocks in the dictionary.
    ``block_dim`` (b): width of each block; >= 2 so rotations are meaningful.
    ``top_k`` (k): blocks kept per token by the Block Top-k gate.
    """

    d: int
    num_blocks: int
    block_dim: int
    top_k: int
    orthonormal_blocks: bool = True
    eps: float = 1e-8

    def validate(self) -> None:
        if self.d <= 0 or self.num_blocks < 2:
            raise ValueError(
                f"d must be positive and num_blocks >= 2, got d={self.d} G={self.num_blocks}"
            )
        if self.block_dim < 2:
            raise ValueError(f"block_dim must be >= 2 (rotation needs a plane), got {self.block_dim}")
        if self.block_dim > self.d:
            raise ValueError(
                f"block_dim ({self.block_dim}) must be <= d ({self.d}) for orthonormal decoder rows"
            )
        if not 1 <= self.top_k <= self.num_blocks:
            raise ValueError(f"top_k must be in [1, num_blocks], got k={self.top_k} G={self.num_blocks}")
        if self.eps <= 0:
            raise ValueError(f"eps must be positive, got {self.eps}")


class BSFOutput(NamedTuple):
    """Return of :meth:`BlockSparseFeaturizer.forward`."""

    x_hat: Tensor          # reconstruction, [..., d]
    z: Tensor              # block-sparse codes, [..., G, b]
    norms: Tensor          # per-block pre-gate L2 norms (+eps), [..., G]
    topk_indices: Tensor   # kept block ids per token, [..., k]


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------


class BlockSparseFeaturizer(nn.Module):
    """Block Top-k sparse autoencoder with a block-orthonormalized decoder.

    Encoder:  ``z = topk_blocks((x - mu) @ W + b_enc)`` reshaped to [..., G, b]
    Decoder:  ``x_hat = z.flatten(-2) @ D + mu``

    ``mu`` (dataset mean) is a registered buffer and travels with the
    checkpoint, so steering deltas never need to re-add it.
    """

    def __init__(self, config: BSFConfig):
        super().__init__()
        config.validate()
        self.config = config
        G, b, d = config.num_blocks, config.block_dim, config.d

        self.W = nn.Parameter(torch.randn(d, G * b) * (d ** -0.5))
        self.b_enc = nn.Parameter(torch.zeros(G * b))
        self.D = nn.Parameter(torch.randn(G * b, d) * ((G * b) ** -0.5))
        self.register_buffer("mu", torch.zeros(d))

    # -- encode / decode -----------------------------------------------------

    def pre_activation(self, x: Tensor) -> Tensor:
        """Encoder output *before* the Block Top-k gate, shaped [..., G, b].

        Also used by :meth:`auxiliary_revival_loss` to route residual
        activations through dead blocks.
        """
        c = self.config
        pre = torch.nn.functional.linear(x, self.W.T, self.b_enc)  # [..., G*b]
        return pre.unflatten(-1, (c.num_blocks, c.block_dim))

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Encode to block-sparse codes.

        Returns ``(z, norms, topk_indices)`` where ``z`` is [..., G, b] with
        all but the ``k`` largest-norm blocks zeroed, ``norms`` are the
        per-block ``||a_g|| + eps`` used for routing, and ``topk_indices``
        holds the kept block ids per token (shape [..., k], unordered).
        """
        c = self.config
        a = self.pre_activation(x - self.mu)                      # [..., G, b]
        norms = a.norm(dim=-1) + c.eps                            # [..., G]
        _, idx = torch.topk(norms, c.top_k, dim=-1)               # [..., k]
        gate = torch.zeros_like(norms)
        gate.scatter_(-1, idx, 1.0)
        z = a * gate.unsqueeze(-1)
        return z, norms, idx

    def decode(self, z: Tensor) -> Tensor:
        """Decode block-sparse codes to activation space: ``z_flat @ D + mu``.

        Accepts ``z`` as block-shaped [..., G, b] (what :meth:`encode`
        returns) or already flattened [..., G*b].
        """
        c = self.config
        if z.ndim >= 2 and z.shape[-2] == c.num_blocks and z.shape[-1] == c.block_dim:
            z = z.flatten(-2)
        elif z.shape[-1] != c.num_blocks * c.block_dim:
            raise ValueError(
                f"z must be [..., {c.num_blocks}, {c.block_dim}] or [..., "
                f"{c.num_blocks * c.block_dim}], got {tuple(z.shape)}"
            )
        return torch.nn.functional.linear(z, self.D.T) + self.mu

    def forward(self, x: Tensor) -> BSFOutput:
        z, norms, idx = self.encode(x)
        x_hat = self.decode(z)
        return BSFOutput(x_hat=x_hat, z=z, norms=norms, topk_indices=idx)

    # -- post-optimizer constraint -------------------------------------------

    @torch.no_grad()
    def project_decoder_blocks_(self) -> None:
        """Enforce the decoder constraint in place, after each optimizer step.

        Default (``orthonormal_blocks=True``): project each block
        ``D_g in R^{b x d}`` to orthonormal rows via a sign-fixed QR of
        ``D_g.T`` — this is the nearest (Frobenius) row-orthonormal matrix,
        so the constraint doesn't fight the optimizer — making every
        ``R in O(b)`` steering rotation an exact isometry in activation
        space. Fallback (``False``): each row of ``D`` scaled to unit L2
        norm (dictionary-style, no orthogonality between rows of a block).
        """
        c = self.config
        G, b = c.num_blocks, c.block_dim
        D = self.D.data.view(G, b, D_row_width := self.D.shape[1])
        if not c.orthonormal_blocks:
            self.D.data.copy_(
                (D / D.norm(dim=-1, keepdim=True).clamp_min(c.eps)).view(G * b, D_row_width)
            )
            return
        # Thin QR of D_g.T:  D_g.T = Q R  with Q [d, b] orthonormal columns.
        # Sign-fix columns of Q by sign(diag(R)) so the result is the polar
        # factor (closest row-orthonormal matrix to D_g), then D_g <- Q.T.
        q, r = torch.linalg.qr(D.transpose(1, 2))                 # q [G, d, b], r [G, b, b]
        signs = torch.sign(torch.diagonal(r, dim1=1, dim2=2))    # [G, b]
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q = q * signs.unsqueeze(1)                                # scale columns
        self.D.data.copy_(q.transpose(1, 2).reshape(G * b, D_row_width))

    # -- training helpers ------------------------------------------------------

    def auxiliary_revival_loss(
        self,
        residual: Tensor,
        pre_acts: Tensor,
        dead_mask: Tensor,
        k_aux: int,
    ) -> Tensor:
        """Revive dead capacity: explain the residual through dead blocks.

        ``residual`` is ``x - x_hat`` ([..., d]) and ``pre_acts`` must be the
        *residual's* pre-activations (from :meth:`pre_activation`, which is
        residual-centered so no ``mu``/bias applies), shaped [..., G, b].
        ``dead_mask`` is a [G] bool tensor of blocks inactive for > N steps.

        The residual is Block-Top-k routed across the dead blocks only
        (``k_aux`` blocks kept) and decoded with their decoder rows; the MSE
        against the residual is returned. Alive blocks receive no gradient
        from this term. With no dead blocks (or ``k_aux`` larger than the
        dead count, clamped) this returns a zero tensor of the same dtype.
        """
        c = self.config
        dead_ids = dead_mask.nonzero().flatten()
        if dead_ids.numel() == 0:
            return residual.new_zeros(())
        k = min(k_aux, dead_ids.numel())

        a_dead = pre_acts.index_select(pre_acts.ndim - 2, dead_ids)   # [..., n_dead, b]
        norms = a_dead.norm(dim=-1) + c.eps                       # [..., n_dead]
        _, idx = torch.topk(norms, k, dim=-1)
        gate = torch.zeros_like(norms)
        gate.scatter_(-1, idx, 1.0)
        z_dead = (a_dead * gate.unsqueeze(-1)).flatten(-2)        # [..., n_dead*b]

        # Decoder rows of the dead blocks, in dead_ids order to match z_dead.
        rows = torch.stack(
            [
                self.D[dead * c.block_dim : (dead + 1) * c.block_dim]
                for dead in dead_ids.unbind()
            ]
        ).flatten(0, 1)                                           # [n_dead*b, d]
        recon = torch.nn.functional.linear(z_dead, rows.T)        # [..., d]
        return torch.nn.functional.mse_loss(recon, residual)


# ---------------------------------------------------------------------------
# Steering helpers (pure functions — no module state)
# ---------------------------------------------------------------------------


def rotation_matrix_2d(
    theta_rad: float,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """The 2x2 counter-clockwise rotation by ``theta_rad`` in a b=2 block."""
    t = torch.tensor(theta_rad, device=device, dtype=dtype)
    cos, sin = torch.cos(t), torch.sin(t)
    return torch.stack([torch.stack([cos, -sin]), torch.stack([sin, cos])])


class SteeringSpec(NamedTuple):
    """One causal intervention: rotate+scale block ``block_id`` where masked.

    ``alpha``: blend factor between the original code (0) and the rotated
    code (1); alpha=0 ablates the block inside the mask.
    ``rotation``: [b, b] orthogonal matrix (e.g. from
    :func:`rotation_matrix_2d`).
    ``mask``: optional [H, W] float spatial mask (1 = steer, 0 = leave).
    """

    block_id: int
    alpha: float
    rotation: Tensor
    mask: Tensor | None = None


def apply_block_steering(z: Tensor, specs: list[SteeringSpec], decoder_D: Tensor) -> Tensor:
    """Compute the activation-space delta of a set of block steering edits.

    ``z``: block-sparse codes shaped [H, W, G, b] (as returned by
    :meth:`BlockSparseFeaturizer.encode` on a patch grid). For each spec the
    block's code becomes ``z_g + M * (alpha * (z_g @ R) - z_g)``, and the
    total ``(z' - z)`` is decoded through ``decoder_D`` *without* re-adding
    ``mu`` — the result is meant to be added to the hooked layer's output.

    Returns ``delta_x`` shaped [H * W, d], token order matching ``z``'s
    (H, W) row-major flattening. Specs touching the same block compose
    sequentially (later specs see the rotated code of earlier ones).
    """
    if z.ndim != 4:
        raise ValueError(f"apply_block_steering expects z shaped [H, W, G, b], got {tuple(z.shape)}")
    H, W_, G, b = z.shape
    if decoder_D.ndim != 2 or decoder_D.shape[0] != G * b:
        raise ValueError(
            f"decoder_D must be [G*b, d] with G*b={G * b} from z, got {tuple(decoder_D.shape)}"
        )

    delta = torch.zeros_like(z)
    for spec in specs:
        if not 0 <= spec.block_id < G:
            raise ValueError(f"block_id {spec.block_id} out of range [0, {G})")
        if tuple(spec.rotation.shape) != (b, b):
            raise ValueError(
                f"rotation for block {spec.block_id} must be [{b}, {b}], got {tuple(spec.rotation.shape)}"
            )
        z_g = z[..., spec.block_id, :]                                  # [H, W, b]
        rotated = z_g @ spec.rotation.to(device=z.device, dtype=z.dtype)
        if spec.mask is None:
            blended = spec.alpha * rotated
        else:
            if tuple(spec.mask.shape) != (H, W_):
                raise ValueError(
                    f"mask for block {spec.block_id} must be [H, W]=({H}, {W_}), "
                    f"got {tuple(spec.mask.shape)}"
                )
            m = spec.mask.to(device=z.device, dtype=z.dtype).unsqueeze(-1)  # [H, W, 1]
            blended = z_g + m * (spec.alpha * rotated - z_g)
        delta[..., spec.block_id, :] = blended - z_g

    return delta.reshape(H * W_, G * b) @ decoder_D.to(device=z.device, dtype=z.dtype)
