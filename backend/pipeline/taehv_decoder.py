"""Minimal still-image decoder port of madebyollin's TAEHV (MIT license).

Vendored from https://github.com/madebyollin/taehv ``taehv.py`` (accessed
Dec 2026) — trimmed to the single class needed to decode *images* in the
Wan 2.1 / Qwen-Image latent space (the ``taew2_1`` architecture, which the
Krea 2 open release ships as its VAE space). The upstream class handles
NTCHW video with temporal MemBlock/TPool/TGrow machinery; for a live
preview of a single still frame all of that collapses:

* ``decoder_time_upscale=(False, False, False)`` — the TGrow layers become
  stride-1 1×1 convs. Upstream loads the stride-2 weights into this shape
  via ``patch_tgrow_layers`` (keep the LAST-timestep output rows); we do
  the same slice in :meth:`TAEW21Decoder.load_tae_state_dict`.
* A single frame means every MemBlock's "past" memory is zeros (upstream's
  parallel path zero-pads the time axis the same way).
* ``patch_size=1`` for taew2_1 → no pixel shuffle on either side.

Like the rest of the TAESD family, the decoder consumes the *raw
diffusion-model latents* (no per-channel mean/std inversion — see the
taehv README: "TAEHV does not use any latent scales / shifts") and emits
RGB in ``[0, 1]``.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv(n_in: int, n_out: int, **kwargs) -> nn.Conv2d:
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class _Clamp(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / 3) * 3


class _MemBlock(nn.Module):
    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.conv = nn.Sequential(
            _conv(n_in * 2, n_out), nn.ReLU(inplace=True),
            _conv(n_out, n_out), nn.ReLU(inplace=True),
            _conv(n_out, n_out),
        )
        self.skip = (
            nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))


class _TGrow(nn.Module):
    """Time-upsampling layer; stride 1 here (still images) — identity reshape."""

    def __init__(self, n_f: int):
        super().__init__()
        self.conv = nn.Conv2d(n_f, n_f, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class TAEW21Decoder(nn.Module):
    """The ``taew2_1`` decoder half of TAEHV, as a plain 4-D image net.

    Input:  (B, 16, h, w) raw diffusion latents (f8 spatial grid).
    Output: (B, 3, 8h, 8w) RGB in [0, 1].
    """

    def __init__(self, latent_channels: int = 16):
        super().__init__()
        n_f = [256, 128, 64, 64]
        # Submodule MUST be named "decoder": the vendored weight file
        # taesd/taew2_1_decoder.pth keeps TAEHV's original "decoder.*" keys.
        self.decoder = nn.Sequential(
            _Clamp(), _conv(latent_channels, n_f[0]), nn.ReLU(inplace=True),
            _MemBlock(n_f[0], n_f[0]), _MemBlock(n_f[0], n_f[0]), _MemBlock(n_f[0], n_f[0]),
            nn.Upsample(scale_factor=2), _TGrow(n_f[0]), _conv(n_f[0], n_f[1], bias=False),
            _MemBlock(n_f[1], n_f[1]), _MemBlock(n_f[1], n_f[1]), _MemBlock(n_f[1], n_f[1]),
            nn.Upsample(scale_factor=2), _TGrow(n_f[1]), _conv(n_f[1], n_f[2], bias=False),
            _MemBlock(n_f[2], n_f[2]), _MemBlock(n_f[2], n_f[2]), _MemBlock(n_f[2], n_f[2]),
            nn.Upsample(scale_factor=2), _TGrow(n_f[2]), _conv(n_f[2], n_f[3], bias=False),
            nn.ReLU(inplace=True), _conv(n_f[3], 3),
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.decoder:
            if isinstance(layer, _MemBlock):
                x = layer(x, torch.zeros_like(x))  # no past frames
            else:
                x = layer(x)
        return x

    def load_tae_state_dict(self, sd: dict) -> None:
        """Load TAEHV-format keys ("decoder.*"), shrinking the stride-2
        TGrow conv weights to their last-timestep rows exactly like
        upstream ``TAEHV.patch_tgrow_layers``."""
        sd = dict(sd)
        new_sd = self.state_dict()
        for i, layer in enumerate(self.decoder):
            if isinstance(layer, _TGrow):
                key = f"decoder.{i}.conv.weight"
                if key in sd and sd[key].shape[0] > new_sd[key].shape[0]:
                    sd[key] = sd[key][-new_sd[key].shape[0]:]
        self.load_state_dict(sd, strict=True)
