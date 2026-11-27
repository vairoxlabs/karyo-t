"""Convolutional stem of the ViT (Xiao et al. 2021).

Four 3 x 3 convolutions of stride 2, each followed by LayerNorm over channels and GELU, then
a 1 x 1 convolution to the model width: the token grid is at stride 16. LayerNorm, not
BatchNorm: BatchNorm's running statistics would be the training domains', and an unseen
domain arrives with different ones. The stride-4 and stride-8 maps are kept for the neck.
"""

import itertools

import torch
from torch import nn

from karyo.nn.layers import LayerNorm, gelu


class ChannelNorm(nn.Module):
    """LayerNorm over the channels of a (B, C, H, W) map, at every position."""

    def __init__(self, c):
        super().__init__()
        self.ln = LayerNorm(c)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvStem(nn.Module):
    """(B, 3, H, W) -> (tokens (B, (H/16)(W/16), d) row-major, {4: (B, w1, H/4, W/4),
    8: (B, w2, H/8, W/8)}), w the stage widths, default (d/8, d/4, d/2, d): 24 to 192 for
    Karyo-T."""

    def __init__(self, d, widths=None, in_chans=3, seed=0):
        super().__init__()
        widths = widths or (d // 8, d // 4, d // 2, d)
        # nn.Conv2d has no generator argument: seed a forked global RNG instead
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            chans = (in_chans, *widths)
            self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, stride=2, padding=1)
                                       for a, b in itertools.pairwise(chans))
            self.norms = nn.ModuleList(ChannelNorm(w) for w in widths)
            self.proj = nn.Conv2d(widths[-1], d, 1)
        self.widths = widths

    def forward(self, x):
        assert x.shape[-2] % 16 == 0 and x.shape[-1] % 16 == 0, f"image {tuple(x.shape[-2:])}"
        maps = {}
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = gelu(norm(conv(x)))
            maps[2 ** (i + 1)] = x
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        return tokens, {4: maps[4], 8: maps[8]}
