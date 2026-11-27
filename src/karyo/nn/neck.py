"""Multi-level neck of Karyo-T: ViTDet's simple pyramid with UNETR/CellViT-style skips from
the conv stem.

The patch tokens after blocks 4, 8 and 12 are each normalised, projected to c channels with a
1 x 1 convolution and summed at stride 16. A 2 x 2 transposed convolution takes the sum to
stride 8, where the stem's stride-8 map, projected to c, is added; then LayerNorm over
channels and GELU. Neck interface (karyo.nn.heads.Detector): neck(features, grid) ->
(B, c, H/8, W/8), features from backbone.features(x, levels=neck.levels).
"""

from torch import nn

from karyo.nn.layers import LayerNorm, gelu
from karyo.nn.stem import ChannelNorm

LEVELS = (4, 8, 12)
WIDTH = 128


class MultiLevelNeck(nn.Module):
    """skip: channels of the stem's stride-8 map."""

    def __init__(self, d, skip, c=WIDTH, levels=LEVELS):
        super().__init__()
        self.levels, self.stride, self.c = tuple(levels), 8, c
        self.norms = nn.ModuleList(LayerNorm(d) for _ in levels)
        self.proj = nn.ModuleList(nn.Conv2d(d, c, 1) for _ in levels)
        self.up8 = nn.ConvTranspose2d(c, c, 2, stride=2)
        self.skip8 = nn.Conv2d(skip, c, 1)
        self.norm8 = ChannelNorm(c)

    def forward(self, f, grid):
        x = 0
        for t, norm, proj in zip(f["levels"], self.norms, self.proj):
            B, _, d = t.shape
            x = x + proj(norm(t).transpose(1, 2).reshape(B, d, *grid))
        return gelu(self.norm8(self.up8(x) + self.skip8(f["stem"][8])))
