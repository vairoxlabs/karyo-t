"""The Karyo-T backbone: a ViT-Tiny (width 192, 12 blocks, 3 heads) with a convolutional
stem, 2D rotary positions, register tokens and no class token.

Images are (B, C, H, W) with H and W multiples of 16. Patch tokens are numbered row-major
over the stride-16 grid: token n covers grid row n // (W / 16), column n % (W / 16).
Token order is [patch_0 .. patch_{N-1}, reg_0 .. reg_{k-1}].
"""

import torch
from torch import nn

from karyo.nn.layers import Block, LayerNorm
from karyo.nn.rope import rope_tables
from karyo.nn.stem import ConvStem

P = 16  # patch size: the stem's stride


class ViT(nn.Module):
    """Images (B, 3, H, W) -> token features (see features).

    drop_path: stochastic depth of the last block; block i gets drop_path * i / (depth - 1),
    so the first block is never skipped. img_size only fixes the random draws at
    initialisation (see below); any multiple of 16 can be run.
    """

    def __init__(self, img_size=512, d=192, depth=12, heads=3, n_registers=4, drop_path=0.0,
                 seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.heads, self.n_registers = heads, n_registers
        self.patch_embed = ConvStem(d, seed=seed)
        self.registers = nn.Parameter(torch.randn(1, n_registers, d, generator=g) * 0.02)
        # The research code drew a position table here even when rotary positions replace
        # it; the draw is kept, unused, so a seed gives the published initialisation.
        torch.randn((img_size // P) ** 2, d, generator=g)
        rates = [drop_path * i / max(depth - 1, 1) for i in range(depth)]
        self.blocks = nn.ModuleList(Block(d, heads, generator=g, drop_path=r) for r in rates)
        self.ln = LayerNorm(d)

    def features(self, x, levels=()):
        """{"patches": (B, N, d) final normalised patch tokens, "registers": (B, k, d),
        "levels": the patch tokens after each block in levels (1-based, before the final
        norm), "stem": the stem's stride-4 and stride-8 maps, "grid": (H / 16, W / 16)}."""
        _, _, H, W = x.shape
        grid = (H // P, W // P)
        patches, maps = self.patch_embed(x)
        z = torch.cat([patches, self.registers.expand(len(x), -1, -1)], dim=1)
        k = self.n_registers
        rope = rope_tables(grid, z.shape[-1] // self.heads, 0, k, device=z.device)
        out = []
        for i, block in enumerate(self.blocks, 1):
            z = block(z, rope=rope)
            if i in levels:
                out.append(z[:, :z.shape[1] - k])
        z = self.ln(z)
        return {"patches": z[:, :z.shape[1] - k], "registers": z[:, z.shape[1] - k:],
                "levels": out, "stem": maps, "grid": grid}
