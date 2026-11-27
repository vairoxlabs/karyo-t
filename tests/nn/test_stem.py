import pytest
import torch
from torch import nn

from karyo.nn.stem import ConvStem


@pytest.mark.parametrize("size", [384, 512])
def test_stem_shapes(size):
    """384 px -> 24 x 24 tokens (512 -> 32 x 32); stride-4 and stride-8 maps."""
    stem = ConvStem(192)
    tokens, maps = stem(torch.randn(2, 3, size, size))
    g = size // 16
    assert tokens.shape == (2, g * g, 192)
    assert maps[4].shape == (2, 48, size // 4, size // 4)
    assert maps[8].shape == (2, 96, size // 8, size // 8)


def test_stem_has_no_batchnorm_and_its_size():
    stem = ConvStem(192)
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in stem.modules())
    n = sum(p.numel() for p in stem.parameters())
    assert 0.2e6 < n < 0.3e6, n  # ~0.25M


def test_stem_tokens_are_row_major_and_local():
    """A change confined to one 16 px patch (row 1, col 2 = token 6) reaches only the
    tokens whose 31 px receptive field overlaps it. Stride-2 convolutions with padding 1
    centre token (r, c) on pixel (16 r, 16 c), the patch's top-left corner, so the
    change reaches the tokens to its right and below: 6, 7, 10, 11."""
    stem = ConvStem(192).eval()
    x = torch.randn(1, 3, 64, 64)
    y = x.clone()
    y[..., 16:32, 32:48] += 2
    with torch.no_grad():
        d = (stem(x)[0] - stem(y)[0]).norm(dim=-1)[0]
    assert set(torch.nonzero(d > 1e-6).flatten().tolist()) == {6, 7, 10, 11}
