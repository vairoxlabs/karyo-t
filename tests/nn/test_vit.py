import pytest
import torch

from karyo.nn.vit import ViT


def small(**kw):
    return ViT(img_size=64, d=48, depth=4, heads=3, n_registers=2, **kw)


def test_features_shapes_and_levels():
    f = small().features(torch.randn(2, 3, 64, 96), levels=(2, 4))
    assert f["patches"].shape == (2, 4 * 6, 48) and f["registers"].shape == (2, 2, 48)
    assert f["grid"] == (4, 6) and len(f["levels"]) == 2 and f["levels"][0].shape == (2, 24, 48)
    assert f["stem"][4].shape == (2, 12, 16, 24) and f["stem"][8].shape == (2, 24, 8, 12)


def test_any_multiple_of_16_runs():
    m = small().eval()
    for h, w in ((32, 32), (128, 80)):
        assert m.features(torch.randn(1, 3, h, w))["patches"].shape == (1, h * w // 256, 48)


def test_patches_carry_position():
    """Rotary positions: swapping the image's halves does not just permute the patch tokens."""
    m = small().eval()
    x = torch.randn(1, 3, 64, 64)
    swapped = torch.cat([x[..., 32:], x[..., :32]], dim=-1)
    with torch.no_grad():
        a = m.features(x)["patches"].view(1, 4, 4, 48)
        b = m.features(swapped)["patches"].view(1, 4, 4, 48)
    assert not torch.allclose(torch.cat([b[:, :, 2:], b[:, :, :2]], dim=2), a, atol=1e-4)


def test_every_parameter_gets_a_gradient_through_the_levels():
    m = small()
    f = m.features(torch.randn(2, 3, 64, 64), levels=(4,))
    (f["levels"][0].sum() + f["patches"].sum() + f["registers"].sum()).backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_drop_path_rises_linearly_with_depth():
    m = ViT(img_size=32, d=48, depth=5, heads=3, drop_path=0.2)
    assert [b.drop_path for b in m.blocks] == pytest.approx([0, 0.05, 0.1, 0.15, 0.2])


def test_seed_fixes_the_initialisation():
    a, b, c = ViT(seed=3), ViT(seed=3), ViT(seed=4)
    for (n, p), q, r in zip(a.named_parameters(), b.parameters(), c.parameters()):
        assert torch.equal(p, q), n
    assert not torch.equal(a.blocks[0].attn.qkv.W, c.blocks[0].attn.qkv.W)
