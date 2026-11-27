import pytest
import torch

from karyo.data import augment


def images(B=4, H=16, W=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, 3, H, W, generator=g, dtype=torch.float64) * 0.9 + 0.05


# --- Dihedral group ---


def test_dihedral_gives_eight_distinct_symmetries():
    x = torch.arange(16.0).view(1, 1, 4, 4)
    outs = [augment.dihedral(x, k) for k in range(8)]
    assert len({tuple(o.flatten().tolist()) for o in outs}) == 8
    assert torch.equal(outs[0], x)


def test_dihedral_is_a_group():
    """Composing any two symmetries gives another one of the eight."""
    x = torch.arange(16.0).view(1, 1, 4, 4)
    all8 = {tuple(augment.dihedral(x, k).flatten().tolist()) for k in range(8)}
    for a in range(8):
        for b in range(8):
            y = augment.dihedral(augment.dihedral(x, a), b)
            assert tuple(y.flatten().tolist()) in all8


def test_random_dihedral_uses_each_symmetry():
    x = torch.arange(16.0).view(1, 1, 4, 4).expand(400, 1, 4, 4)
    out = augment.random_dihedral(x, torch.Generator().manual_seed(0))
    seen = {tuple(o.flatten().tolist()) for o in out}
    assert len(seen) == 8


# --- HED ---


def test_hed_roundtrip():
    x = images()
    assert torch.allclose(augment.hed_to_rgb(augment.rgb_to_hed(x)), x, rtol=1e-12, atol=1e-12)


def test_pure_haematoxylin():
    """RGB = exp(-h_vector) is exactly one unit of haematoxylin and nothing else."""
    rgb = torch.exp(-augment.RGB_FROM_HED[0]).view(1, 3, 1, 1)
    s = augment.rgb_to_hed(rgb).flatten()
    assert torch.allclose(s, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), atol=1e-12)


def test_white_is_no_stain():
    s = augment.rgb_to_hed(torch.ones(1, 3, 2, 2, dtype=torch.float64))
    assert s.abs().max() < 1e-12


def test_hed_handles_black():
    s = augment.rgb_to_hed(torch.zeros(1, 3, 2, 2, dtype=torch.float64))
    assert torch.isfinite(s).all()


def test_stain_jitter_zero_is_identity():
    x = images()
    y = augment.stain_jitter(x, torch.Generator().manual_seed(0), sigma=0, bias=0)
    assert torch.allclose(x, y, rtol=1e-12, atol=1e-12)


def test_stain_jitter_scales_stains_per_image():
    """Stain channels change by s * a + b with one (a, b) per image and channel."""
    x = images()
    g = torch.Generator().manual_seed(0)
    s0, s1 = augment.rgb_to_hed(x), augment.rgb_to_hed(augment.stain_jitter(x, g))
    for i in range(len(x)):
        for c in range(3):
            A = torch.stack([s0[i, c].flatten(), torch.ones(16 * 16, dtype=torch.float64)], 1)
            coef = torch.linalg.lstsq(A, s1[i, c].flatten()[:, None]).solution.flatten()
            assert torch.allclose(A @ coef, s1[i, c].flatten(), atol=1e-10)
            assert abs(coef[0] - 1) <= 0.05 and abs(coef[1]) <= 0.05
    assert not torch.allclose(s0, s1)


# --- Blur, brightness, the whole pipeline ---


def test_blur_zero_sigma_is_identity():
    x = images()
    assert torch.allclose(augment.gaussian_blur(x, torch.zeros(4)), x, rtol=1e-12, atol=1e-12)


def test_blur_keeps_constant_images_and_smooths():
    c = torch.full((2, 3, 8, 8), 0.3, dtype=torch.float64)
    assert torch.allclose(augment.gaussian_blur(c, torch.ones(2)), c, atol=1e-12)
    x = images(B=2)
    y = augment.gaussian_blur(x, torch.tensor([0.0, 1.0], dtype=torch.float64))
    assert torch.allclose(y[0], x[0], atol=1e-12)
    assert y[1].std() < x[1].std()


def test_brightness_contrast_bounds():
    x = images()
    y = augment.brightness_contrast(x, torch.Generator().manual_seed(0))
    shift = (y.mean(dim=(1, 2, 3)) - x.mean(dim=(1, 2, 3))).abs()
    assert (shift <= 0.1 + 1e-12).all()


def test_augment_range_dtype_and_reproducibility():
    x = images().float()
    a = augment.augment(x, torch.Generator().manual_seed(1))
    b = augment.augment(x, torch.Generator().manual_seed(1))
    assert a.dtype == torch.float32 and a.shape == x.shape
    assert a.min() >= 0 and a.max() <= 1
    assert torch.equal(a, b)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs mps")
def test_augment_mps_matches_cpu():
    x = images().float()
    cpu = augment.augment(x, torch.Generator().manual_seed(1))
    mps = augment.augment(x.to("mps"), torch.Generator().manual_seed(1)).cpu()
    assert torch.allclose(cpu, mps, atol=1e-4)


@pytest.mark.parametrize("k", range(8))
def test_dihedral_points_follow_pixels(k):
    """A lone bright pixel and the point at its centre end up in the same place."""
    size, rows, cols = 12, [1, 7, 10], [3, 0, 9]
    x = torch.zeros(1, 3, size, size)
    x[0, :, rows, cols] = 1
    pts = torch.tensor([[c + 0.5, r + 0.5] for r, c in zip(rows, cols)])
    y = augment.dihedral(x, k)[0, 0]
    moved = augment.dihedral_points(pts, k, size)
    for px, py in moved.tolist():
        assert y[int(py), int(px)] == 1
    assert int(y.sum()) == len(rows)


def test_augment_uses_given_symmetries():
    x = torch.rand(8, 3, 16, 16) * 0.5 + 0.25  # no clamping
    ks = torch.arange(8)
    out = augment.augment(x, torch.Generator().manual_seed(0), ks=ks, hed=0, max_blur=0)
    ref = torch.stack([augment.dihedral(x[i:i + 1], i)[0] for i in range(8)])
    m = ref.mean(dim=(1, 2, 3), keepdim=True)
    # brightness/contrast is affine per image, so the correlation with the reference is 1
    a, b = (out - out.mean((1, 2, 3), keepdim=True)).flatten(1), (ref - m).flatten(1)
    corr = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
    assert torch.allclose(corr, torch.ones(8), atol=1e-4)


def test_augment_hed_strength_bounds_stain_change():
    x = images()
    g = torch.Generator().manual_seed(0)
    s0 = augment.rgb_to_hed(x)
    s1 = augment.rgb_to_hed(augment.stain_jitter(x, g, sigma=0.3, bias=0.3))
    for i in range(len(x)):
        for c in range(3):
            A = torch.stack([s0[i, c].flatten(), torch.ones(16 * 16, dtype=torch.float64)], 1)
            coef = torch.linalg.lstsq(A, s1[i, c].flatten()[:, None]).solution.flatten()
            assert abs(coef[0] - 1) <= 0.3 + 1e-9 and abs(coef[1]) <= 0.3 + 1e-9
