"""Histology augmentation on batches: dihedral group, HED stain jitter, brightness and
contrast, Gaussian blur.

Every function takes float images (B, 3, H, W) in [0, 1] RGB on any device
and a CPU torch.Generator. Random parameters are drawn on the CPU and moved
to the images' device, so a run is reproducible whatever the device.
"""


import torch
import torch.nn.functional as F

# Ruifrok & Johnston (2001) stain vectors, rows H, E, DAB, as in skimage.color.
# Optical density (row vector) = stains @ RGB_FROM_HED.
RGB_FROM_HED = torch.tensor([[0.65, 0.70, 0.29],
                             [0.07, 0.99, 0.11],
                             [0.27, 0.57, 0.78]], dtype=torch.float64)
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)
EPS = 1e-6  # smallest intensity, so log(0) never happens


def dihedral(x, k):
    """The k-th of the 8 symmetries of a square, k in 0..7: rotate by k % 4
    quarter turns (counter-clockwise), then, if k >= 4, flip left-right."""
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return x.flip(-1) if k >= 4 else x


def dihedral_points(points, k, size):
    """Points (n, 2) tensor, (x, y) = (column, row) in a size x size image, moved as
    dihedral(image, k) moves the pixels. Continuous coordinates: pixel (r, c)
    covers [c, c + 1) x [r, r + 1). A quarter turn maps (x, y) -> (y, size - x);
    the flip maps x -> size - x."""
    x, y = points[:, 0], points[:, 1]
    for _ in range(k % 4):
        x, y = y, size - x
    if k >= 4:
        x = size - x
    return torch.stack([x, y], dim=1)


def random_dihedral(x, g, ks=None):
    """Each image gets one of the 8 symmetries, uniformly at random, or ks[i] if given
    (so the caller can move label points with dihedral_points)."""
    if ks is None:
        ks = torch.randint(0, 8, (len(x),), generator=g)
    ks = ks.to(x.device)
    out = torch.empty_like(x)
    for k in range(8):
        idx = ks == k
        out[idx] = dihedral(x[idx], k)
    return out


def rgb_to_hed(x):
    """(B, 3, H, W) RGB in [0, 1] -> stain concentrations (B, 3, H, W): H, E, DAB.

    Not clipped at 0 (skimage's rgb2hed is), so hed_to_rgb inverts it exactly.
    """
    od = -torch.log(x.clamp_min(EPS))
    return torch.einsum("bchw,cs->bshw", od, HED_FROM_RGB.to(x))


def hed_to_rgb(s):
    """Inverse of rgb_to_hed. Not clipped: callers clamp to [0, 1] when done."""
    od = torch.einsum("bshw,sc->bchw", s, RGB_FROM_HED.to(s))
    return torch.exp(-od)


def stain_jitter(x, g, sigma=0.05, bias=0.05):
    """Tellez et al. (2019) HED jitter: each stain channel s -> s * a + b per image,
    a ~ U(1 - sigma, 1 + sigma), b ~ U(-bias, bias)."""
    B = len(x)
    a = 1 + (2 * torch.rand(B, 3, 1, 1, generator=g) - 1) * sigma
    b = (2 * torch.rand(B, 3, 1, 1, generator=g) - 1) * bias
    s = rgb_to_hed(x)
    return hed_to_rgb(s * a.to(s) + b.to(s))


def brightness_contrast(x, g, brightness=0.1, contrast=0.1):
    """x -> (x - m) * c + m + b per image, m the image mean, c ~ U(1 ± contrast),
    b ~ U(± brightness)."""
    B = len(x)
    c = (1 + (2 * torch.rand(B, 1, 1, 1, generator=g) - 1) * contrast).to(x)
    b = ((2 * torch.rand(B, 1, 1, 1, generator=g) - 1) * brightness).to(x)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return (x - m) * c + m + b


def gaussian_blur(x, sigma, radius=2):
    """Per-image Gaussian blur, sigma: (B,) in pixels (0 = unchanged).
    Reflect padding, (2 radius + 1)^2 kernel."""
    B, C, H, W = x.shape
    t = torch.arange(-radius, radius + 1, dtype=torch.float64)
    s = sigma.to(torch.float64).clamp_min(1e-6)[:, None]
    k1 = torch.exp(-t ** 2 / (2 * s ** 2))
    k1 = k1 / k1.sum(dim=1, keepdim=True)                      # (B, 2r+1)
    k2 = (k1[:, :, None] * k1[:, None, :]).to(x)                # (B, 2r+1, 2r+1)
    weight = k2.repeat_interleave(C, dim=0)[:, None]            # (B*C, 1, 2r+1, 2r+1)
    xp = F.pad(x.reshape(1, B * C, H, W), (radius,) * 4, mode="reflect")
    return F.conv2d(xp, weight, groups=B * C).view(B, C, H, W)


def augment(x, g, ks=None, hed=0.05, max_blur=1.0):
    """The training augmentation, in this order: one of the 8 symmetries of the square (ks:
    (B,) symmetries to use instead of drawing them, so the caller can move the label points
    with dihedral_points); HED jitter of strength hed (scale U(1 ± hed), shift U(± hed) per
    stain); brightness and contrast ± 0.1; Gaussian blur with sigma ~ U(0, max_blur) px;
    clamped to [0, 1]."""
    x = random_dihedral(x, g, ks)
    x = stain_jitter(x, g, sigma=hed, bias=hed)
    x = brightness_contrast(x, g)
    x = gaussian_blur(x, torch.rand(len(x), generator=g) * max_blur)
    return x.clamp(0, 1)
