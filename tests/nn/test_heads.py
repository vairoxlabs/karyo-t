import math

import pytest
import torch

from karyo.nn import models
from karyo.nn.cnn import ResNet
from karyo.nn.heads import PRIOR, STRIDE, Detector, decode, focal_loss, offset_loss, render_targets


def as_logits(heat):
    return torch.logit(heat.clamp(1e-6, 1 - 1e-6))


def test_target_round_trip():
    """Render targets from points, decode the targets, recover every point within 1 px.
    Catches stride, half-cell and x/y errors: the points are far from the diagonal and
    off cell centres."""
    g = torch.Generator().manual_seed(0)
    S = 96
    points = [torch.tensor([[3.2, 70.9], [50.0, 11.5], [90.4, 90.1]]),
              torch.zeros(0, 2),
              torch.rand(5, 2, generator=g) * S]
    heat, off, _ = render_targets(points, (S // STRIDE, S // STRIDE))
    decoded = decode(as_logits(heat), off, threshold=0.99)
    for p, (q, s) in zip(points, decoded):
        assert len(q) == len(p)
        if len(p):
            d = torch.cdist(p, q)
            assert (d.min(1).values < 1).all() and (s > 0.99).all()


def test_targets_peak_exactly_one_at_point_cells():
    heat, off, mask = render_targets([torch.tensor([[20.0, 44.0], [21.0, 45.0], [60.0, 8.0]])],
                                     (8, 10))
    # (20, 44) and (21, 45) share cell (row 5, col 2); (60, 8) is cell (1, 7)
    assert mask.sum() == 2 and mask[0, 0, 5, 2] == 1 and mask[0, 0, 1, 7] == 1
    assert (heat == 1).sum() == 2 and heat.max() == 1
    # Gaussian with sigma 2 cells: one cell away from a peak
    assert heat[0, 0, 5, 3].item() == pytest.approx(math.exp(-1 / 8))
    assert off[0, 0, 1, 7].item() == pytest.approx(60 / 8 - 7)
    assert off[0, 1, 1, 7].item() == pytest.approx(0.0)


def test_focal_loss_without_mitoses_is_finite():
    """n = 0 gives a finite loss and finite gradients."""
    logits = torch.randn(2, 1, 6, 6, requires_grad=True)
    heat, off, mask = render_targets([torch.zeros(0, 2)] * 2, (6, 6))
    loss = focal_loss(logits, heat) + offset_loss(torch.rand(2, 2, 6, 6), off, mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_focal_loss_matches_formula():
    torch.manual_seed(0)
    logits = torch.randn(1, 1, 4, 4, dtype=torch.float64)
    heat, _, _ = render_targets([torch.tensor([[12.0, 20.0]])], (4, 4))
    p, y = logits.sigmoid(), heat.double()
    ref = 0.0
    for v, t in zip(p.flatten().tolist(), y.flatten().tolist()):
        ref += (1 - v) ** 2 * math.log(v) if t == 1 else (1 - t) ** 4 * v ** 2 * math.log(1 - v)
    assert focal_loss(logits, heat).item() == pytest.approx(-ref, rel=1e-5)


def test_offset_loss_only_at_point_cells():
    _, off, mask = render_targets([torch.tensor([[12.0, 20.0]])], (4, 4))
    pred = torch.full((1, 2, 4, 4), 0.9)
    # target offsets (12/8 - 1, 20/8 - 2) = (0.5, 0.5): |0.9 - 0.5| * 2
    assert offset_loss(pred, off, mask).item() == pytest.approx(0.8)


@pytest.mark.parametrize("build", [models.karyo_t, models.cnn])
def test_detector_shapes_and_prior(build):
    det = build().eval()
    with torch.no_grad():
        heat, off = det(torch.randn(2, 3, 64, 96))
    assert heat.shape == (2, 1, 8, 12) and off.shape == (2, 2, 8, 12)
    assert ((off > 0) & (off < 1)).all()
    assert det.heatmap.out.bias.item() == pytest.approx(math.log(PRIOR / (1 - PRIOR)))


def test_overfit_one_window():
    """One window with three mitoses reaches near-zero loss and three exact detections."""
    torch.manual_seed(0)
    det = Detector(ResNet(widths=(16, 32, 64)), 64, 8)
    x = torch.rand(1, 3, 64, 64)
    pts = [torch.tensor([[10.0, 12.0], [40.0, 20.0], [22.0, 50.0]])]
    heat, off, mask = render_targets(pts, (8, 8))
    opt = torch.optim.Adam(det.parameters(), lr=3e-3)
    first = None
    for _ in range(400):
        h, o = det(x)
        loss = focal_loss(h, heat) + offset_loss(o, off, mask)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    det.eval()
    with torch.no_grad():
        h, o = det(x)
    assert loss.item() < 0.02 * first
    (q, _), = decode(h, o, threshold=0.5)
    assert len(q) == 3
    assert (torch.cdist(pts[0], q).min(1).values < 1).all()
