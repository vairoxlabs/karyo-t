"""CenterNet-style point detection on a stride-8 grid.

Cell (row, col) of the stride-s grid covers pixels y in [s row, s row + s), x in
[s col, s col + s). A point (x, y) = (column, row) in window pixels lives in cell
(floor(y / s), floor(x / s)) with sub-cell offset (x / s - col, y / s - row) in [0, 1)^2;
decoding inverts this exactly: x = (col + ox) * s, y = (row + oy) * s. Heatmaps are
(B, 1, H/s, W/s), offsets (B, 2, H/s, W/s) with channels x then y. The heatmap Gaussian has
std SIGMA cells (16 px, 4 µm at 0.25 µm/px).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from karyo.nn.layers import gelu

STRIDE = 8
SIGMA = 2.0        # heatmap Gaussian, in stride-8 cells
PRIOR = 0.01       # initial heatmap probability (RetinaNet prior)
ALPHA, BETA = 2, 4
HIDDEN = 128       # width of the 3 x 3 convolution in each head


class CNNNeck(nn.Module):
    """The ResNet's stride-8 map, flattened (B, N, c) -> (B, c, H/8, W/8). No parameters."""

    def forward(self, f, grid):
        B, _, c = f["patches"].shape
        return f["patches"].transpose(1, 2).reshape(B, c, *grid)


class Head(nn.Module):
    """3 x 3 convolution, GELU, 1 x 1 convolution."""

    def __init__(self, c_in, c_out, hidden=HIDDEN):
        super().__init__()
        self.conv = nn.Conv2d(c_in, hidden, 3, padding=1)
        self.out = nn.Conv2d(hidden, c_out, 1)

    def forward(self, x):
        return self.out(gelu(self.conv(x)))


class Detector(nn.Module):
    """Images (B, 3, H, W) -> (heatmap logits (B, 1, H/8, W/8), offsets (B, 2, H/8, W/8)).

    backbone.features(x) gives {"patches": (B, N, c), ...} row-major over its grid, whose
    stride (16 for the ViT, 8 for the ResNet) is backbone_stride. neck(features, grid)
    returns `channels` maps at stride 8; default: CNNNeck. A neck with a `levels` attribute
    gets those blocks' tokens (karyo.nn.neck). Offsets are sigmoids, in (0, 1). The heatmap
    bias starts at -log((1 - PRIOR) / PRIOR).
    """

    def __init__(self, backbone, channels, backbone_stride, neck=None):
        super().__init__()
        assert backbone_stride in (8, 16)
        assert neck is not None or backbone_stride == 8, "the ViT needs a neck"
        self.backbone, self.backbone_stride = backbone, backbone_stride
        self.neck = neck if neck is not None else CNNNeck()
        self.stride = STRIDE
        self.heatmap = Head(channels, 1)
        self.offset = Head(channels, 2)
        with torch.no_grad():
            self.heatmap.out.bias.fill_(-math.log((1 - PRIOR) / PRIOR))

    def forward(self, x):
        H, W = x.shape[-2:]
        s = self.backbone_stride
        levels = getattr(self.neck, "levels", ())
        f = self.backbone.features(x, levels=levels) if levels else self.backbone.features(x)
        f = self.neck(f, (H // s, W // s))
        return self.heatmap(f), self.offset(f).sigmoid()


def render_targets(points, grid, stride=STRIDE, sigma=SIGMA):
    """Targets for a batch. points: list of B (n_i, 2) tensors in window pixels.

    Returns (heatmap (B, 1, gh, gw): a Gaussian of std sigma cells around each point's cell,
    the maximum where they overlap, exactly 1 at the cell itself; offsets (B, 2, gh, gw) and
    mask (B, 1, gh, gw), set at those cells only). Points outside the window are ignored.
    """
    gh, gw = grid
    B = len(points)
    device = points[0].device if B else "cpu"
    heat = torch.zeros(B, 1, gh, gw, device=device)
    offset = torch.zeros(B, 2, gh, gw, device=device)
    mask = torch.zeros(B, 1, gh, gw, device=device)
    rows = torch.arange(gh, device=device, dtype=torch.float32)[:, None]
    cols = torch.arange(gw, device=device, dtype=torch.float32)[None, :]
    for b, p in enumerate(points):
        if len(p) == 0:
            continue
        cell = p.float() / stride
        cx, cy = cell[:, 0].floor(), cell[:, 1].floor()
        inside = (cx >= 0) & (cx < gw) & (cy >= 0) & (cy < gh)
        cell, cx, cy = cell[inside], cx[inside], cy[inside]
        if len(cell) == 0:
            continue
        g = torch.exp(-((rows[None] - cy[:, None, None]) ** 2 + (cols[None] - cx[:, None, None]) ** 2)
                      / (2 * sigma ** 2))
        heat[b, 0] = g.amax(0)
        r, c = cy.long(), cx.long()
        offset[b, 0, r, c] = cell[:, 0] - cx
        offset[b, 1, r, c] = cell[:, 1] - cy
        mask[b, 0, r, c] = 1
    return heat, offset, mask


def focal_loss(logits, target, alpha=ALPHA, beta=BETA):
    """CenterNet focal loss (eq. 1), in float32.

    -(1/n) sum[(1-p)^a log p at y = 1; (1-y)^b p^a log(1-p) elsewhere], n = number of y = 1
    cells, clamped to at least 1 so a batch without mitoses is finite.
    """
    logits, target = logits.float(), target.float()
    pos = target == 1
    p = logits.sigmoid()
    log_p, log_1mp = F.logsigmoid(logits), F.logsigmoid(-logits)
    pos_term = torch.where(pos, (1 - p) ** alpha * log_p, 0).sum()
    neg_term = torch.where(pos, 0, (1 - target) ** beta * p ** alpha * log_1mp).sum()
    return -(pos_term + neg_term) / pos.sum().clamp_min(1)


def offset_loss(pred, target, mask):
    """L1 on both offset channels at the point cells, summed over x and y, mean over points."""
    m = mask.float()
    return ((pred.float() - target).abs() * m).sum() / m.sum().clamp_min(1)


def decode(heat_logits, offsets, threshold, stride=STRIDE):
    """Peaks: cells whose probability is the maximum of their 3 x 3 neighbourhood and at
    least threshold. Returns a list of B (points (n, 2) in window pixels, scores (n,)),
    float32 on the CPU."""
    p = heat_logits.float().sigmoid()
    peak = (p == F.max_pool2d(p, 3, stride=1, padding=1)) & (p >= threshold)
    out = []
    for b in range(len(p)):
        _, r, c = torch.nonzero(peak[b], as_tuple=True)
        ox, oy = offsets[b, 0, r, c].float(), offsets[b, 1, r, c].float()
        pts = torch.stack([(c + ox) * stride, (r + oy) * stride], dim=1)
        out.append((pts.cpu(), p[b, 0, r, c].cpu()))
    return out
