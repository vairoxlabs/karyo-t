import numpy as np
import torch
from torch import nn

from karyo.inference import infer


class BrightSpot(nn.Module):
    """A stand-in detector: the heatmap is high at the stride-8 cell holding the brightest
    pixel of the window's first channel, with the offset of that pixel inside its cell."""

    stride = 8

    def forward(self, x):
        B, _, H, W = x.shape
        heat = torch.full((B, 1, H // 8, W // 8), -10.0)
        off = torch.zeros(B, 2, H // 8, W // 8)
        for b in range(B):
            i = int(x[b, 0].argmax())
            r, c = divmod(i, W)
            if x[b, 0, r, c] > 0.5:
                heat[b, 0, r // 8, c // 8] = 10.0
                off[b, 0, r // 8, c // 8] = (c % 8 + 0.5) / 8
                off[b, 1, r // 8, c // 8] = (r % 8 + 0.5) / 8
        return heat, off


def test_one_spot_is_found_once_at_its_position():
    """A bright pixel seen by several overlapping windows gives one detection, at the pixel,
    in image coordinates."""
    image = np.zeros((1100, 1300, 3), dtype=np.uint8)
    for x, y in ((470, 300), (700, 900), (1290, 5)):  # inside window overlaps and at the border
        image[...] = 0
        image[y, x, 0] = 255
        (p, s), = infer(BrightSpot(), [0], torch.device("cpu"), None, None,
                        open_rgb=lambda _: image, amp=None).values()
        assert len(p) == 1 and s[0] > 0.99
        assert np.allclose(p[0], (x + 0.5, y + 0.5), atol=1e-4)


def test_nothing_found_on_a_blank_image():
    image = np.zeros((512, 600, 3), dtype=np.uint8)
    (p, s), = infer(BrightSpot(), [0], torch.device("cpu"), None, None,
                    open_rgb=lambda _: image, amp=None).values()
    assert len(p) == 0 and len(s) == 0
