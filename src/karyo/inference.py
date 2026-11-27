"""Whole-image detection with a sliding window.

Points are (x, y) = (column, row), in pixels at the image's native resolution.
"""

import numpy as np
import torch

from karyo.data import detection, tiles
from karyo.eval import metrics
from karyo.nn.heads import decode

FLOOR = 0.01  # detections below this score are never kept (the lowest threshold swept)


def normalise(x_u8, device, mean, std):
    """uint8 (B, S, S, 3) -> float (B, 3, S, S) on device, in [0, 1] (mean/std None) or
    normalised."""
    x = x_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    return x if mean is None else (x - mean) / std


@torch.no_grad()
def infer(model, ids, device, mean, std, size=512, overlap=64, batch=16, floor=FLOOR,
          open_rgb=tiles.open_rgb, amp=torch.bfloat16):
    """Whole-image detections: {id: (points (n, 2) image pixels, scores (n,))}, every peak
    above floor. Windows of size px overlap by `overlap` px; detections within
    metrics.EDGE px of an inner window edge are dropped and detections closer than
    metrics.MERGE px are merged. The last batch is padded, so a compiled model sees one input
    shape. open_rgb: id -> (H, W, 3) uint8 image (default: the MIDOG++ regions), each side at
    least `size`. amp: autocast dtype, None = full precision."""
    was_training = model.training
    model.eval()
    loader = torch.utils.data.DataLoader(detection.RegionWindows(ids, size, overlap, open_rgb),
                                         batch_size=batch)
    parts = {c: ([], []) for c in ids}
    for w, cs, x0s, y0s, hs, ws in loader:
        n = len(w)
        if n < batch:
            w = torch.cat([w, w[:1].expand(batch - n, -1, -1, -1)])
        with torch.autocast(device.type, dtype=amp or torch.bfloat16, enabled=amp is not None):
            heat, off = model(normalise(w, device, mean, std))
        dets = [(p.numpy(), s.numpy()) for p, s in decode(heat[:n], off[:n], floor, model.stride)]
        for (p, s), c, x0, y0, h, wd in zip(dets, cs.tolist(), x0s.tolist(), y0s.tolist(), hs.tolist(),
                                            ws.tolist()):
            p, s = np.asarray(p, dtype=np.float64).reshape(-1, 2), np.asarray(s, dtype=np.float64)
            keep = metrics.keep_inner(p, x0, y0, size, h, wd)
            parts[c][0].append(p[keep] + (x0, y0))
            parts[c][1].append(s[keep])
    model.train(was_training)
    return {c: metrics.merge_close(np.concatenate(p).reshape(-1, 2), np.concatenate(s))
            for c, (p, s) in parts.items()}
