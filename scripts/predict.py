"""Detect mitotic figures in your own H&E images.

    python scripts/predict.py weights/karyo-t_canine-lymphoma.pt image1.tif image2.png --out detections.csv

Images must be RGB at about the resolution of MIDOG++ (0.23 to 0.26 µm per pixel, a 40x
scan); other resolutions need resampling first. Images smaller than 512 px on a side are
padded with white. Writes one row per detection, (x, y) = (column, row) in image pixels,
at the checkpoint's threshold unless --threshold is given.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

from karyo.inference import infer
from karyo.nn import models

SIZE = 512


def read_rgb(path):
    """((H', W', 3) uint8 padded with white to at least SIZE px on each side, (H, W) before)."""
    path = Path(path)
    x = tifffile.imread(path) if path.suffix.lower() in (".tif", ".tiff") else \
        np.asarray(Image.open(path).convert("RGB"))
    assert x.ndim == 3 and x.shape[2] >= 3 and x.dtype == np.uint8, f"{path}: not an 8-bit RGB image"
    x = x[..., :3]
    h, w = x.shape[:2]
    if h < SIZE or w < SIZE:
        x = np.pad(x, ((0, max(SIZE - h, 0)), (0, max(SIZE - w, 0)), (0, 0)), constant_values=255)
    return x, (h, w)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("weights")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default="detections.csv")
    ap.add_argument("--threshold", type=float, default=None, help="default: the checkpoint's")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                    "cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    model, ck = models.load(a.weights, device)
    t = ck["threshold"] if a.threshold is None else a.threshold
    with open(a.out, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["image", "x", "y", "score"])
        for path in a.images:
            image, (h, w) = read_rgb(path)
            (p, s), = infer(model, [0], device, ck["mean"].to(device), ck["std"].to(device),
                            open_rgb=lambda _, im=image: im).values()
            keep = (s >= t) & (p[:, 0] < w) & (p[:, 1] < h)  # nothing in the padding
            out.writerows((path, f"{x:.1f}", f"{y:.1f}", f"{v:.3f}") for (x, y), v in zip(p[keep], s[keep]))
            print(f"{path}: {keep.sum()} mitotic figures at threshold {t:.2f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
