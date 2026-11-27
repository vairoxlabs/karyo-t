"""MIDOG++ cases, label points and the leave-one-tumour-out split.

Points are (x, y) = (column, row), in pixels at the image's native resolution. The dataset
is read from $KARYO_DATA/MIDOGpp (default: data/MIDOGpp in the repository).
"""

import csv
import json
import os
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

DATA = Path(os.environ.get("KARYO_DATA", Path(__file__).resolve().parents[3] / "data"))
ROOT = DATA / "MIDOGpp"
GLASS = 220        # a pixel whose mean RGB is above this is glass, not tissue
TUMOURS = ("canine cutaneous mast cell tumor", "canine lung cancer", "canine lymphoma",
           "canine soft tissue sarcoma", "human breast cancer", "human melanoma",
           "human neuroendocrine tumor")


def load_cases(path=ROOT / "datasets_xvalidation.csv"):
    """{case id: {"split", "tumor", "scanner"}} from the split CSV, the authority for cases."""
    with open(path, newline="") as f:
        return {int(r["Slide"]): {"split": r["Dataset"], "tumor": r["Tumor"], "scanner": r["Scanner"]}
                for r in csv.DictReader(f, delimiter=";")}


def load_points(case_ids, path=ROOT / "databases" / "MIDOG++.json"):
    """{case id: (points, labels)} for the given cases.

    points: (N, 2) float, (x, y) = bbox centre. labels: (N,) int, 0 = mitotic figure
    (category 1), 1 = imposter (category 2). Images not in case_ids are ignored.
    """
    with open(path) as f:
        annotations = json.load(f)["annotations"]
    found = {i: ([], []) for i in case_ids}
    for a in annotations:
        if a["image_id"] in found:
            x1, y1, x2, y2 = a["bbox"]
            found[a["image_id"]][0].append(((x1 + x2) / 2, (y1 + y2) / 2))
            found[a["image_id"]][1].append(a["category_id"] - 1)
    return {i: (np.array(p, dtype=np.float64).reshape(-1, 2), np.array(l, dtype=np.int64))
            for i, (p, l) in found.items()}


def split_cases(cases, held_out, val_fraction=0.2, seed=0):
    """Leave-one-tumour-out split, by case. Returns (train, val, test) lists of case ids.

    train/val: the CSV's "train" cases of the six training tumours, with val_fraction of each
    tumour's cases moved to val. test: the held-out tumour's "test" cases, and nothing else.
    """
    tumors = {c["tumor"] for c in cases.values()}
    assert held_out in tumors, f"unknown tumour {held_out!r}"
    rng = np.random.default_rng(seed)
    train, val = [], []
    for tumor in sorted(tumors - {held_out}):
        ids = rng.permutation(sorted(i for i, c in cases.items()
                                     if c["tumor"] == tumor and c["split"] == "train"))
        n_val = round(len(ids) * val_fraction)
        val += [int(i) for i in ids[:n_val]]
        train += [int(i) for i in ids[n_val:]]
    test = sorted(i for i, c in cases.items() if c["tumor"] == held_out and c["split"] == "test")

    # The held-out tumour touches only the final measurement
    assert all(cases[i]["tumor"] != held_out for i in train + val)
    assert not set(train) & set(val)
    return train, val, test


def read_image(case_id, images=ROOT / "images"):
    """(H, W, 3) uint8 from the RGBA TIFF. Memory-mapped where possible; the LZW-compressed
    images (505 onwards) are read whole by Pillow."""
    path = images / f"{case_id:03d}.tiff"
    with tifffile.TiffFile(path) as tif:
        mappable = tif.pages[0].is_memmappable
    return (tifffile.memmap(path) if mappable else np.asarray(Image.open(path)))[..., :3]
