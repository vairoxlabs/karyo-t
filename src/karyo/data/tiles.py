"""Tissue tiles: the index that training windows are centred in (a third of them), and
memory-mapped access to the region images.

The index lists the top-left corner of every SOURCE x SOURCE tile on a TILE-px grid that is
mostly tissue, for every CSV "train" case of every tumour (scripts/prepare_data.py). One index
serves every fold: which cases a run may use is decided at load time, by case id, and checked
by assert_no_leak. Corners are (x, y) = (column, row), in pixels at native resolution.
"""

import numpy as np
import tifffile

from karyo.data import midog

SOURCE = 320       # tile side (px)
TILE = 224         # grid stride (px)
MIN_TISSUE = 0.5   # fraction of tissue pixels a tile needs
STEP = 8           # tissue mask subsampling (px)
DERIVED = midog.DATA / "derived"
INDEX = DERIVED / "tiles320.npz"
RGB = DERIVED / "rgb"  # uncompressed copies of the LZW-compressed images


def open_rgb(case_id):
    """(H, W, 3) uint8, memory-mapped: the TIFF itself, or its uncompressed copy."""
    path = midog.ROOT / "images" / f"{case_id:03d}.tiff"
    with tifffile.TiffFile(path) as tif:
        mappable = tif.pages[0].is_memmappable
    if mappable:
        return tifffile.memmap(path)[..., :3]
    return np.load(RGB / f"{case_id:03d}.npy", mmap_mode="r")


def ensure_rgb(case_id):
    """Write the uncompressed copy of a non-memory-mappable (LZW) image, once."""
    path = midog.ROOT / "images" / f"{case_id:03d}.tiff"
    with tifffile.TiffFile(path) as tif:
        if tif.pages[0].is_memmappable:
            return
    out = RGB / f"{case_id:03d}.npy"
    if not out.exists():
        RGB.mkdir(parents=True, exist_ok=True)
        np.save(out, np.ascontiguousarray(midog.read_image(case_id)))


def tile_corners(image):
    """(n, 2) int (x, y) top-left corners of the tissue tiles of one image.

    Corners sit on a TILE grid; each tile lies fully inside the image and has at least
    MIN_TISSUE tissue pixels (mean RGB below midog.GLASS), judged on every STEP-th pixel.
    """
    h, w = image.shape[:2]
    tissue = np.asarray(image[::STEP, ::STEP]).mean(axis=2) < midog.GLASS
    s = SOURCE // STEP
    corners = []
    for y in range(0, h - SOURCE + 1, TILE):
        for x in range(0, w - SOURCE + 1, TILE):
            if tissue[y // STEP:y // STEP + s, x // STEP:x // STEP + s].mean() >= MIN_TISSUE:
                corners.append((x, y))
    return np.array(corners, dtype=np.int64).reshape(-1, 2)


def load_index(case_ids, path=INDEX):
    """(case_ids (n,), corners (n, 2)) of the indexed tiles of the given cases only."""
    z = np.load(path)
    keep = np.isin(z["case_ids"], list(case_ids))
    return z["case_ids"][keep], z["corners"][keep]


def assert_no_leak(tile_case_ids, cases, held_out):
    """No tile comes from a held-out-tumour case, by case id."""
    held = {i for i, c in cases.items() if c["tumor"] == held_out}
    leaked = held & set(np.unique(tile_case_ids).tolist())
    assert not leaked, f"{len(leaked)} held-out {held_out!r} cases in the training set"
