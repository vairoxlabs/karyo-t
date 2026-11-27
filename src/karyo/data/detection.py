"""Windows for point detection: training windows sampled from whole regions, and the
sliding-window grid that covers a whole region at inference.

Points are (x, y) = (column, row), in pixels at the image's native resolution; window points
are relative to the window's top-left corner.
"""

from functools import cache

import numpy as np
import tifffile
import torch

from karyo.data import midog, tiles

MF, IMPOSTER = 0, 1  # midog.load_points labels


def fold(held_out, cases=None):
    """(cases, {"train", "val", "test": case ids}) for leaving held_out out (midog.split_cases)."""
    cases = cases or midog.load_cases()
    train, val, test = midog.split_cases(cases, held_out)
    return cases, {"train": train, "val": val, "test": test}


def assert_excluded(case_ids, cases, domains):
    """None of case_ids belongs to any of domains (tumour names), by case id."""
    bad = [c for c in case_ids if cases[c]["tumor"] in domains]
    assert not bad, f"{len(bad)} cases of {sorted(domains)} where they must not be: {bad[:5]}"


@cache
def microns_per_pixel(case_id):
    """µm per pixel from the TIFF's XResolution (pixels per ResolutionUnit: 2 inch, 3 cm)."""
    with tifffile.TiffFile(midog.ROOT / "images" / f"{case_id:03d}.tiff") as tif:
        tags = tif.pages[0].tags
        num, den = tags["XResolution"].value
        unit = int(tags["ResolutionUnit"].value)
    per_unit = {2: 25_400.0, 3: 10_000.0}[unit]  # µm per inch, per cm
    return per_unit * den / num


def mitoses(case_ids):
    """{case: (m, 2) mitotic-figure points}."""
    return {c: p[l == MF] for c, (p, l) in midog.load_points(case_ids).items()}


class Windows(torch.utils.data.Dataset):
    """Training windows drawn on the fly: item i is window i of the run, a function of
    (seed, i) only, so it is the same whatever the loader workers.

    Item i is centred near a random mitosis, a random imposter, or a random tissue point
    (kind i % 3); the case is drawn uniformly among the training cases that have one. Tissue
    points are uniform in the tissue tiles (karyo.data.tiles). mined: {case: (n, 2) points},
    the model's own false positives (karyo.data.sampling); if given, kind i % 4 == 3 is
    centred on one of them, so they are a quarter of the windows. Every centre is jittered by
    up to ±size/4 per axis and the window is shifted to lie inside the image.
    Returns (uint8 (size, size, 3), float32 (n, 2) mitosis points in window pixels).
    """

    def __init__(self, case_ids, cases, held_out, size=512, length=5000, seed=0, mined=None):
        tiles.assert_no_leak(np.asarray(case_ids), cases, held_out)
        self.size, self.length, self.seed = size, length, seed
        pts = midog.load_points(case_ids)
        self.points = {c: p[l == MF] for c, (p, l) in pts.items()}
        self.by_kind = [sorted(c for c in case_ids if (pts[c][1] == lab).any())
                        for lab in (MF, IMPOSTER)]
        self.anchors = {c: [p[l == lab] for lab in (MF, IMPOSTER)] for c, (p, l) in pts.items()}
        tile_cases, corners = tiles.load_index(case_ids)
        self.tiles = {c: corners[tile_cases == c] for c in case_ids}
        self.by_kind.append(sorted(c for c in case_ids if len(self.tiles[c])))
        if mined is not None:
            assert set(mined) <= set(case_ids), "mined negatives from a case that is not training"
            for c, m in mined.items():
                self.anchors[c].append(np.asarray(m, dtype=np.float64).reshape(-1, 2))
            self.by_kind.append(sorted(c for c, m in mined.items() if len(m)))
        self.kinds = [k for k, cs in enumerate(self.by_kind) if cs]  # item i is kind kinds[i % n]
        self.n_kinds = len(self.kinds)
        assert self.n_kinds, "no case to draw a window from"
        self.images = {}

    def __len__(self):
        return self.length

    def image(self, c):
        if c not in self.images:
            self.images[c] = tiles.open_rgb(c)
        return self.images[c]

    def centre(self, i, rng):
        """(case, x, y) of item i before jitter."""
        kind = self.kinds[i % self.n_kinds]
        c = int(rng.choice(self.by_kind[kind]))
        if kind == 2:
            x, y = self.tiles[c][rng.integers(len(self.tiles[c]))] + rng.uniform(0, tiles.SOURCE, 2)
        else:
            a = self.anchors[c][{0: 0, 1: 1, 3: 2}[kind]]  # mitoses, imposters, mined
            x, y = a[rng.integers(len(a))]
        return c, x, y

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        c, x, y = self.centre(i, rng)
        h, w = self.image(c).shape[:2]
        s = self.size
        x, y = np.array([x, y]) + rng.uniform(-s / 4, s / 4, 2)
        assert s <= min(h, w), f"case {c}: image {w} x {h} is smaller than the window {s}"
        x0 = int(np.clip(round(x - s / 2), 0, w - s))
        y0 = int(np.clip(round(y - s / 2), 0, h - s))
        window = np.ascontiguousarray(self.image(c)[y0:y0 + s, x0:x0 + s])
        p = self.points[c] - (x0, y0)
        p = p[(p[:, 0] >= 0) & (p[:, 0] < s) & (p[:, 1] >= 0) & (p[:, 1] < s)]
        return torch.from_numpy(window), torch.from_numpy(p.astype(np.float32))

    def __getstate__(self):  # images are opened lazily in each worker
        return self.__dict__ | {"images": {}}


def collate(items):
    """(uint8 (B, S, S, 3), [float32 (n_i, 2)])."""
    return torch.stack([w for w, _ in items]), [p for _, p in items]


def window_starts(length, size, overlap):
    """Window starts along one axis: every size - overlap px, plus one flush with the end."""
    assert length >= size, f"image side {length} is smaller than the window {size}"
    return sorted({0, *range(0, length - size + 1, size - overlap), length - size})


def window_grid(height, width, size=512, overlap=64):
    """[(x0, y0)] top-left corners of the windows covering a height x width image."""
    return [(x0, y0) for y0 in window_starts(height, size, overlap)
            for x0 in window_starts(width, size, overlap)]


class RegionWindows(torch.utils.data.Dataset):
    """Every window of every image, for whole-image inference.

    Item: (uint8 (size, size, 3), image id, x0, y0, image height, image width).
    open_rgb: image id -> (H, W, 3) uint8 image (default: the MIDOG++ regions).
    """

    def __init__(self, ids, size=512, overlap=64, open_rgb=tiles.open_rgb):
        self.size, self.items, self.images, self.open_rgb = size, [], {}, open_rgb
        for c in ids:
            h, w = open_rgb(c).shape[:2]
            self.items += [(c, x0, y0, h, w) for x0, y0 in window_grid(h, w, size, overlap)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, x0, y0, h, w = self.items[i]
        if c not in self.images:
            self.images[c] = self.open_rgb(c)
        s = self.size
        window = np.ascontiguousarray(self.images[c][y0:y0 + s, x0:x0 + s])
        return torch.from_numpy(window), c, x0, y0, h, w

    def __getstate__(self):
        return self.__dict__ | {"images": {}}
