import numpy as np
import pytest
import torch

from karyo.data import detection, midog, tiles
from karyo.eval.metrics import keep_inner

HAVE_DATA = (midog.ROOT / "datasets_xvalidation.csv").exists() and tiles.INDEX.exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="MIDOG++ not downloaded and prepared")


@needs_data
@pytest.mark.parametrize("case, um", [(1, 0.2274), (300, 0.2533), (505, 0.2274)])
def test_microns_per_pixel(case, um):
    """Case 1: 111,676 px/inch; 300: 100,276 px/inch; 505 (LZW) stores px/cm."""
    assert detection.microns_per_pixel(case) == pytest.approx(um, abs=1e-4)


@pytest.mark.parametrize("h, w", [(5412, 7215), (512, 512), (1000, 3000)])
def test_window_grid_covers_and_kept_areas_tile(h, w):
    grid = detection.window_grid(h, w, 512, 64)
    assert all(0 <= x0 <= w - 512 and 0 <= y0 <= h - 512 for x0, y0 in grid)
    # every pixel, on a 7 px lattice, is kept by at least one window
    ys, xs = np.mgrid[0:h:7, 0:w:7]
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
    kept = np.zeros(len(pts), dtype=bool)
    for x0, y0 in grid:
        local = pts - (x0, y0)
        inside = (local >= 0).all(1) & (local < 512).all(1)
        kept[inside] |= keep_inner(local[inside], x0, y0, 512, h, w)
    assert kept.all()


@pytest.fixture(scope="module")
def windows():
    cases, split = detection.fold("canine lymphoma")
    return detection.Windows(split["train"], cases, "canine lymphoma", size=256, length=30)


@needs_data
def test_windows_are_deterministic_and_well_formed(windows):
    for i in range(len(windows)):
        w, p = windows[i]
        assert w.shape == (256, 256, 3) and w.dtype == torch.uint8
        assert ((p >= 0) & (p < 256)).all()
        if i % 3 == 0:  # centred near a mitosis, jitter <= 1/4 window: it is inside
            assert len(p) >= 1
    w0, p0 = windows[4]
    w1, p1 = windows[4]
    assert (w0 == w1).all() and (p0 == p1).all()


@needs_data
def test_window_points_are_mitoses_of_that_window(windows):
    """Re-derive the window of item 0 and check its points against the case's labels."""
    rng = np.random.default_rng([windows.seed, 0])
    c, x, y = windows.centre(0, rng)
    img = windows.image(c)
    x, y = np.array([x, y]) + rng.uniform(-64, 64, 2)
    x0 = int(np.clip(round(x - 128), 0, img.shape[1] - 256))
    y0 = int(np.clip(round(y - 128), 0, img.shape[0] - 256))
    w, p = windows[0]
    assert (w.numpy() == img[y0:y0 + 256, x0:x0 + 256]).all()
    pts, labels = midog.load_points([c])[c]
    mf = pts[labels == 0] - (x0, y0)
    mf = mf[((mf >= 0) & (mf < 256)).all(1)]
    assert np.allclose(np.sort(p.numpy(), 0), np.sort(mf, 0))


@needs_data
def test_sampler_rejects_held_out_cases():
    cases, split = detection.fold("canine lymphoma")
    with pytest.raises(AssertionError):
        detection.Windows(split["train"] + split["test"][:1], cases, "canine lymphoma")


@needs_data
def test_mined_bucket_is_every_fourth_window():
    cases, split = detection.fold("canine lymphoma")
    train = split["train"]
    rng = np.random.default_rng(0)
    mined = {}
    for c in train[:5]:
        h, w = detection.tiles.open_rgb(c).shape[:2]
        mined[c] = np.stack([rng.uniform(300, w - 300, 3), rng.uniform(300, h - 300, 3)], 1)
    ds = detection.Windows(train, cases, "canine lymphoma", size=256, length=16, mined=mined)
    assert ds.n_kinds == 4
    for i in range(3, 16, 4):
        c, x, y = ds.centre(i, np.random.default_rng([ds.seed, i]))
        assert c in mined and np.isclose(np.hypot(*(mined[c] - (x, y)).T).min(), 0)
    with pytest.raises(AssertionError):
        detection.Windows(train, cases, "canine lymphoma", mined={split["val"][0]: np.zeros((1, 2))})


@needs_data
def test_a_kind_without_cases_is_skipped():
    cases, split = detection.fold("canine lymphoma")
    pts = midog.load_points(split["train"])
    c = next(c for c in split["train"] if not (pts[c][1] == detection.MF).any())
    w = detection.Windows([c], cases, "canine lymphoma", size=256, length=6)
    assert 0 not in w.kinds and w.n_kinds == len(w.kinds) >= 1
    assert all(len(w[i][1]) == 0 for i in range(6))  # no mitosis anywhere in that case


@needs_data
def test_kinds_unchanged_when_every_kind_has_cases(windows):
    assert windows.kinds == [0, 1, 2] and windows.n_kinds == 3
