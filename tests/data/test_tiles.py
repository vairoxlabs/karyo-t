import numpy as np
import pytest

from karyo.data.tiles import SOURCE, TILE, assert_no_leak, tile_corners


def test_tile_corners_keep_tissue_only():
    # left half tissue (dark), right half glass (white)
    h, w = 2 * TILE + SOURCE, 4 * TILE + SOURCE
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    img[:, :w // 2] = 120
    corners = tile_corners(img)
    assert len(corners)
    # a region is kept iff at least half of it lies left of w // 2
    assert (corners[:, 0] + SOURCE // 2 <= w // 2).all()
    assert (corners[:, 0] + SOURCE <= w).all() and (corners[:, 1] + SOURCE <= h).all()
    assert (corners % TILE == 0).all()


def test_all_glass_has_no_tiles():
    img = np.full((SOURCE * 2, SOURCE * 2, 3), 255, dtype=np.uint8)
    assert len(tile_corners(img)) == 0


def test_assert_no_leak():
    cases = {1: {"tumor": "a"}, 2: {"tumor": "b"}, 3: {"tumor": "b"}}
    assert_no_leak(np.array([1, 1]), cases, "b")
    with pytest.raises(AssertionError):
        assert_no_leak(np.array([1, 3]), cases, "b")
