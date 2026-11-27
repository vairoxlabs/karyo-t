import numpy as np
import pytest

from karyo.eval import metrics
from karyo.eval.metrics import average_precision, evaluate, froc_auc, keep_inner, match, merge_close, sweep

R = 30.0  # 7.5 µm at 0.25 µm/px


def scene(seed=0, n=40, size=2000):
    """Figures at least 3 R apart, so a shift below R has only one candidate."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(50, size - 50, 2)
        if all(np.hypot(*(p - q)) > 3 * R for q in pts):
            pts.append(p)
    return np.array(pts)


def tpfpfn(pred, gt, radius=R):
    hit = match(pred, gt, radius)
    return int(hit.sum()), int((~hit).sum()), len(gt) - int(hit.sum())


# --- scorer sanity ---

def test_ground_truth_against_itself():
    gt = scene()
    assert tpfpfn(gt, gt) == (len(gt), 0, 0)


@pytest.mark.parametrize("shift, hits", [(31, False), (29, True)])
def test_shift(shift, hits):
    gt = scene()
    tp, fp, fn = tpfpfn(gt + [shift, 0], gt)
    assert (tp, fp, fn) == ((len(gt), 0, 0) if hits else (0, len(gt), len(gt)))


def test_two_detections_on_one_figure():
    gt = np.array([[100.0, 100.0]])
    assert tpfpfn(np.array([[100.0, 100.0], [105.0, 100.0]]), gt) == (1, 1, 0)


def test_radius_is_inclusive():
    gt = np.array([[0.0, 0.0]])
    assert tpfpfn(np.array([[R, 0.0]]), gt) == (1, 0, 0)


def test_hungarian_maximises_matches():
    """Greedy-by-figure would give A the shared detection and leave B unmatched."""
    gt = np.array([[0.0, 0.0], [40.0, 0.0]])        # A, B
    pred = np.array([[20.0, 0.0], [-25.0, 0.0]])    # shared (20 from both), A only
    assert tpfpfn(pred, gt) == (2, 0, 0)


def test_empty():
    gt, none = scene(n=3), np.zeros((0, 2))
    assert tpfpfn(none, gt) == (0, 0, 3)
    assert tpfpfn(gt, none) == (0, 3, 0)


# --- whole-region merge ---

def test_keep_inner_respects_image_border():
    pts = np.array([[5.0, 256.0], [256.0, 5.0], [256.0, 256.0], [500.0, 256.0]])
    # a window at the top-left corner of a large image: left/top edges are the border
    assert keep_inner(pts, 0, 0, 512, 5000, 5000).tolist() == [True, True, True, False]
    # an inner window: only the centre point survives
    assert keep_inner(pts, 448, 448, 512, 5000, 5000).tolist() == [False, False, True, False]
    # a window touching the right border keeps the point near its right edge
    assert keep_inner(pts, 5000 - 512, 448, 512, 5000, 5000).tolist() == [False, False, True, True]


def test_merge_close_keeps_higher_score():
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [30.0, 0.0], [14.0, 0.0]])
    s = np.array([0.5, 0.9, 0.7, 0.6])
    p, q = merge_close(pts, s)
    # 0.9 at 10 removes 0 (10 away) and 14 (4 away); 30 is 20 away and stays
    assert p.tolist() == [[10.0, 0.0], [30.0, 0.0]] and q.tolist() == [0.9, 0.7]


def test_merge_close_is_strict():
    p, _ = merge_close(np.array([[0.0, 0.0], [15.0, 0.0]]), np.array([0.9, 0.8]))
    assert len(p) == 2


# --- threshold-free metrics ---

def perfect_ranking():
    """One case, 4 figures found at scores 0.9..0.6, 2 false positives at 0.3, 0.2."""
    gt = np.array([[100.0 * i, 0.0] for i in range(1, 5)])
    pred = np.concatenate([gt, [[1000.0, 1000.0], [2000.0, 2000.0]]])
    return {1: (pred, np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.2]))}, {1: gt}, {1: R}


def test_ap_perfect_ranking_is_one():
    s = sweep(*perfect_ranking())
    assert average_precision(s) == pytest.approx(1.0)


def test_froc_perfect_ranking_is_one():
    s = sweep(*perfect_ranking())
    assert froc_auc(s) == pytest.approx(1.0)


def test_froc_counts_false_positives_per_region():
    """All 4 figures only after 4 FPs in one region: sensitivity 0 over [0, 4), 1 after."""
    gt = np.array([[100.0 * i, 0.0] for i in range(1, 5)])
    fps = np.array([[1000.0 * i, 1000.0] for i in range(1, 5)])
    pred = np.concatenate([fps, gt])
    scores = np.array([0.9, 0.85, 0.8, 0.75, 0.5, 0.5, 0.5, 0.5])
    s = sweep({1: (pred, scores)}, {1: gt}, {1: R})
    assert froc_auc(s) == pytest.approx(0.5)


def test_evaluate_picks_best_threshold_and_splits_domains():
    preds, gts, radius = perfect_ranking()
    preds[2], gts[2], radius[2] = (np.zeros((0, 2)), np.zeros(0)), np.array([[5.0, 5.0]]), R
    r = evaluate(preds, gts, radius, {1: "a", 2: "b"})
    assert 0.3 < r["threshold"] <= 0.6
    assert (r["tp"], r["fp"], r["fn"]) == (4, 0, 1)
    assert r["per_domain"]["a"]["f1"] == 1.0 and r["per_domain"]["b"]["f1"] == 0.0
    assert r["case_f1"] == pytest.approx(0.5)
    frozen = evaluate(preds, gts, radius, {1: "a", 2: "b"}, t=0.25)
    assert frozen["threshold"] == 0.25 and frozen["fp"] == 1


# --- organiser agreement (), on synthetic detections ---

def organiser_score():
    try:
        from evalutils.scorers import score_detection
    except ImportError:
        try:  # evalutils >= 0.4 is a stub; the same function moved here
            from grand_challenge_metrics.scorers import score_detection
        except ImportError:
            pytest.skip("organiser scorer not installed")
    return score_detection


def test_organiser_agreement_synthetic():
    """Detections near figures (hits and misses) plus scattered false positives, in mm as
    evaluation.py passes them, at 7.5e-3 mm. Figures are > 3 R apart so matching is unique."""
    score_detection = organiser_score()
    rng = np.random.default_rng(1)
    um_per_px = 0.227
    for case in range(20):
        gt = scene(seed=case, n=rng.integers(0, 30))
        keep = rng.random(len(gt)) < 0.7
        near = gt[keep] + rng.normal(0, 15, (keep.sum(), 2))
        fp = rng.uniform(0, 2000, (rng.integers(0, 20), 2))
        pred = np.concatenate([near, fp]).reshape(-1, 2)
        ours = tpfpfn(pred, gt, metrics.RADIUS_UM / um_per_px)
        mm = um_per_px / 1000
        theirs = score_detection(ground_truth=[(x * mm, y * mm, 0) for x, y in gt],
                                 predictions=[(x * mm, y * mm, 0) for x, y in pred],
                                 radius=7.5e-3)
        assert ours == (theirs.true_positives, theirs.false_positives, theirs.false_negatives)
