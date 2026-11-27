"""Detection scoring on whole regions.

Detections and ground truth are points (x, y) = (column, row), in pixels at
the image's native resolution. Matching is physical: a detection hits a
figure within RADIUS_UM micrometres, converted to pixels with each case's
resolution. TP/FP/FN are summed over the regions of a split and F1 is
computed from the sums (micro); the per-case mean F1 is for comparison with
the MIDOG++ paper.
"""

import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

RADIUS_UM = 7.5    # matching distance (µm)
EDGE = 32          # detections this close to an inner window edge are dropped (px)
MERGE = 15         # two detections closer than this are one (px)
FROC_MAX_FP = 8    # FROC-AUC: mean sensitivity over 0..8 false positives per region
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def keep_inner(points, x0, y0, size, height, width, edge=EDGE):
    """Mask of window detections, (n, 2) in window pixels, at least edge px from every
    window edge that is not also the image border.

    With a stride of size - 2 * edge the kept areas tile the image exactly:
    window x0 keeps [x0 + edge, x0 + size - edge), the next starts there.
    """
    x, y = points[:, 0], points[:, 1]
    keep = np.ones(len(points), dtype=bool)
    if x0 > 0:
        keep &= x >= edge
    if x0 + size < width:
        keep &= x < size - edge
    if y0 > 0:
        keep &= y >= edge
    if y0 + size < height:
        keep &= y < size - edge
    return keep


def merge_close(points, scores, dist=MERGE):
    """Greedy suppression: from the highest score down, drop any detection closer than
    dist px to one already kept. Returns (points, scores) of the kept ones, by score."""
    order = np.argsort(-scores, kind="stable")
    points, scores = points[order], scores[order]
    if len(points) < 2:
        return points, scores
    neighbours = cKDTree(points).query_pairs(dist - 1e-9, output_type="ndarray")
    close = [[] for _ in range(len(points))]
    for i, j in neighbours:  # i < j, so j has the lower (or equal) score
        close[j].append(i)
    keep = np.zeros(len(points), dtype=bool)
    for j in range(len(points)):
        keep[j] = not any(keep[i] for i in close[j])
    return points[keep], scores[keep]


def match(pred, gt, radius):
    """Hungarian matching of detections to figures within radius (same units, inclusive).

    Returns hit: (n_pred,) bool, True for the detections matched to a figure.
    Among all one-to-one matchings it picks one with the most pairs, and among those
    the smallest total distance. TP = hit.sum(), FP = len(pred) - TP, FN = len(gt) - TP.
    """
    hit = np.zeros(len(pred), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return hit
    d = np.hypot(pred[:, None, 0] - gt[None, :, 0], pred[:, None, 1] - gt[None, :, 1])
    ok = d <= radius
    rows = np.flatnonzero(ok.any(1))  # detections out of reach of every figure are FPs
    if len(rows) == 0:
        return hit
    # An out-of-reach pair costs more than any set of in-reach pairs can save
    cost = np.where(ok[rows], d[rows], radius * (len(gt) + len(rows) + 1))
    r, c = linear_sum_assignment(cost)
    hit[rows[r[ok[rows][r, c]]]] = True
    return hit


def f1_score(tp, fp, fn):
    """2 TP / (2 TP + FP + FN); 1 when there is nothing to find and nothing is found,
    as in the organisers' code."""
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 1.0


def counts(preds, gts, radius_px, t):
    """{case: (tp, fp, fn)} at threshold t (score >= t).

    preds: {case: (points (n, 2), scores (n,))}; gts: {case: (m, 2) figures};
    radius_px: {case: matching radius in that case's pixels}.
    """
    out = {}
    for c, g in gts.items():
        p, s = preds[c]
        hit = match(p[s >= t], g, radius_px[c])
        tp = int(hit.sum())
        out[c] = (tp, len(hit) - tp, len(g) - tp)
    return out


def sweep(preds, gts, radius_px, thresholds=THRESHOLDS):
    """(T, n_cases, 3) int array of per-case (tp, fp, fn) for each threshold, cases in
    the order of gts. Detections are matched afresh at every threshold."""
    return np.array([list(counts(preds, gts, radius_px, t).values()) for t in thresholds],
                    dtype=np.int64).reshape(len(thresholds), len(gts), 3)


def froc_auc(tpfpfn, max_fp=FROC_MAX_FP):
    """Mean sensitivity over 0..max_fp false positives per region, in [0, 1].

    tpfpfn: (T, n_cases, 3) from sweep. Sensitivity at f FP per region is the best
    sensitivity of any threshold with at most f FP per region (0 above the highest
    threshold), a step function averaged over f in [0, max_fp].
    """
    tot = tpfpfn.sum(1)
    n_gt = tot[0, 0] + tot[0, 2]
    if n_gt == 0:
        return np.nan
    fp_rate = tot[:, 1] / tpfpfn.shape[1]
    sens = tot[:, 0] / n_gt
    grid = np.concatenate([[0.0], np.sort(fp_rate[fp_rate < max_fp]), [max_fp]])
    grid = np.unique(grid)
    area = 0.0
    for a, b in itertools.pairwise(grid):
        s = sens[fp_rate <= a]
        area += (b - a) * (s.max() if len(s) else 0.0)
    return float(area / max_fp)


def average_precision(tpfpfn):
    """Area under the precision-recall curve traced by the thresholds, from high to low:
    sum over thresholds of (recall gained) x precision. NaN without figures."""
    tot = tpfpfn.sum(1)[::-1]  # highest threshold first
    n_gt = tot[0, 0] + tot[0, 2]
    if n_gt == 0:
        return np.nan
    recall = tot[:, 0] / n_gt
    precision = np.divide(tot[:, 0], tot[:, 0] + tot[:, 1],
                          out=np.ones(len(tot)), where=tot[:, 0] + tot[:, 1] > 0)
    gained = np.diff(np.concatenate([[0.0], recall]))
    return float(np.sum(np.clip(gained, 0, None) * precision))


def summary(c):
    """Metrics from (n_cases, 3) per-case (tp, fp, fn) at one threshold."""
    tp, fp, fn = (int(v) for v in c.sum(0))
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": f1_score(tp, fp, fn),
            "case_f1": float(np.mean([f1_score(*r) for r in c])) if len(c) else np.nan,
            # mitotic count error: |detected - true| per region, mean over regions
            "count_error": float(np.mean(np.abs(c[:, 1] - c[:, 2]))) if len(c) else np.nan}


def evaluate(preds, gts, radius_px, domains, t=None, thresholds=THRESHOLDS):
    """Everything for one split.

    domains: {case: tumour}. t: the frozen threshold; None picks the one that maximises
    pooled micro F1 here (only ever on training-domain validation). Returns
    {threshold, pooled metrics at t, froc_auc, ap, per_domain: {tumour: {f1, froc_auc,
    ap, ...}}, sweep: [{threshold, tp, fp, fn, f1}], cases: {case: (tp, fp, fn) at t}}.
    """
    thresholds = np.asarray(thresholds)
    if t is not None and not np.isclose(thresholds, t).any():
        thresholds = np.sort(np.append(thresholds, t))
    s = sweep(preds, gts, radius_px, thresholds)
    tot = s.sum(1)
    f1 = np.array([f1_score(*r) for r in tot])
    k = int(np.argmax(f1)) if t is None else int(np.argmin(np.abs(thresholds - t)))
    ids = list(gts)
    out = {"threshold": float(thresholds[k]), **summary(s[k]),
           "froc_auc": froc_auc(s), "ap": average_precision(s),
           "sweep": [{"threshold": float(th), "tp": int(r[0]), "fp": int(r[1]),
                      "fn": int(r[2]), "f1": float(f)} for th, r, f in zip(thresholds, tot, f1)],
           "cases": {int(c): tuple(int(v) for v in s[k, i]) for i, c in enumerate(ids)}}
    out["per_domain"] = {}
    for d in sorted({domains[c] for c in ids}):
        m = np.array([domains[c] == d for c in ids])
        out["per_domain"][d] = {**summary(s[k][m]), "froc_auc": froc_auc(s[:, m]),
                                "ap": average_precision(s[:, m])}
    return out


def gate_inputs(result):
    """{tumour: {f1, froc_auc, ap}} for karyo.eval.gate.gate_score."""
    return {d: {k: m[k] for k in ("f1", "froc_auc", "ap")}
            for d, m in result["per_domain"].items()}
