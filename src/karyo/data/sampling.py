"""Hard negatives mined from the detector itself.

Points are (x, y) = (column, row), in pixels at the image's native resolution.
"""

import numpy as np

MIN_SCORE = 0.3   # a detection must score above this to be mined
MIN_DIST = 30.0   # px from every annotated mitosis


def hard_negatives(preds, mitoses, train_ids, min_score=MIN_SCORE, min_dist=MIN_DIST):
    """{case: (n, 2) points}: detections scoring above min_score that lie more than
    min_dist px from every annotated mitosis of their case.

    preds: {case: (points (n, 2), scores (n,))}; mitoses: {case: (m, 2)}. Only training
    cases may be mined: a case outside train_ids is an error, so neither validation nor held-out regions are mined."""
    outside = set(preds) - set(train_ids)
    assert not outside, f"mining {len(outside)} cases that are not training cases"
    out = {}
    for c, (p, s) in preds.items():
        p = np.asarray(p, dtype=np.float64).reshape(-1, 2)[np.asarray(s) > min_score]
        m = np.asarray(mitoses[c], dtype=np.float64).reshape(-1, 2)
        if len(p) and len(m):
            d = np.hypot(p[:, None, 0] - m[None, :, 0], p[:, None, 1] - m[None, :, 1]).min(1)
            p = p[d > min_dist]
        out[c] = p
    return out
