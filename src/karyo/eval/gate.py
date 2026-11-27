"""Checkpoint selection: one score from training-domain validation metrics.

The held-out tumour never enters it.
"""

import math

WEIGHTS = {"f1": 0.6, "froc_auc": 0.3, "ap": 0.1}


def gate_score(per_domain, weights=WEIGHTS):
    """(score, {metric: mean over domains}) from {domain: {metric: value in [0, 1]}}.

    Each metric is averaged over the validation domains with equal weight, so a
    large domain doesn't decide the selection alone. Metrics the task doesn't
    produce are dropped and the remaining weights
    rescaled to sum to 1. Every domain must report the same metrics; values
    that are NaN (e.g. AP of a domain without positives) are left out of that
    metric's mean. Higher is better.
    """
    names = {frozenset(m) for m in per_domain.values()}
    assert len(names) == 1, f"domains report different metrics: {names}"
    used = {k: w for k, w in weights.items() if k in next(iter(names))}
    assert used, f"none of {sorted(weights)} reported"
    means = {}
    for k in used:
        vals = [m[k] for m in per_domain.values() if not math.isnan(m[k])]
        means[k] = sum(vals) / len(vals)
    total = sum(used.values())
    return sum(w / total * means[k] for k, w in used.items()), means
