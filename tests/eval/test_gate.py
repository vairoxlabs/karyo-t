import math

import pytest

from karyo.eval.gate import WEIGHTS, gate_score


def test_weights_sum_to_one():
    assert sum(WEIGHTS.values()) == pytest.approx(1)


def test_all_metrics():
    score, means = gate_score({"a": {"f1": 0.5, "froc_auc": 0.7, "ap": 0.9}})
    assert score == pytest.approx(0.6 * 0.5 + 0.3 * 0.7 + 0.1 * 0.9)
    assert means == {"f1": 0.5, "froc_auc": 0.7, "ap": 0.9}


def test_missing_metric_is_dropped_and_weights_rescaled():
    """Crops have no FROC-AUC: 0.6 / 0.7 F1 + 0.1 / 0.7 AP."""
    score, _ = gate_score({"a": {"f1": 0.5, "ap": 0.9}})
    assert score == pytest.approx((0.6 * 0.5 + 0.1 * 0.9) / 0.7)


def test_domains_weigh_equally():
    """Domain means, not pooled values: two domains give the plain average."""
    score, means = gate_score({"a": {"f1": 1.0, "ap": 1.0}, "b": {"f1": 0.0, "ap": 0.0}})
    assert means == {"f1": 0.5, "ap": 0.5} and score == pytest.approx(0.5)


def test_perfect_and_worst():
    assert gate_score({"a": dict.fromkeys(WEIGHTS, 1.0)})[0] == pytest.approx(1)
    assert gate_score({"a": dict.fromkeys(WEIGHTS, 0.0)})[0] == 0


def test_nan_is_left_out_of_its_mean():
    _, means = gate_score({"a": {"f1": 0.4, "ap": math.nan}, "b": {"f1": 0.6, "ap": 0.8}})
    assert means == {"f1": pytest.approx(0.5), "ap": 0.8}


def test_domains_must_agree_on_metrics():
    with pytest.raises(AssertionError):
        gate_score({"a": {"f1": 0.5, "ap": 0.9}, "b": {"f1": 0.5}})
