import numpy as np
import pytest

from karyo.data import sampling


def test_hard_negatives_keep_confident_points_far_from_mitoses():
    mitoses = {1: np.array([[100.0, 100.0]]), 2: np.zeros((0, 2))}
    preds = {1: (np.array([[100.0, 110.0],    # 10 px from the mitosis
                           [100.0, 130.0],    # exactly 30 px: not more than 30, dropped
                           [100.0, 131.0],    # kept
                           [500.0, 500.0]]),  # kept
                 np.array([0.9, 0.9, 0.9, 0.9])),
             2: (np.array([[5.0, 5.0], [6.0, 6.0]]), np.array([0.31, 0.3]))}  # 0.3 is not > 0.3
    out = sampling.hard_negatives(preds, mitoses, train_ids=[1, 2, 3])
    assert np.array_equal(out[1], [[100.0, 131.0], [500.0, 500.0]])
    assert np.array_equal(out[2], [[5.0, 5.0]])


def test_no_mined_negative_near_a_mitosis():
    rng = np.random.default_rng(0)
    m = rng.uniform(0, 1000, (40, 2))
    p = rng.uniform(0, 1000, (2000, 2))
    out = sampling.hard_negatives({7: (p, np.ones(len(p)))}, {7: m}, [7])[7]
    d = np.hypot(out[:, None, 0] - m[None, :, 0], out[:, None, 1] - m[None, :, 1])
    assert len(out) > 0 and (d > sampling.MIN_DIST).all()


def test_mining_outside_the_training_cases_is_an_error():
    preds = {9: (np.zeros((1, 2)), np.ones(1))}
    with pytest.raises(AssertionError):
        sampling.hard_negatives(preds, {9: np.zeros((0, 2))}, train_ids=[1, 2])
