import torch
from torch import nn

from karyo.nn.ema import EMA


def model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))


def perturb(m):
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p))
    m.train()(torch.randn(8, 4))  # moves the BatchNorm buffers, num_batches_tracked too


def test_decay_zero_follows_the_weights():
    m = model()
    ema = EMA(m, decay=0.0)
    perturb(m)
    ema.update(m)
    for k, v in m.state_dict().items():
        assert torch.equal(ema.shadow[k], v), k


def test_one_update_is_the_weighted_average():
    m = model()
    ema = EMA(m, decay=0.9)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    perturb(m)
    ema.update(m)
    for k, v in m.state_dict().items():
        if v.dtype.is_floating_point:
            assert torch.allclose(ema.shadow[k], 0.9 * before[k] + 0.1 * v, atol=1e-6), k
        else:
            assert torch.equal(ema.shadow[k], v), k


def test_applied_swaps_in_and_restores():
    m = model()
    ema = EMA(m, decay=1.0)  # the shadow stays at the initial weights
    init = {k: v.clone() for k, v in m.state_dict().items()}
    perturb(m)
    trained = {k: v.clone() for k, v in m.state_dict().items()}
    params = [p for p in m.parameters()]
    with ema.applied(m):
        for k, v in m.state_dict().items():
            assert torch.equal(v, init[k]), k
    for k, v in m.state_dict().items():
        assert torch.equal(v, trained[k]), k
    assert all(a is b for a, b in zip(params, m.parameters()))  # same tensors: in place
