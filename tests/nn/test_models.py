import torch

from karyo.nn import models


def test_parameter_counts():
    """The sizes reported for Karyo-T and its CNN teacher."""
    assert sum(p.numel() for p in models.karyo_t().parameters()) == 6_045_187
    assert sum(p.numel() for p in models.cnn().parameters()) == 6_055_131


def test_karyo_t_is_seeded_and_leaves_the_global_rng_alone():
    torch.manual_seed(0)
    before = torch.get_rng_state()
    a = models.karyo_t(seed=5)
    assert torch.equal(torch.get_rng_state(), before)
    b = models.karyo_t(seed=5)
    for (n, p), q in zip(a.state_dict().items(), b.state_dict().values()):
        assert torch.equal(p, q), n


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    model = models.karyo_t(seed=1).eval()
    mean, std = torch.full((1, 3, 1, 1), 0.6), torch.full((1, 3, 1, 1), 0.2)
    torch.save({"model": model.state_dict(), "arch": "karyo-t", "mean": mean, "std": std,
                "threshold": 0.42, "held_out": "canine lymphoma", "seed": 1, "epoch": 200},
               tmp_path / "k.pt")
    loaded, ck = models.load(tmp_path / "k.pt")
    assert not loaded.training and ck["threshold"] == 0.42 and ck["held_out"] == "canine lymphoma"
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x)[0], loaded(x)[0])
