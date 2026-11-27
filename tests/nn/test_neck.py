import torch

from karyo.nn import models


def test_output_stride_8():
    det = models.karyo_t().eval()
    for size in (384, 512):
        with torch.no_grad():
            heat, off = det(torch.randn(1, 3, size, size))
        assert heat.shape == (1, 1, size // 8, size // 8) and off.shape == (1, 2, size // 8, size // 8)


def test_skip_is_connected():
    """Zeroing the stem skip changes the output."""
    det = models.karyo_t().eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        a = det(x)[0]
        det.neck.skip8.weight.zero_()
        det.neck.skip8.bias.zero_()
        b = det(x)[0]
    assert not torch.allclose(a, b)


def test_every_parameter_gets_a_gradient():
    det = models.karyo_t()
    heat, off = det(torch.randn(1, 3, 64, 64))
    (heat.sum() + off.sum()).backward()
    # the backbone's final norm is unused: the neck reads the blocks' outputs and normalises
    # each level itself
    unused = [n for n, p in det.named_parameters() if p.grad is None]
    assert set(unused) == {"backbone.ln.gamma", "backbone.ln.beta"}, unused
