import torch

from karyo.nn import distill


def test_output_loss_is_zero_when_student_equals_teacher():
    z = torch.randn(2, 1, 6, 6) * 3
    assert distill.output_loss(z, z.clone(), 4).abs() < 1e-6


def test_output_loss_is_positive_otherwise_and_scaled_by_n():
    s, t = torch.randn(2, 1, 6, 6), torch.randn(2, 1, 6, 6)
    a, b = distill.output_loss(s, t, 1), distill.output_loss(s, t, 4)
    assert a > 0 and torch.allclose(a, 4 * b)


def test_output_loss_matches_soft_bce_minus_entropy():
    s, t = torch.randn(3, 1, 5, 5), torch.randn(3, 1, 5, 5)
    p = t.sigmoid()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(s, p, reduction="sum")
    ent = torch.nn.functional.binary_cross_entropy_with_logits(t, p, reduction="sum")
    assert torch.allclose(distill.output_loss(s, t, 1), bce - ent, atol=1e-4)


def test_teacher_gets_no_gradient():
    s = torch.randn(2, 1, 4, 4, requires_grad=True)
    t = torch.randn(2, 1, 4, 4, requires_grad=True)
    distill.output_loss(s, t, 1).backward()
    assert s.grad is not None and t.grad is None
