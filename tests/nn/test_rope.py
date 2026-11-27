import torch
from torch.autograd import gradcheck

from karyo.nn.layers import Block
from karyo.nn.rope import apply_rope, axial_angles, rope_tables


def rotated(x, grid, n_before=0, n_after=0):
    cos, sin = rope_tables(grid, x.shape[-1], n_before, n_after, dtype=torch.float64)
    return apply_rope(x, cos, sin)


def test_scores_depend_only_on_offset():
    """in float64, q·k between two tokens is unchanged when both positions shift by
    the same (Δrow, Δcol)."""
    g = torch.Generator().manual_seed(0)
    hd, grid = 16, (9, 11)
    q, k = torch.randn(hd, generator=g, dtype=torch.float64), torch.randn(hd, generator=g,
                                                                         dtype=torch.float64)
    T = grid[0] * grid[1]
    rq = rotated(q.expand(T, hd), grid)
    rk = rotated(k.expand(T, hd), grid)
    idx = lambda r, c: r * grid[1] + c
    for (r1, c1), (r2, c2), (dr, dc) in [((0, 0), (2, 3), (4, 5)), ((5, 1), (1, 7), (3, 2)),
                                         ((2, 2), (2, 2), (6, 8))]:
        s0 = rq[idx(r1, c1)] @ rk[idx(r2, c2)]
        s1 = rq[idx(r1 + dr, c1 + dc)] @ rk[idx(r2 + dr, c2 + dc)]
        assert torch.allclose(s0, s1, atol=1e-12)


def test_scores_change_with_offset():
    """The rotation is not a no-op: different offsets give different scores."""
    g = torch.Generator().manual_seed(1)
    hd, grid = 16, (4, 4)
    q = torch.randn(hd, generator=g, dtype=torch.float64).expand(16, hd)
    rq = rotated(q, grid)
    assert not torch.allclose(rq[0] @ rq[1], rq[0] @ rq[4])  # one column vs one row apart


def test_prefix_and_registers_are_not_rotated_and_norms_kept():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 3, 1 + 12 + 4, 8, generator=g, dtype=torch.float64)
    y = rotated(x, (3, 4), n_before=1, n_after=4)
    assert torch.equal(y[..., 0, :], x[..., 0, :]) and torch.equal(y[..., -4:, :], x[..., -4:, :])
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-12)


def test_first_half_follows_columns_second_half_rows():
    ang = axial_angles((2, 3), 8)  # 6 tokens, 4 angles: [col f0, col f1, row f0, row f1]
    assert torch.equal(ang[:, 0], torch.tensor([0., 1, 2, 0, 1, 2]))
    assert torch.equal(ang[:, 2], torch.tensor([0., 0, 0, 1, 1, 1]))


def test_apply_rope_gradcheck():
    cos, sin = rope_tables((2, 3), 8, 1, 2, dtype=torch.float64)
    x = torch.randn(2, 9, 8, dtype=torch.float64, requires_grad=True)
    assert gradcheck(lambda t: apply_rope(t, cos, sin), (x,))


def test_permutation_equivariance_only_without_rope():
    """without RoPE (and no position table) permuting patch tokens permutes the block's
    outputs; with RoPE it does not."""
    torch.manual_seed(0)
    block = Block(16, 2).double().eval()
    grid = (3, 4)
    x = torch.randn(1, 12, 16, dtype=torch.float64)
    perm = torch.randperm(12)
    plain = block(x)
    assert torch.allclose(block(x[:, perm]), plain[:, perm], atol=1e-12)
    rope = rope_tables(grid, 8, dtype=torch.float64)
    with_rope = block(x, rope=rope)
    assert not torch.allclose(block(x[:, perm], rope=rope), with_rope[:, perm], atol=1e-6)
