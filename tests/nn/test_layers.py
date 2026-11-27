import pytest
import torch
import torch.nn.functional as F
from torch import nn

from karyo.nn.layers import Block, LayerNorm, Linear, MultiHeadAttention, attention, drop_path, gelu

B, H, T, S, D_HEAD = 2, 3, 5, 7, 4
D = H * D_HEAD


def x64(*shape, seed=0, requires_grad=False):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float64).requires_grad_(requires_grad)


def qkv(requires_grad=False):
    return [x64(B, H, n, D_HEAD, seed=i, requires_grad=requires_grad) for i, n in enumerate((T, S, S))]


# --- Linear, GELU, LayerNorm ---


def test_linear_layout_and_init():
    """W is (d_in, d_out) and y = x @ W + b; W ~ N(0, 1 / d_in), b = 0."""
    lin = Linear(400, 300, generator=torch.Generator().manual_seed(0))
    assert lin.W.shape == (400, 300) and (lin.b == 0).all()
    assert abs(lin.W.std().item() - (1 / 400) ** 0.5) < 2e-3
    x = torch.randn(3, 400)
    assert torch.allclose(lin(x), x @ lin.W + lin.b)


def test_gelu_matches_torch():
    x = torch.linspace(-8, 8, 1001, dtype=torch.float64)
    assert torch.allclose(gelu(x), F.gelu(x), rtol=1e-12, atol=1e-12)


def test_layernorm_matches_torch_and_gradcheck():
    ln = LayerNorm(D).double()
    with torch.no_grad():
        ln.gamma.copy_(x64(D, seed=1))
        ln.beta.copy_(x64(D, seed=2))
    x = x64(B, T, D) * 5 + 3
    assert torch.allclose(ln(x), F.layer_norm(x, (D,), ln.gamma, ln.beta, eps=1e-5),
                          rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(ln, (x64(B, T, D, requires_grad=True),))


def test_layernorm_bf16():
    x = x64(B, T, D) + 1000  # large offset: the mean must not swallow the variation
    y = LayerNorm(D).bfloat16()(x.bfloat16())
    assert y.dtype == torch.bfloat16
    assert (y.double() - F.layer_norm(x.bfloat16().double(), (D,), eps=1e-5)).abs().max() < 5e-2


# --- Attention ---


def test_attention_matches_torch_and_gradcheck():
    q, k, v = qkv()
    assert torch.allclose(attention(q, k, v), F.scaled_dot_product_attention(q, k, v),
                          rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(attention, tuple(qkv(requires_grad=True)))


def test_attention_large_logits_and_bf16():
    q, k, v = qkv()
    assert torch.isfinite(attention(q.float() * 1e4, k.float(), v.float())).all()
    out = attention(*(t.bfloat16() for t in (q, k, v)))
    assert out.dtype == torch.bfloat16
    assert (out.double() - attention(q, k, v)).abs().max() < 5e-2


def test_mha_matches_torch():
    """Same weights as nn.MultiheadAttention, which stores in_proj as (3d, d): ours is its
    transpose. Its [q | k | v] chunks and contiguous heads are ours."""
    ours = MultiHeadAttention(D, H).double()
    theirs = nn.MultiheadAttention(D, H, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        theirs.in_proj_weight.copy_(ours.qkv.W.T)
        theirs.in_proj_bias.copy_(ours.qkv.b)
        theirs.out_proj.weight.copy_(ours.proj.W.T)
        theirs.out_proj.bias.copy_(ours.proj.b)
    x = x64(B, T, D)
    out, (ref, _) = ours(x), theirs(x, x, x)
    assert torch.allclose(out, ref, rtol=1e-12, atol=1e-12)
    out.square().sum().backward()
    ref.square().sum().backward()
    assert torch.allclose(ours.qkv.W.grad, theirs.in_proj_weight.grad.T, rtol=1e-10, atol=1e-12)
    assert torch.allclose(ours.proj.W.grad, theirs.out_proj.weight.grad.T, rtol=1e-10, atol=1e-12)


def test_mha_gradcheck_permutation_and_batch():
    m = MultiHeadAttention(D, H).double()
    assert torch.autograd.gradcheck(m, (x64(B, T, D, requires_grad=True),))
    x = x64(4, T, D)
    perm = torch.randperm(T)
    assert torch.allclose(m(x[:, perm]), m(x)[:, perm], rtol=1e-12, atol=1e-12)
    full = m(x)
    for i in range(4):
        assert torch.allclose(m(x[i:i + 1]), full[i:i + 1], rtol=1e-12, atol=1e-12)


# --- Block and stochastic depth ---


@pytest.mark.parametrize("seed", [0, 1])
def test_block_matches_torch(seed):
    """Same weights as torch's pre-norm TransformerEncoderLayer: same output and gradients."""
    torch.manual_seed(seed)
    ours = Block(D, H).double()
    theirs = nn.TransformerEncoderLayer(D, H, dim_feedforward=4 * D, dropout=0.0, activation="gelu",
                                        batch_first=True, norm_first=True, dtype=torch.float64)
    with torch.no_grad():
        for ln, tln in ((ours.ln1, theirs.norm1), (ours.ln2, theirs.norm2)):
            ln.gamma.copy_(1 + 0.1 * torch.randn(D))
            ln.beta.copy_(0.1 * torch.randn(D))
            tln.weight.copy_(ln.gamma)
            tln.bias.copy_(ln.beta)
        pairs = [(ours.attn.qkv, theirs.self_attn.in_proj_weight, theirs.self_attn.in_proj_bias),
                 (ours.attn.proj, theirs.self_attn.out_proj.weight, theirs.self_attn.out_proj.bias),
                 (ours.ff.fc1, theirs.linear1.weight, theirs.linear1.bias),
                 (ours.ff.fc2, theirs.linear2.weight, theirs.linear2.bias)]
        for lin, w, b in pairs:
            w.copy_(lin.W.T)
            b.copy_(lin.b)
    x = x64(B, T, D)
    out, ref = ours(x), theirs(x)
    assert torch.allclose(out, ref, rtol=1e-12, atol=1e-12)
    out.square().sum().backward()
    ref.square().sum().backward()
    for lin, w, b in pairs:
        assert torch.allclose(lin.W.grad, w.grad.T, rtol=1e-10, atol=1e-12)
        assert torch.allclose(lin.b.grad, b.grad, rtol=1e-10, atol=1e-12)


def test_block_gradcheck():
    block = Block(D, H).double()
    assert torch.autograd.gradcheck(block, (x64(B, T, D, requires_grad=True),))


def test_drop_path_is_identity_in_eval_and_at_zero():
    x = x64(4, T, D)
    assert torch.equal(drop_path(x, 0.5, training=False), x)
    assert torch.equal(drop_path(x, 0.0, training=True), x)


def test_drop_path_drops_whole_samples_and_keeps_the_mean():
    torch.manual_seed(0)
    p = 0.3
    y = drop_path(torch.ones(20_000, T, D, dtype=torch.float64), p, training=True).flatten(1)
    assert torch.all(y.min(1).values == y.max(1).values)
    assert set(y[:, 0].unique().tolist()) == {0.0, 1 / (1 - p)}
    assert abs((y[:, 0] == 0).double().mean().item() - p) < 0.02
    assert abs(y.mean().item() - 1) < 0.02


def test_block_drop_path():
    """Eval: same as without drop path. Training: some samples skip both branches."""
    x = x64(64, T, D)
    g = lambda: torch.Generator().manual_seed(1)
    plain, dropped = Block(D, H, generator=g()).double(), Block(D, H, generator=g(), drop_path=0.5).double()
    plain.eval(), dropped.eval()
    assert torch.equal(plain(x), dropped(x))
    dropped.train()
    torch.manual_seed(0)
    skipped = (dropped(x) == x).flatten(1).all(1)
    assert 0 < skipped.sum() < len(x)
