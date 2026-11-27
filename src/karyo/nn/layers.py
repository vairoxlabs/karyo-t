"""Building blocks of the transformer: linear layer, GELU, LayerNorm, attention with 2D
rotary positions, pre-norm block with stochastic depth.

Arrays are batch-first and row-major: a linear layer is x @ W + b with W of shape (d_in, d_out).
"""

import math

import torch
from torch import nn

from karyo.nn.rope import apply_rope


class Linear(nn.Module):
    """x @ W + b, x: (..., d_in), W: (d_in, d_out) ~ N(0, 1 / d_in), b: (d_out,) = 0.

    Written out rather than nn.Linear, which stores W as (d_out, d_in).
    """

    def __init__(self, d_in, d_out, generator=None):
        super().__init__()
        self.W = nn.Parameter(torch.randn(d_in, d_out, generator=generator) * math.sqrt(1.0 / d_in))
        self.b = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):
        return x @ self.W + self.b


def gelu(x):
    """Exact GELU: x * Phi(x), Phi the standard normal CDF."""
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


class LayerNorm(nn.Module):
    """Normalise each token over its d features, then scale and shift. x: (..., d).

    Biased variance, as in torch. Statistics are computed in at least float32, so bf16
    inputs don't lose precision in the mean.
    """

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        z = x.to(torch.promote_types(x.dtype, torch.float32))
        mean = z.mean(dim=-1, keepdim=True)
        var = (z - mean).square().mean(dim=-1, keepdim=True)
        z = (z - mean) / torch.sqrt(var + self.eps)
        return (z * self.gamma + self.beta).to(x.dtype)


def attention(q, k, v):
    """softmax(q @ k^T / sqrt(d_head)) @ v. q: (B, h, T, d_head), k and v: (B, h, S, d_head).

    The softmax runs in at least float32, so bf16 inputs don't lose the small weights; the
    weights are cast back to v's dtype before @ v.
    """
    d_head = q.shape[-1]
    assert k.shape[-1] == d_head and k.shape[-2] == v.shape[-2]
    scores = q @ k.transpose(-2, -1) * d_head**-0.5
    scores = scores.to(torch.promote_types(scores.dtype, torch.float32))
    return scores.softmax(dim=-1).to(v.dtype) @ v


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention. x: (B, T, d) -> (B, T, d).

    One fused projection x @ W_qkv, W_qkv: (d, 3d), columns [q | k | v], each split into
    `heads` contiguous blocks of d_head = d / heads.
    """

    def __init__(self, d, heads, generator=None):
        super().__init__()
        assert d % heads == 0, f"d = {d} is not divisible by heads = {heads}"
        self.heads = heads
        self.qkv = Linear(d, 3 * d, generator=generator)
        self.proj = Linear(d, d, generator=generator)

    def forward(self, x, rope=None):
        """rope: (cos, sin) tables of shape (T, d_head) from karyo.nn.rope, applied to every
        head's queries and keys; None = no rotation."""
        B, T, d = x.shape
        h = self.heads
        # (B, T, 3d) -> (B, T, 3, h, d_head) -> (3, B, h, T, d_head)
        q, k, v = self.qkv(x).view(B, T, 3, h, d // h).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        # (B, h, T, d_head) -> (B, T, h, d_head) -> (B, T, d): heads side by side
        return self.proj(attention(q, k, v).transpose(1, 2).reshape(B, T, d))


def drop_path(x, p, training):
    """Stochastic depth on a residual branch x: (B, ...).

    In training, each sample's whole branch is zeroed with probability p and survivors are
    scaled by 1 / (1 - p), so the expected output is unchanged. Identity in eval or when p = 0.
    """
    if p == 0 or not training:
        return x
    assert 0 <= p < 1, p
    keep = torch.rand(x.shape[0], *(1,) * (x.dim() - 1), device=x.device) >= p
    return x * keep.to(x.dtype) / (1 - p)


class FeedForward(nn.Module):
    """(B, T, d) -> (B, T, d): x @ W1 + b1 -> GELU -> @ W2 + b2, hidden width ratio * d."""

    def __init__(self, d, ratio=4, generator=None):
        super().__init__()
        self.fc1 = Linear(d, ratio * d, generator=generator)
        self.fc2 = Linear(ratio * d, d, generator=generator)

    def forward(self, x):
        return self.fc2(gelu(self.fc1(x)))


class Block(nn.Module):
    """Pre-norm transformer block. x: (B, T, d) -> (B, T, d).

    x = x + attn(ln1(x)); x = x + ff(ln2(x)). drop_path: probability of skipping each branch
    per sample in training (stochastic depth); 0 = off.
    """

    def __init__(self, d, heads, ratio=4, generator=None, drop_path=0.0):
        super().__init__()
        self.drop_path = drop_path
        self.ln1 = LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads, generator=generator)
        self.ln2 = LayerNorm(d)
        self.ff = FeedForward(d, ratio, generator=generator)

    def forward(self, x, rope=None):
        x = x + drop_path(self.attn(self.ln1(x), rope=rope), self.drop_path, self.training)
        return x + drop_path(self.ff(self.ln2(x)), self.drop_path, self.training)
