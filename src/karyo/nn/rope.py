"""Two-dimensional axial rotary position embedding (Heo et al. 2024).

Each head's query and key are rotated by the token's grid position: the first half
of the head dimensions by its column (x), the second half by its row (y). Dimensions
are rotated in pairs (2i, 2i + 1), pair i of a half at frequency THETA^(-4i / d_head).
The dot product of a rotated query and key then depends only on their offset.
Tokens that are not patches (class token, registers) get angle 0: no rotation.
Real cosines and sines, no complex tensors (safer under torch.compile on mps).
"""

import torch
import torch.nn.functional as F

THETA = 100.0  # Heo et al.'s base for the axial variant


def axial_angles(grid, head_dim, theta=THETA, device=None, dtype=torch.float32):
    """(gh * gw, head_dim / 2) rotation angles of the patch tokens, row-major over the grid:
    [column x frequencies | row x frequencies]."""
    assert head_dim % 4 == 0, f"head dimension {head_dim} is not divisible by 4"
    gh, gw = grid
    freqs = theta ** (-torch.arange(head_dim // 4, device=device, dtype=dtype) * 4 / head_dim)
    rows = torch.arange(gh, device=device, dtype=dtype).repeat_interleave(gw)
    cols = torch.arange(gw, device=device, dtype=dtype).repeat(gh)
    return torch.cat([cols[:, None] * freqs, rows[:, None] * freqs], dim=1)


def rope_tables(grid, head_dim, n_before=0, n_after=0, device=None, dtype=torch.float32):
    """(cos, sin), each (T, head_dim) with T = n_before + gh * gw + n_after: the tables for
    a sequence [n_before tokens; patches; n_after tokens]. Both entries of a pair share
    an angle; the extra tokens get angle 0 (cos 1, sin 0)."""
    ang = axial_angles(grid, head_dim, device=device, dtype=dtype)
    ang = F.pad(ang, (0, 0, n_before, n_after)).repeat_interleave(2, dim=1)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs (2i, 2i + 1) of x (..., T, head_dim) by the angles in the tables:
    (a, b) -> (a cos - b sin, a sin + b cos)."""
    a, b = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([-b, a], dim=-1).flatten(-2)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)
