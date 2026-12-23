"""Latent Neural Operator (PhCA) with ODE task I/O.

Renamed from ``lno.py`` (``lno``) to ``latent_no.py`` (``latent_no``) to
distinguish Wang & Wang's Latent Neural Operator from Cao et al.'s
Laplace Neural Operator (``laplace_no``).
"""
import torch
from torch import nn
from .common import joint_condition_grid
from ._upstream.lno import LNO as CoreLNO


class LatentNO(nn.Module):
    def __init__(self, num_vars=39, param_dim=141, width=64, n_blocks=4, n_heads=4, n_modes=32):
        super().__init__()
        if width % n_heads or n_blocks < 1:
            raise ValueError('Invalid attention width or block count')
        self.num_vars, self.param_dim = num_vars, param_dim
        self.core = CoreLNO(n_blocks, n_modes, width, n_heads, 2, 1,
                           num_vars + param_dim + 1, num_vars,
                           'Attention_Vanilla', 'GELU', {'time': False})

    def forward(self, x, params, return_features=False):
        grid = joint_condition_grid(x, params, self.num_vars, self.param_dim, uniform=False).transpose(1, 2)
        # Time is part of both the location and input representation: a constant
        # branch replicated at all locations would collapse the PhCA modes.
        if return_features:
            c = self.core
            tx = c.trunk_projector(grid[..., -1:])
            by = c.branch_projector(grid)
            score = c.attention_projector(tx)
            score_encode = score.softmax(dim=1)
            score_decode = score.softmax(dim=-1)
            z = torch.einsum("bij,bic->bjc", score_encode, by)
            for block in c.attn_blocks:
                z = block(z)
            latent = torch.einsum("bij,bjc->bic", score_decode, z)
            out = c.out_mlp(latent)
            return out.transpose(1, 2).contiguous(), latent.transpose(1, 2).contiguous()
        return self.core(grid[..., -1:], grid).transpose(1, 2).contiguous()

    def forward_ic_time(self, x, params):
        return self.forward(x, params)


# Backward-compatible class alias inside this module.
LNO = LatentNO
