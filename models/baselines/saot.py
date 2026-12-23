"""SAOT: Enhanced Locality-Aware Spectral Transformer (Zhou et al., AAAI 2026).

Source: https://github.com/chenhong-zhou/SAOT
Adapts the official 1D ``SAOT_Irregular_Mesh`` architecture (Fourier Attention +
1D Haar Wavelet Attention + Gated Fusion) to the unified ODE task contract.
"""
import torch
from torch import nn
from .common import joint_condition_grid
from ._upstream.saot import SAOTBlock


class SAOT(nn.Module):
    def __init__(self, num_vars=39, param_dim=141, width=64, n_blocks=4, n_heads=4,
                 mlp_ratio=1.0, is_filter=False):
        super().__init__()
        if width < 2 or width % 2 != 0 or width % n_heads != 0 or n_blocks < 1:
            raise ValueError("width must be even and divisible by n_heads; n_blocks must be positive")
        self.num_vars = num_vars
        self.param_dim = param_dim
        self.preprocess = nn.Sequential(
            nn.Linear(num_vars + param_dim + 1, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        )
        self.placeholder = nn.Parameter((1.0 / width) * torch.rand(width))
        self.blocks = nn.ModuleList([
            SAOTBlock(hidden_dim=width, num_heads=n_heads, mlp_ratio=mlp_ratio, is_filter=is_filter)
            for _ in range(n_blocks)
        ])
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, num_vars)

    def forward(self, x, params, return_features=False):
        grid = joint_condition_grid(x, params, self.num_vars, self.param_dim, uniform=True).transpose(1, 2)
        h = self.preprocess(grid) + self.placeholder[None, None, :]
        for block in self.blocks:
            h = block(h)
        latent = self.out_norm(h)
        out = self.out_proj(latent).transpose(1, 2).contiguous()
        if return_features:
            return out, latent.transpose(1, 2).contiguous()
        return out

    def forward_ic_time(self, x, params):
        return self.forward(x, params)
