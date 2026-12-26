"""CoEvol-NO: State and Coordinate Co-Evolution Neural Operator (Zeng et al., ICML 2026).

Source: https://github.com/IDLE-Cloud/CoEvol-NO
Adapts the official ``CoEvolNO`` (default ``s_exact`` variant, optional
``dual_exact`` / ``x_exact`` / ``first_order``) to the unified ODE task contract.
"""
import torch
from torch import nn
from .common import joint_condition_grid
from ._upstream.coevol_no import DualExactBlock


_VARIANT_CONFIGS = {
    "dual_exact":  dict(x_exact_update=True,  s_approximate=False),
    "s_exact":     dict(x_exact_update=False, s_approximate=False),
    "x_exact":     dict(x_exact_update=True,  s_approximate=True),
    "first_order": dict(x_exact_update=False, s_approximate=True),
}


class CoEvolNO(nn.Module):
    def __init__(self, num_vars=39, param_dim=141, width=64, n_blocks=4,
                 n_heads=4, num_latents=32, mlp_ratio=1.0, variant="s_exact",
                 qkv_bias=False, paper=False):
        super().__init__()
        if width % n_heads != 0 or n_blocks < 1 or num_latents < 1:
            raise ValueError("width must divide by n_heads; n_blocks and num_latents must be positive")
        if variant not in _VARIANT_CONFIGS:
            raise ValueError(f"Unknown CoEvol-NO variant: {variant!r}")
        self.num_vars = num_vars
        self.param_dim = param_dim
        self.variant = variant

        self.preprocess = nn.Linear(num_vars + param_dim + 1, width)
        self.placeholder = nn.Parameter((1.0 / width) * torch.rand(width))
        self.latents = nn.Parameter(torch.zeros(1, num_latents, width))
        nn.init.trunc_normal_(self.latents, std=0.02)

        pc_cfg = _VARIANT_CONFIGS[variant]
        self.blocks = nn.ModuleList([
            DualExactBlock(
                dim_lat=width, dim_tok=width, num_heads=n_heads,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, **pc_cfg,
                drop_path=0.1 * i / max(1, n_blocks - 1) if paper else 0.0,
            )
            for i in range(n_blocks)
        ])
        self.out_proj = (nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                       nn.Linear(4 * width, num_vars))
                         if paper else nn.Linear(width, num_vars))

    def forward(self, x, params, return_features=False):
        grid = joint_condition_grid(x, params, self.num_vars, self.param_dim, uniform=False).transpose(1, 2)
        B = grid.shape[0]
        x_tok = self.preprocess(grid) + self.placeholder[None, None, :]
        x_lat = self.latents.expand(B, -1, -1)
        momentum_s = None
        momentum_x = None

        # Analytical PC gradients execute cleanly in float32 under BF16 autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_tok = x_tok.float()
            x_lat = x_lat.float()
            for block in self.blocks:
                x_lat, x_tok, momentum_s, momentum_x = block(x_lat, x_tok, momentum_s, momentum_x)
        x_tok = x_tok.to(x.dtype)
        out = self.out_proj(x_tok).transpose(1, 2).contiguous()
        if return_features:
            return out, x_tok.transpose(1, 2).contiguous()
        return out

    def forward_ic_time(self, x, params):
        return self.forward(x, params)
