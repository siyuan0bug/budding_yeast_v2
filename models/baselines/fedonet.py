"""FEDONet, adapted from Sojitra et al.'s Burgers notebook to time queries."""
import math

import torch
from torch import nn

from .common import joint_condition_grid


class FEDONet(nn.Module):
    """Fixed Gaussian time embedding and a shared trunk with V coefficient vectors."""

    def __init__(self, num_vars=39, param_dim=141, width=96, n_blocks=4,
                 mapping_size=64, sigma=10.0):
        super().__init__()
        if min(width, n_blocks, mapping_size) < 1:
            raise ValueError("width, n_blocks and mapping_size must be positive")
        self.num_vars = num_vars
        self.param_dim = param_dim
        self.register_buffer("B", torch.randn(1, mapping_size) * sigma)

        def dense(inputs, outputs):
            layers = []
            for _ in range(n_blocks):
                layers.extend([nn.Linear(inputs, width), nn.ReLU()])
                inputs = width
            return nn.Sequential(*layers, nn.Linear(width, outputs))

        self.branch = dense(param_dim + num_vars, num_vars * width)
        self.trunk = dense(2 * mapping_size, width)

    def forward(self, x, params, return_features=False):
        grid = joint_condition_grid(x, params, self.num_vars, self.param_dim, uniform=False)
        coefficients = self.branch(grid[:, :-1, 0]).reshape(x.size(0), self.num_vars, -1)
        # Form phases in FP32 even during mixed precision training.
        with torch.autocast(device_type=x.device.type, enabled=False):
            phase = (2 * math.pi * grid[:, -1:, :].transpose(1, 2).to(self.B)) @ self.B
            features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        basis = self.trunk(features).transpose(1, 2)
        out = torch.bmm(coefficients, basis)
        return (out, basis) if return_features else out
