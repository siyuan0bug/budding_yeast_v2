"""Laplace Neural Operator (Cao et al., 2023) adapted to 1D temporal ODE tasks.

Source: https://github.com/qianyingcao/Laplace-Neural-Operator
Reference file: ``1D_Duffing_c0/main.py`` (classes ``PR`` and ``LNO1d``).

Adaptations for the unified task contract ``(B, V, 2, T) + (B, P) -> (B, V, T)``:
- Replaces the global hardcoded ``grid_x_train.cuda()`` with the query time grid
  passed in ``x[:, 0, 1, :]`` (uniform spacing required for FFT poles).
- Runs FFT / complex pole-residue arithmetic in float32 (or float64) for BF16 safety.
- Legacy mode clamps the real part of ``weights_pole * t`` only against numerical overflow in
  ``exp``.
- Exposes ``return_features=True`` returning ``(out, latent)`` for sampling selectors.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import joint_condition_grid


class PR(nn.Module):
    """Pole-Residue Laplace integral operator layer (Cao et al., 2023)."""

    def __init__(self, in_channels, out_channels, modes, *, paper=False):
        super().__init__()
        if in_channels < 1 or out_channels < 1 or modes < 1:
            raise ValueError("in_channels, out_channels, and modes must be positive")
        self.paper = paper
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.scale = 1.0 / (in_channels * out_channels)
        self.weights_pole = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat)
        )
        self.weights_residue = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def output_PR(self, lambda1, alpha, weights_pole, weights_residue):
        # lambda1: (T, 1, 1, 1) complex; weights_*: (I, O, M) complex; alpha: (B, I, T) complex
        term1 = 1.0 / (lambda1 - weights_pole)
        Hw = weights_residue * term1
        output_residue1 = torch.einsum("bix,xiok->box", alpha, Hw)
        output_residue2 = torch.einsum("bix,xiok->bok", alpha, -Hw)
        return output_residue1, output_residue2

    def forward(self, x, t):
        # x: (B, C, T), t: (T,) uniform strictly increasing query time grid
        orig_dtype = x.dtype
        z = x if orig_dtype == torch.float64 else x.float()
        t_eval = t if orig_dtype == torch.float64 else t.float()
        cdtype = torch.complex128 if orig_dtype == torch.float64 else torch.cfloat

        T = z.shape[-1]
        dt = float((t_eval[1] - t_eval[0]).clamp_min(1e-8).item())
        alpha = torch.fft.fft(z, dim=-1)
        lambda0 = torch.fft.fftfreq(T, d=dt, device=z.device, dtype=t_eval.dtype) * (2.0 * math.pi * 1j)
        lambda1 = lambda0.to(cdtype).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        poles = self.weights_pole.to(cdtype)
        residues = self.weights_residue.to(cdtype)
        output_residue1, output_residue2 = self.output_PR(lambda1, alpha, poles, residues)

        # Steady-state response via inverse FFT
        x1 = torch.fft.ifft(output_residue1, n=T, dim=-1).real

        # Transient response via pole-residue exponential sum
        # Real part clamped at 20 for overflow safety when t scales up during training.
        exp_arg = torch.einsum("iok,z->iokz", poles, t_eval.to(cdtype))
        if not self.paper:
            exp_arg = torch.complex(exp_arg.real.clamp(min=-60.0, max=20.0), exp_arg.imag)
        term2 = torch.exp(exp_arg)
        x2 = torch.einsum("bik,iokz->boz", output_residue2, term2).real / T
        return (x1 + x2).to(orig_dtype)


class LaplaceNO(nn.Module):
    """1D Laplace Neural Operator with concatenated full initial state and parameters."""

    def __init__(self, num_vars=39, param_dim=141, width=32, modes=16, n_blocks=1, paper=False):
        super().__init__()
        if width < 1 or modes < 1 or n_blocks < 1:
            raise ValueError("width, modes, and n_blocks must be positive")
        self.num_vars = num_vars
        self.param_dim = param_dim
        self.width = width
        self.modes = modes
        self.n_blocks = n_blocks
        self.paper = paper

        self.fc0 = nn.Linear(num_vars + param_dim + 1, width)
        self.convs = nn.ModuleList([PR(width, width, modes, paper=paper) for _ in range(n_blocks)])
        self.ws = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_blocks)])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, num_vars)

    def forward(self, x, params, return_features=False):
        if self.paper:
            # Rounding even the lift or the pre-sine readout can change the phase
            # by several radians. Keep the entire path out of mixed precision.
            with torch.autocast(device_type=x.device.type, enabled=False):
                dtype = self.fc0.weight.dtype
                return self._predict(x.to(dtype), params.to(dtype), return_features)
        return self._predict(x, params, return_features)

    def _predict(self, x, params, return_features):
        grid = joint_condition_grid(x, params, self.num_vars, self.param_dim, uniform=True)
        t_ref = x[0, 0, 1, :]
        if self.paper and not torch.equal(x[:, 0, 1], t_ref.expand(x.size(0), -1)):
            raise ValueError("Laplace NO requires a shared batch time grid")
        h = self.fc0(grid.transpose(1, 2)).permute(0, 2, 1)
        for i, (conv, w) in enumerate(zip(self.convs, self.ws)):
            h = conv(h, t_ref) + w(h)
            if i < len(self.convs) - 1:
                h = torch.sin(h)
        latent = torch.sin(self.fc1(h.permute(0, 2, 1)))
        out = self.fc2(latent).transpose(1, 2).contiguous()
        if return_features:
            return out, latent.transpose(1, 2).contiguous()
        return out

    def forward_ic_time(self, x, params):
        return self.forward(x, params)
