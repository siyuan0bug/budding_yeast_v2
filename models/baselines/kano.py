"""KANO: Kolmogorov-Arnold Neural Operator (Lee et al., ICLR 2026).

Source: https://github.com/jinucsb/KANO
Reference notebooks: ``G_1/KANO_G_1.ipynb`` (Kohn-Nirenberg PDO ``pdo``) and
``DW/full/KANO_DW_full.ipynb`` (``KanoLayer`` / ``Kano``).

Key mathematical equivalence for T=500 tractability:
The notebook computes the Kohn-Nirenberg pseudo-differential operator as:
    g(x_n) = (dx * dk / 2pi) * sum_{m,k} a(x_n, k) * f(x_m) * exp(i k (x_n - x_m))
which materializes an O(N^3) tensor ``exp(i k (x_n - x_m))`` (~1 GB at N=500).
Factoring the exponential separates the sums into:
    f_hat(k) = (dx / sqrt(2pi)) * sum_m f(x_m) * exp(-i k x_m)
    g(x_n)   = (dk / sqrt(2pi)) * sum_k a(x_n, k) * f_hat(k) * exp(+i k x_n)
which is **algebraically identical** while reducing memory and time from O(N^3) to O(N^2).

Task adaptation:
- Symbol network ``a(t, k)`` uses a compact KAN (reusing ``_upstream/kan.py``)
  by default or MLP to parameterize position-and-frequency-dependent operator kernels.
- Operates on batched multi-channel latent representations ``(B, C, T)`` with
  float32/float64 execution for BF16 safety.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import joint_condition_grid
from ._upstream.kan import KAN as EfficientKAN


class KohnNirenbergPDO(nn.Module):
    """Factored O(N^2) Kohn-Nirenberg pseudo-differential operator layer."""

    def __init__(self, width, modes=24, use_kan_symbol=True, symbol_hidden=16):
        super().__init__()
        if width < 1 or modes < 1:
            raise ValueError("width and modes must be positive")
        self.width = width
        self.modes = modes
        self.use_kan_symbol = use_kan_symbol

        # Dual-domain symbol network a(t, k) -> (real, imag) per channel
        if use_kan_symbol:
            self.symbol_net = EfficientKAN([2, symbol_hidden, 2 * width])
        else:
            self.symbol_net = nn.Sequential(
                nn.Linear(2, symbol_hidden),
                nn.GELU(),
                nn.Linear(symbol_hidden, 2 * width),
            )
        # Channel mixing across latent channels
        self.channel_mix = nn.Conv1d(width, width, 1)

    def forward(self, f, t):
        # f: (B, C, T), t: (T,) uniform strictly increasing query time grid
        orig_dtype = f.dtype
        z = f if orig_dtype == torch.float64 else f.float()
        t_eval = t if orig_dtype == torch.float64 else t.float()
        cdtype = torch.complex128 if orig_dtype == torch.float64 else torch.cfloat

        B, C, T = z.shape
        dt = float((t_eval[1] - t_eval[0]).clamp_min(1e-8).item())
        k_full = torch.fft.fftfreq(T, d=dt, device=z.device, dtype=t_eval.dtype) * (2.0 * math.pi)
        # Keep the lowest `modes` positive and negative frequencies symmetrically.
        half = min(self.modes, T // 2)
        if half < 1:
            return self.channel_mix(f)
        k_idx = torch.cat([
            torch.arange(0, half, device=z.device),
            torch.arange(T - half, T, device=z.device),
        ]) if 2 * half <= T else torch.arange(0, T, device=z.device)
        k = k_full[k_idx]  # (K,)
        K = k.shape[0]
        dk = (2.0 * math.pi) / (T * dt)

        # Normalize (t, k) to [-1, 1] for B-spline grid coverage
        t_span = (t_eval[-1] - t_eval[0]).clamp_min(1e-8)
        t_norm = 2.0 * (t_eval - t_eval[0]) / t_span - 1.0
        k_max = k.abs().max().clamp_min(1e-8)
        k_norm = k / k_max

        T_grid = t_norm.view(T, 1).expand(T, K)
        K_grid = k_norm.view(1, K).expand(T, K)
        tk_pairs = torch.stack([T_grid.reshape(-1), K_grid.reshape(-1)], dim=1).to(t_eval.dtype)

        # Symbol a(t, k): (T, K, C) complex
        sym_raw = self.symbol_net(tk_pairs).to(z.dtype).view(T, K, 2, C)
        a_cplx = torch.complex(sym_raw[:, :, 0, :], sym_raw[:, :, 1, :]).to(cdtype)

        # Factored DFT: f_hat(b, c, k) = sum_m f(b, c, m) exp(-i k t_m)
        phase = torch.outer(t_eval, k)  # (T, K)
        exp_neg = torch.exp(-1j * phase.to(cdtype))  # (T, K)
        exp_pos = torch.conj(exp_neg)                # (T, K)

        f_hat = torch.einsum("bcm,mk->bck", z.to(cdtype), exp_neg)
        # g(b, c, n) = factor * sum_k a(n, k, c) * f_hat(b, c, k) * exp(+i k t_n)
        factor = (dt * dk) / (2.0 * math.pi)
        basis = a_cplx * exp_pos.unsqueeze(-1)  # (T, K, C)
        g = factor * torch.einsum("bck,tkc->bct", f_hat, basis).real

        return self.channel_mix(g.to(orig_dtype))


class KanoLayer(nn.Module):
    """Single KANO layer: Kohn-Nirenberg PDO + residual pointwise activation."""

    def __init__(self, width, modes=24, use_kan_symbol=True, symbol_hidden=16):
        super().__init__()
        self.pdo = KohnNirenbergPDO(width, modes=modes, use_kan_symbol=use_kan_symbol,
                                    symbol_hidden=symbol_hidden)
        self.w = nn.Conv1d(width, width, 1)

    def forward(self, f, t):
        return F.gelu(self.pdo(f, t) + self.w(f))


class KANO(nn.Module):
    """Kolmogorov-Arnold Neural Operator adapted to the unified ODE task contract."""

    def __init__(self, num_vars=39, param_dim=141, width=64, modes=16, n_blocks=2,
                 use_kan_symbol=True, symbol_hidden=16):
        super().__init__()
        if width < 1 or modes < 1 or n_blocks < 1:
            raise ValueError("width, modes, and n_blocks must be positive")
        self.num_vars = num_vars
        self.param_dim = param_dim
        self.lift = nn.Conv1d(num_vars + param_dim + 1, width, 1)
        self.layers = nn.ModuleList([
            KanoLayer(width, modes=modes, use_kan_symbol=use_kan_symbol,
                      symbol_hidden=symbol_hidden)
            for _ in range(n_blocks)
        ])
        self.proj_mid = nn.Conv1d(width, max(width, 64), 1)
        self.proj_out = nn.Conv1d(max(width, 64), num_vars, 1)

    def forward(self, x, params, return_features=False):
        grid = joint_condition_grid(x, params, self.num_vars, self.param_dim, uniform=True)
        t_ref = x[0, 0, 1, :]
        h = self.lift(grid)
        for layer in self.layers:
            h = layer(h, t_ref)
        latent = F.gelu(self.proj_mid(h))
        out = self.proj_out(latent)
        if return_features:
            return out, latent
        return out

    def forward_ic_time(self, x, params):
        return self.forward(x, params)
