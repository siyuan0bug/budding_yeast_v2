"""hpFNOx family (Jing et al., ICLR 2026) adapted to 1D temporal ODE tasks.

Source: https://github.com/kl-misl/hpFNOx
Paper: "Extending Fourier Neural Operators for Parameterized and Coupled PDEs"

Implements the three complementary variants recommended for V-variable coupled,
parameterized dynamical systems:
- ``FNOx``   : Coupled spectral convolution (P1 + L2 + G_coupled + Q2c w/ LayerNorm),
               no hypernetwork shift modulation.
- ``hpFNOx`` : FNOx + lightweight linear hypernetwork producing per-layer additive
               shifts ``s_l(t, params)`` inside each Fourier layer (paper flagship).
- ``hpFNOc`` : Standard multi-channel FNO + lightweight linear hypernetwork additive
               shifts ``s_l(t, params)``, isolating shift modulation vs ``fno``.

Note on complexity for V=39:
In the official 2-variable code, ``CoupledMLPSpectralConv1d`` flattens ``V * W``
channels into a complex linear encoder/decoder. For large ``V`` (e.g. Budding V=39),
we keep each variable's latent width compact (``var_width``) and map through a
low-cost spectral bottleneck ``spectral_dim`` so parameter count remains comparable
to the standard ``fno`` baseline while preserving exact cross-variable spectral mixing.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .common import joint_condition_grid
from .fno import SpectralConv1d


class ComplexLinear(nn.Module):
    """Complex-valued linear layer operating in complex64/complex128 for BF16 safety."""

    def __init__(self, in_features, out_features, paper=False):
        super().__init__()
        if paper:
            linear = nn.Linear(in_features, out_features)
            self.weight = nn.Parameter(linear.weight.detach().to(torch.cfloat))
            self.bias = nn.Parameter(linear.bias.detach().to(torch.cfloat))
            return
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, dtype=torch.cfloat) * (in_features ** -0.5) * 0.5
        )
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))

    def forward(self, z):
        # z: (B, C_in, K) complex
        cdtype = z.dtype
        w = self.weight.to(cdtype)
        b = self.bias.to(cdtype)
        return torch.einsum("bck,oc->bok", z, w) + b.unsqueeze(0).unsqueeze(-1)


class CoupledMLPSpectralConv1d(nn.Module):
    """Fourier-domain coupling layer from Jing et al. (ICLR 2026).

    Each variable is Fourier-transformed independently, concatenated in frequency
    space, mixed through a linear encoder -> mode-wise kernel R -> linear decoder,
    and inverse-transformed back per variable.
    """

    def __init__(self, num_vars, var_width, modes, spectral_dim=None, paper=False):
        super().__init__()
        if num_vars < 1 or var_width < 1 or modes < 1:
            raise ValueError("num_vars, var_width, and modes must be positive")
        self.num_vars = num_vars
        self.var_width = var_width
        self.modes = modes
        total_channels = num_vars * var_width
        if spectral_dim is None:
            # Matches official 2-variable reduction factor when V*W is small,
            # while staying tractable for V=39.
            spectral_dim = min(max(var_width, 16), total_channels)
        self.spectral_dim = spectral_dim

        self.paper = paper
        self.encoder = ComplexLinear(total_channels, spectral_dim, paper)
        self.scale = 1.0 / (spectral_dim * spectral_dim)
        self.weights = nn.Parameter(
            self.scale * torch.rand(spectral_dim, spectral_dim, modes, dtype=torch.cfloat)
        )
        self.decoder = ComplexLinear(spectral_dim, total_channels, paper)

    def forward(self, x):
        # x: (B, V, W, T)
        B, V, W, T = x.shape
        orig_dtype = x.dtype
        z = x if orig_dtype == torch.float64 else x.float()
        spectrum = torch.fft.rfft(z, dim=-1)  # (B, V, W, K)
        K = spectrum.shape[-1]
        count = min(self.modes, K)

        flat_spec = spectrum.reshape(B, V * W, K)
        mixed = self.encoder(flat_spec[..., :count])
        out_mixed = torch.einsum(
            "bik,iok->bok", mixed, self.weights[..., :count].to(mixed.dtype)
        )
        # The author's affine decoder also contributes bias above the cutoff.
        if self.paper:
            out_flat = self.decoder(F.pad(out_mixed, (0, K - count)))
        else:
            out_flat = torch.zeros_like(flat_spec)
            out_flat[..., :count] = self.decoder(out_mixed)
        out_spec = out_flat.reshape(B, V, W, K)
        return torch.fft.irfft(out_spec, n=T, dim=-1).to(orig_dtype)


class _FNOxBase(nn.Module):
    """Shared P1 + L2 + G_coupled + Q2c (w/ LayerNorm) backbone."""

    def __init__(
        self,
        num_vars=39,
        param_dim=141,
        width=64,
        modes=24,
        n_blocks=4,
        padding=8,
        var_width=None,
        spectral_dim=None,
        use_hyper_shift=False,
        paper=False,
    ):
        super().__init__()
        if n_blocks < 1 or padding < 0:
            raise ValueError("n_blocks must be positive and padding nonnegative")
        self.num_vars = num_vars
        self.param_dim = param_dim
        self.n_blocks = n_blocks
        self.padding = padding
        self.use_hyper_shift = use_hyper_shift

        # Per-variable latent width: compact by default so V=39 stays tractable.
        if var_width is None:
            var_width = max(4, min(width, 8))
        self.var_width = var_width
        self.paper = paper
        self.basis_dim = width if paper else max(16, min(64, width))

        # P1: shared lift across variables taking [y0_v, params, t]
        # (preserves full conditioning while keeping the per-variable P1 structure).
        self.lift = nn.Linear(1 + param_dim + 1, var_width)

        # G_coupled: Fourier-domain cross-variable coupling layers.
        self.spectral = nn.ModuleList([
            CoupledMLPSpectralConv1d(num_vars, var_width, modes, spectral_dim=spectral_dim, paper=paper)
            for _ in range(n_blocks)
        ])

        # L2: separate pointwise linear map W_v per variable (grouped Conv1d).
        self.local = nn.ModuleList([
            nn.Conv1d(num_vars * var_width, num_vars * var_width, 1, groups=num_vars)
            for _ in range(n_blocks)
        ])

        # Q2c: separate adaptive basis and coefficients per variable + LayerNorm.
        self.q_basis = nn.Conv1d(num_vars * var_width, num_vars * self.basis_dim, 1, groups=num_vars)
        self.q_norm = nn.LayerNorm(self.basis_dim)
        self.q_coeff = nn.Conv1d(num_vars * self.basis_dim, num_vars, 1, groups=num_vars)

        if self.use_hyper_shift:
            # Lightweight linear hypernetwork producing layer-wise shifts s_l(t, params).
            self.hypernet = nn.Linear(param_dim + (2 if paper else 1), n_blocks * var_width)

    def forward(self, x, params, return_features=False):
        grid = joint_condition_grid(x, params, self.num_vars, self.param_dim, uniform=True)
        B, _, T = grid.shape
        V = self.num_vars

        # Split grid into per-variable initial value (B, V, 1, T) and shared (params, t)
        y0 = grid[:, :V, :].unsqueeze(2)  # (B, V, 1, T)
        pt = grid[:, V:, :]               # (B, P+1, T)
        pt_exp = pt.unsqueeze(1).expand(-1, V, -1, -1)  # (B, V, P+1, T)
        per_var_in = torch.cat((y0, pt_exp), dim=2)     # (B, V, P+2, T)

        # P1 shared lift: (B, V, T, P+2) -> (B, V, T, var_width) -> (B, V, var_width, T)
        h = self.lift(per_var_in.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)

        shifts = None
        if self.use_hyper_shift and self.paper:
            s = self.hypernet(per_var_in.transpose(2, 3))
            shifts = s.reshape(B, V, T, self.n_blocks, self.var_width).permute(0, 3, 1, 4, 2)
        elif self.use_hyper_shift:
            # (B, T, P+1) -> (B, T, n_blocks * var_width) -> (B, n_blocks, 1, var_width, T)
            s = self.hypernet(pt.transpose(1, 2))
            s = s.reshape(B, T, self.n_blocks, self.var_width).permute(0, 2, 3, 1)
            shifts = s.unsqueeze(2)  # (B, n_blocks, 1, var_width, T)

        if self.padding:
            h = F.pad(h, (0, self.padding))
            if shifts is not None:
                shifts = F.pad(shifts, (0, self.padding))

        for i, (spec, loc) in enumerate(zip(self.spectral, self.local)):
            h_spec = spec(h)
            h_loc = loc(h.reshape(B, V * self.var_width, -1)).reshape(B, V, self.var_width, -1)
            h = h_spec + h_loc
            if shifts is not None:
                h = h + shifts[:, i]
            if i < len(self.spectral) - 1:
                h = F.relu(h)

        if self.padding:
            h = h[..., :-self.padding]

        # Q2c projection with LayerNorm on pre-activation adaptive basis
        basis = self.q_basis(h.reshape(B, V * self.var_width, T))
        basis = basis.reshape(B, V, self.basis_dim, T).permute(0, 1, 3, 2)
        if self.paper:
            # Joint field/time/basis statistics, affine shared over fields and time.
            basis = F.layer_norm(basis, basis.shape[1:], eps=self.q_norm.eps)
            basis = F.relu(basis * self.q_norm.weight + self.q_norm.bias)
        else:
            basis = F.relu(self.q_norm(basis))
        basis_flat = basis.permute(0, 1, 3, 2).reshape(B, V * self.basis_dim, T)
        out = self.q_coeff(basis_flat)
        if return_features:
            # Pool basis representation across variables -> (B, basis_dim, T)
            latent = basis.mean(dim=1).transpose(1, 2).contiguous()
            return out, latent
        return out

    def forward_ic_time(self, x, params):
        return self.forward(x, params)


class FNOx(_FNOxBase):
    """Coupled FNOx (P1 + L2 + G_coupled + Q2c w/ LayerNorm), no hypernetwork shift."""

    def __init__(self, num_vars=39, param_dim=141, width=64, modes=24, n_blocks=4,
                 padding=8, var_width=None, spectral_dim=None):
        super().__init__(
            num_vars=num_vars, param_dim=param_dim, width=width, modes=modes,
            n_blocks=n_blocks, padding=padding, var_width=var_width,
            spectral_dim=spectral_dim, use_hyper_shift=False,
        )


class hpFNOx(_FNOxBase):
    """Hypernetwork-shift-modulated coupled FNOx (Jing et al., ICLR 2026 flagship)."""

    def __init__(self, num_vars=39, param_dim=141, width=64, modes=24, n_blocks=4,
                 padding=8, var_width=None, spectral_dim=None, paper=False):
        super().__init__(
            num_vars=num_vars, param_dim=param_dim, width=width, modes=modes,
            n_blocks=n_blocks, padding=padding, var_width=var_width,
            spectral_dim=spectral_dim, use_hyper_shift=True, paper=paper,
        )


class hpFNOc(nn.Module):
    """Standard multi-channel FNO + lightweight hypernetwork additive shifts.

    Shares the exact output ``project`` head layout of ``FNO`` so sampling
    adapters such as ``gradient_bank`` work without modification.
    """

    def __init__(self, num_vars=39, param_dim=141, width=64, modes=24, n_blocks=4, padding=8):
        super().__init__()
        if n_blocks < 1 or padding < 0:
            raise ValueError("n_blocks must be positive and padding nonnegative")
        self.num_vars = num_vars
        self.param_dim = param_dim
        self.width = width
        self.n_blocks = n_blocks
        self.padding = padding

        self.lift = nn.Conv1d(num_vars + param_dim + 1, width, 1)
        self.hypernet = nn.Linear(param_dim + 1, n_blocks * width)
        self.spectral = nn.ModuleList([SpectralConv1d(width, modes) for _ in range(n_blocks)])
        self.local = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_blocks)])
        self.project = nn.Sequential(nn.Conv1d(width, 128, 1), nn.GELU(), nn.Conv1d(128, num_vars, 1))

    def forward(self, x, params, return_features=False):
        grid = joint_condition_grid(x, params, self.num_vars, self.param_dim, uniform=True)
        B, _, T = grid.shape
        pt = grid[:, self.num_vars:, :]  # (B, P+1, T)

        h = self.lift(grid)
        shifts = self.hypernet(pt.transpose(1, 2)).reshape(B, T, self.n_blocks, self.width).permute(0, 2, 3, 1)

        if self.padding:
            h = F.pad(h, (0, self.padding))
            shifts = F.pad(shifts, (0, self.padding))

        for i, (spectral, local) in enumerate(zip(self.spectral, self.local)):
            h = spectral(h) + local(h) + shifts[:, i]
            if i < len(self.spectral) - 1:
                h = F.gelu(h)

        if self.padding:
            h = h[..., :-self.padding]

        if return_features:
            latent = self.project[1](self.project[0](h))
            return self.project[2](latent), latent
        return self.project(h)

    def forward_ic_time(self, x, params):
        return self.forward(x, params)
