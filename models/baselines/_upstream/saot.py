"""Official SAOT 1D core (Zhou et al., AAAI 2026).

Source: https://github.com/chenhong-zhou/SAOT
Extracted from:
- ``model/torch_wavelets_1D.py`` (``DWT_1D``, ``IDWT_1D``)
- ``model/linear_transformers/attention/linear_attention.py`` (ELU+1 feature map)
- ``model/Spectral_Attention.py`` (``Spectral_Attention_Irregular_Mesh``)
- ``model/SAOT_Irregular_Mesh.py`` (``SAOT_Transformer_block``)

Only ``timm`` (replaced with ``nn.init.trunc_normal_``) and ``fast-transformers``
boilerplate wrappers are omitted; FFT/DWT run in float32 for BF16 safety.
"""
import math
import pywt
import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd import Function


class _DWT1DFunction(Function):
    @staticmethod
    def forward(ctx, x, w_ll, w_hh):
        x = x.contiguous()
        ctx.save_for_backward(w_ll, w_hh)
        ctx.shape = x.shape
        dim = x.shape[1]
        x_ll = F.conv1d(x, w_ll.expand(dim, -1, -1), stride=2, groups=dim)
        x_hh = F.conv1d(x, w_hh.expand(dim, -1, -1), stride=2, groups=dim)
        return torch.cat([x_ll, x_hh], dim=1)

    @staticmethod
    def backward(ctx, dx):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        w_ll, w_hh = ctx.saved_tensors
        B, C, N = ctx.shape
        dx = dx.view(B, 2, -1, N // 2).transpose(1, 2).reshape(B, -1, N // 2)
        filters = torch.cat([w_ll, w_hh], dim=0).repeat(C, 1, 1)
        return F.conv_transpose1d(dx, filters, stride=2, groups=C), None, None


class _IDWT1DFunction(Function):
    @staticmethod
    def forward(ctx, x, filters):
        ctx.save_for_backward(filters)
        ctx.shape = x.shape
        B, _, N = x.shape
        x = x.view(B, 2, -1, N).transpose(1, 2)
        C = x.shape[1]
        x = x.reshape(B, -1, N)
        return F.conv_transpose1d(x, filters.repeat(C, 1, 1), stride=2, groups=C)

    @staticmethod
    def backward(ctx, dx):
        if not ctx.needs_input_grad[0]:
            return None, None
        (filters,) = ctx.saved_tensors
        B, C, N = ctx.shape
        C = C // 2
        dx = dx.contiguous()
        w_ll, w_hh = torch.unbind(filters, dim=0)
        x_ll = F.conv1d(dx, w_ll.unsqueeze(1).expand(C, -1, -1), stride=2, groups=C)
        x_hh = F.conv1d(dx, w_hh.unsqueeze(1).expand(C, -1, -1), stride=2, groups=C)
        return torch.cat([x_ll, x_hh], dim=1), None


class DWT1D(nn.Module):
    def __init__(self, wave="haar"):
        super().__init__()
        w = pywt.Wavelet(wave)
        dec_hi = torch.tensor(w.dec_hi[::-1], dtype=torch.float32)
        dec_lo = torch.tensor(w.dec_lo[::-1], dtype=torch.float32)
        self.register_buffer("w_ll", dec_lo.unsqueeze(0).unsqueeze(0))
        self.register_buffer("w_hh", dec_hi.unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        return _DWT1DFunction.apply(x, self.w_ll.to(x.dtype), self.w_hh.to(x.dtype))


class IDWT1D(nn.Module):
    def __init__(self, wave="haar"):
        super().__init__()
        w = pywt.Wavelet(wave)
        rec_hi = torch.tensor(w.rec_hi, dtype=torch.float32)
        rec_lo = torch.tensor(w.rec_lo, dtype=torch.float32)
        filters = torch.cat([rec_lo.unsqueeze(0).unsqueeze(1), rec_hi.unsqueeze(0).unsqueeze(1)], dim=0)
        self.register_buffer("filters", filters)

    def forward(self, x):
        return _IDWT1DFunction.apply(x, self.filters.to(x.dtype))


def _unmasked_linear_attention(q, k, v, eps=1e-6):
    # q, k, v: (B, N, H, D) — ELU+1 feature map from fast-transformers LinearAttention.
    Q = F.elu(q) + 1.0
    K = F.elu(k) + 1.0
    KV = torch.einsum("nshd,nshm->nhmd", K, v)
    Z = 1.0 / (torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + eps)
    return torch.einsum("nlhd,nhmd,nlh->nlhm", Q, KV, Z).contiguous()


class SpectralAttention1D(nn.Module):
    """Official ``Spectral_Attention_Irregular_Mesh`` (Fourier + 1D Wavelet + Gated Fusion)."""

    def __init__(self, hidden_size, num_blocks=4, hard_thresholding_fraction=1.0,
                 hidden_size_factor=1, is_filter=False):
        super().__init__()
        if hidden_size % num_blocks != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_blocks ({num_blocks})")
        if hidden_size < 2 or hidden_size % 2 != 0:
            raise ValueError("hidden_size must be an even integer >= 2")

        self.hidden_size = hidden_size
        self.num_blocks = num_blocks
        self.block_size = hidden_size // num_blocks
        self.hard_thresholding_fraction = hard_thresholding_fraction
        self.hidden_size_factor = hidden_size_factor
        self.num_heads = num_blocks
        self.is_filter = is_filter

        self.w1 = nn.Parameter(0.02 * torch.randn(2, num_blocks, self.block_size, self.block_size * hidden_size_factor))
        self.b1 = nn.Parameter(0.02 * torch.randn(2, num_blocks, self.block_size * hidden_size_factor))
        self.w2 = nn.Parameter(0.02 * torch.randn(2, num_blocks, self.block_size * hidden_size_factor, self.block_size))
        self.b2 = nn.Parameter(0.02 * torch.randn(2, num_blocks, self.block_size))

        self.dwt = DWT1D(wave="haar")
        self.idwt = IDWT1D(wave="haar")

        self.reduce = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size // 2, kernel_size=1),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(inplace=True),
        )
        if self.is_filter:
            self.filter = nn.Sequential(
                nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
                nn.BatchNorm1d(hidden_size),
            )
        self.qkv = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 3),
        )
        self.proj = nn.Linear(hidden_size + hidden_size // 2, hidden_size)
        self.merge_linear = nn.Linear(hidden_size * 2, hidden_size)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        # x: (B, N, C)
        x_ori = x
        B, N, C = x.shape
        orig_dtype = x.dtype

        # --- Fourier Attention ---
        xf = x if orig_dtype == torch.float64 else x.float()
        x_ft = torch.fft.rfft(xf, dim=1, norm="ortho")
        K = x_ft.shape[1]
        x_ft = x_ft.reshape(B, K, self.num_blocks, self.block_size)

        w1 = self.w1.to(xf.dtype)
        b1 = self.b1.to(xf.dtype)
        w2 = self.w2.to(xf.dtype)
        b2 = self.b2.to(xf.dtype)

        o1_real = torch.zeros(B, K, self.num_blocks, self.block_size * self.hidden_size_factor, device=x.device, dtype=xf.dtype)
        o1_imag = torch.zeros_like(o1_real)
        o2_real = torch.zeros_like(x_ft.real)
        o2_imag = torch.zeros_like(x_ft.imag)

        kept_modes = max(1, int(K * self.hard_thresholding_fraction))
        o1_real[:, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo", x_ft[:, :kept_modes].real, w1[0])
            - torch.einsum("...bi,bio->...bo", x_ft[:, :kept_modes].imag, w1[1])
            + b1[0]
        )
        o1_imag[:, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo", x_ft[:, :kept_modes].imag, w1[0])
            + torch.einsum("...bi,bio->...bo", x_ft[:, :kept_modes].real, w1[1])
            + b1[1]
        )
        o2_real[:, :kept_modes] = (
            torch.einsum("...bi,bio->...bo", o1_real[:, :kept_modes], w2[0])
            - torch.einsum("...bi,bio->...bo", o1_imag[:, :kept_modes], w2[1])
            + b2[0]
        )
        o2_imag[:, :kept_modes] = (
            torch.einsum("...bi,bio->...bo", o1_imag[:, :kept_modes], w2[0])
            + torch.einsum("...bi,bio->...bo", o1_real[:, :kept_modes], w2[1])
            + b2[1]
        )

        x_cplx = torch.complex(o2_real, o2_imag).reshape(B, K, C)
        x_fft = torch.fft.irfft(x_cplx, n=N, dim=1, norm="ortho").to(orig_dtype) + x_ori

        # --- Wavelet Attention ---
        pad_n = N % 2
        x_wav_in = x_ori.permute(0, 2, 1)
        if pad_n:
            x_wav_in = F.pad(x_wav_in, (0, 1), mode="replicate")
        x_dwt = self.dwt(self.reduce(x_wav_in))
        if self.is_filter:
            x_dwt = self.filter(x_dwt)
        Nd = x_dwt.shape[-1]
        kv = self.qkv(x_dwt.permute(0, 2, 1)).reshape(B, Nd, 3, self.num_heads, C // self.num_heads)
        q, k, v = kv[:, :, 0], kv[:, :, 1], kv[:, :, 2]
        x_dwt_attn = _unmasked_linear_attention(q, k, v).reshape(B, Nd, C).permute(0, 2, 1)
        x_idwt = self.idwt(x_dwt_attn)
        if pad_n:
            x_idwt = x_idwt[..., :-1]
        x_wave = self.proj(torch.cat([x_ori, x_idwt.transpose(1, 2)], dim=-1))

        # --- Gated Fusion ---
        weight_map = torch.sigmoid(self.merge_linear(torch.cat([x_fft, x_wave], dim=-1)))
        return weight_map * x_fft + (1.0 - weight_map) * x_wave


class SAOTBlock(nn.Module):
    """Official ``SAOT_Transformer_block``."""

    def __init__(self, hidden_dim, num_heads=4, mlp_ratio=1.0, is_filter=False):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.attn = SpectralAttention1D(hidden_dim, num_blocks=num_heads, is_filter=is_filter)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, int(hidden_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(hidden_dim * mlp_ratio), hidden_dim),
        )

    def forward(self, fx):
        fx = self.attn(self.ln_1(fx)) + fx
        fx = self.mlp(self.ln_2(fx)) + fx
        return fx
