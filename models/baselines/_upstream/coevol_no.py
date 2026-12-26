"""Official CoEvol-NO core (Zeng et al., ICML 2026).

Source: https://github.com/IDLE-Cloud/CoEvol-NO
Extracted from:
- ``coevol_no/layers.py`` (``LayerScale``)
- ``coevol_no/analytical.py`` (``compute_s_gradient_analytical``, ``compute_x_gradient_analytical``)
- ``coevol_no/attention.py`` (``DualExactStateAttention``)
- ``coevol_no/blocks.py`` (``DualExactBlock``)

``timm`` dependencies (``DropPath``, ``Mlp``) are replaced by minimal inline
PyTorch equivalents; analytical PC gradients run in float32 for BF16 stability.
"""
import torch
from torch import nn
from torch.nn import functional as F


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.eta = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.eta


class _Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, act_layer=nn.GELU):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def _softmax_backward(grad_output, softmax_output):
    dot = (grad_output * softmax_output).sum(dim=-1, keepdim=True)
    return softmax_output * (grad_output - dot)


def compute_s_gradient_analytical(attn, x_lat, x_tok):
    """Exact analytical gradient of L_S w.r.t. S (matches autograd)."""
    B, M, C_lat = x_lat.shape
    N = x_tok.shape[1]
    H = attn.num_heads
    D = C_lat // H

    q = attn.q_lat_proj(x_lat).reshape(B, M, H, D).permute(0, 2, 1, 3)
    k = attn.k_tok_proj(x_tok).reshape(B, N, H, D).permute(0, 2, 1, 3)
    v = attn.v_tok_proj(x_tok).reshape(B, N, H, D).permute(0, 2, 1, 3)

    scores = (q @ k.transpose(-2, -1)) * attn.scale_lat
    A = scores.softmax(dim=-1)
    S_pred = (A @ v).transpose(1, 2).reshape(B, M, C_lat)

    if attn.s_loss_type == "l2":
        residual = x_lat - S_pred
        grad_direct = residual
        grad_S_pred = -residual
    elif attn.s_loss_type == "dot product":
        grad_direct = -S_pred
        grad_S_pred = -x_lat
    else:
        raise ValueError(f"Unknown s_loss_type: {attn.s_loss_type}")

    if attn.s_approximate:
        return grad_direct, S_pred

    grad_S_pred_mh = grad_S_pred.reshape(B, M, H, D).permute(0, 2, 1, 3)
    grad_A = grad_S_pred_mh @ v.transpose(-2, -1)
    grad_scores = _softmax_backward(grad_A, A)
    grad_q = (grad_scores @ k) * attn.scale_lat
    grad_q_flat = grad_q.transpose(1, 2).reshape(B, M, C_lat)
    grad_indirect = grad_q_flat @ attn.q_lat_proj.weight
    return grad_direct + grad_indirect, S_pred


def compute_x_gradient_analytical(attn, x_lat, x_tok, delta_S):
    """Exact or first-order analytical gradient of L_X w.r.t. X."""
    B, N, C_tok = x_tok.shape
    M = x_lat.shape[1]
    H = attn.num_heads
    D = C_tok // H

    q = attn.q_tok_proj(x_tok).reshape(B, N, H, D).permute(0, 2, 1, 3)
    k = attn.k_lat_proj(x_lat).reshape(B, M, H, D).permute(0, 2, 1, 3)
    v = attn.v_lat_proj(delta_S).reshape(B, M, H, D).permute(0, 2, 1, 3)

    if not attn.x_exact_update:
        delta = F.scaled_dot_product_attention(q, k, v)
        return delta.transpose(1, 2).reshape(B, N, C_tok), None

    scores = (q @ k.transpose(-2, -1)) * attn.scale_tok
    A = scores.softmax(dim=-1)
    X_pred = (A @ v).transpose(1, 2).reshape(B, N, C_tok)

    if attn.x_loss_type == "l2":
        residual = x_tok - X_pred
        grad_direct = residual
        grad_X_pred = -residual
    elif attn.x_loss_type == "dot product":
        grad_direct = -X_pred
        grad_X_pred = -x_tok
    else:
        raise ValueError(f"Unknown x_loss_type: {attn.x_loss_type}")

    grad_X_pred_mh = grad_X_pred.reshape(B, N, H, D).permute(0, 2, 1, 3)
    grad_A = grad_X_pred_mh @ v.transpose(-2, -1)
    grad_scores = _softmax_backward(grad_A, A)
    grad_q = (grad_scores @ k) * attn.scale_tok
    grad_q_flat = grad_q.transpose(1, 2).reshape(B, N, C_tok)
    grad_indirect = grad_q_flat @ attn.q_tok_proj.weight
    return grad_direct + grad_indirect, X_pred


class DualExactStateAttention(nn.Module):
    """Official ``DualExactStateAttention`` with analytical Predictor-Corrector updates."""

    def __init__(self, dim_lat, dim_tok, num_heads=4, qkv_bias=False,
                 s_loss_type="dot product", s_momentum_beta=0.9, s_eta_init=1e-5,
                 x_loss_type="dot product", x_momentum_beta=0.0, x_eta_init=1e-5,
                 x_exact_update=False, s_approximate=False):
        super().__init__()
        self.num_heads = num_heads
        self.s_loss_type = s_loss_type
        self.s_momentum_beta = s_momentum_beta
        self.s_approximate = s_approximate
        self.x_loss_type = x_loss_type
        self.x_momentum_beta = x_momentum_beta
        self.x_exact_update = x_exact_update

        head_dim_lat = dim_lat // num_heads
        head_dim_tok = dim_tok // num_heads

        self.q_lat_proj = nn.Linear(dim_lat, dim_lat, bias=qkv_bias)
        self.k_tok_proj = nn.Linear(dim_tok, dim_lat, bias=qkv_bias)
        self.v_tok_proj = nn.Linear(dim_tok, dim_lat, bias=qkv_bias)
        self.scale_lat = head_dim_lat ** -0.5
        self.eta_s = nn.Parameter(s_eta_init * torch.ones(dim_lat))

        self.q_tok_proj = nn.Linear(dim_tok, dim_tok, bias=qkv_bias)
        self.k_lat_proj = nn.Linear(dim_lat, dim_tok, bias=qkv_bias)
        self.v_lat_proj = nn.Linear(dim_lat, dim_tok, bias=qkv_bias)
        self.proj_tok = nn.Linear(dim_tok, dim_tok)
        self.scale_tok = head_dim_tok ** -0.5
        self.eta_x = nn.Parameter(x_eta_init * torch.ones(dim_tok))

    def forward(self, x_lat, x_tok, momentum_s_in=None, momentum_x_in=None):
        if momentum_s_in is None:
            momentum_s_in = torch.zeros_like(x_lat)
        if momentum_x_in is None:
            momentum_x_in = torch.zeros_like(x_tok)

        grad_S, _ = compute_s_gradient_analytical(self, x_lat, x_tok)
        momentum_s_out = self.s_momentum_beta * momentum_s_in + grad_S
        delta_S = momentum_s_out
        x_lat_final = x_lat - self.eta_s * delta_S

        grad_X, _ = compute_x_gradient_analytical(self, x_lat_final, x_tok, delta_S)
        if self.x_exact_update:
            momentum_x_out = self.x_momentum_beta * momentum_x_in + grad_X
            x_tok_final = x_tok - self.eta_x * momentum_x_out
        else:
            momentum_x_out = self.x_momentum_beta * momentum_x_in + self.proj_tok(grad_X)
            x_tok_final = x_tok + momentum_x_out

        return x_lat_final, x_tok_final, momentum_s_out, momentum_x_out


class DualExactBlock(nn.Module):
    """Official ``DualExactBlock`` (Pre-Norm + LayerScale + residual in raw token space)."""

    def __init__(self, dim_lat, dim_tok, num_heads=4, mlp_ratio=1.0,
                 init_values=1e-5, qkv_bias=False,
                 x_exact_update=False, s_approximate=False, drop_path=0.0):
        super().__init__()
        self.drop_path = drop_path
        self.norm_lat = nn.LayerNorm(dim_lat)
        self.norm_tok = nn.LayerNorm(dim_tok)
        self.cross_attn = DualExactStateAttention(
            dim_lat=dim_lat, dim_tok=dim_tok, num_heads=num_heads,
            qkv_bias=qkv_bias, x_exact_update=x_exact_update,
            s_approximate=s_approximate,
        )
        self.ls_tok1 = LayerScale(dim_tok, init_values)
        self.norm_tok2 = nn.LayerNorm(dim_tok)
        self.mlp_tok = _Mlp(dim_tok, int(dim_tok * mlp_ratio))
        self.ls_tok2 = LayerScale(dim_tok, init_values)

    def _drop(self, x):
        if not self.training or not self.drop_path:
            return x
        keep = 1.0 - self.drop_path
        return x * x.new_empty((x.size(0), 1, 1)).bernoulli_(keep).div_(keep)

    def forward(self, x_lat, x_tok, momentum_s, momentum_x):
        x_tok_raw = x_tok
        x_tok_norm = self.norm_tok(x_tok_raw)
        x_lat, x_tok_norm_updated, momentum_s, momentum_x = self.cross_attn(
            self.norm_lat(x_lat), x_tok_norm, momentum_s, momentum_x
        )
        x_tok = x_tok_raw + self._drop(self.ls_tok1(x_tok_norm_updated - x_tok_norm))
        x_tok = x_tok + self._drop(self.ls_tok2(self.mlp_tok(self.norm_tok2(x_tok))))
        return x_lat, x_tok, momentum_s, momentum_x
