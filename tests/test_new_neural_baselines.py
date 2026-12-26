"""Contracts, latent-feature interfaces, and numerical parity tests for newly added neural baselines."""
import math
import pytest
import torch
from budding_yeast_v2.models.baselines import BASELINE_REGISTRY, build_baseline
from budding_yeast_v2.models.baselines.kano import KohnNirenbergPDO
from budding_yeast_v2.models.baselines.laplace_no import PR
from budding_yeast_v2.models.baselines._upstream.coevol_no import DualExactStateAttention
from budding_yeast_v2.models.yeast_lit_module import YeastLitModule


NEW_BASELINES = ('latent_no', 'laplace_no', 'fnox', 'hp_fnox', 'hp_fnoc', 'saot', 'coevol_no', 'kano')


@pytest.mark.parametrize('name', NEW_BASELINES)
def test_return_features_matches_forward_and_shape(name):
    model = build_baseline(name, num_vars=4, param_dim=6, width=8, n_blocks=2, modes=4, seq_len=32)
    model.eval()
    initial = torch.randn(2, 4)
    times = torch.linspace(0, 1, 32).expand(2, 4, -1)
    x = torch.stack((initial.unsqueeze(-1).expand_as(times), times), dim=2)
    p = torch.randn(2, 6)
    with torch.no_grad():
        out_plain = model(x, p)
        out_feat, latent = model(x, p, return_features=True)
    assert out_plain.shape == (2, 4, 32)
    assert latent.ndim == 3 and latent.shape[0] == 2 and latent.shape[2] == 32
    assert torch.isfinite(out_feat).all() and torch.isfinite(latent).all()
    torch.testing.assert_close(out_plain, out_feat, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('name', NEW_BASELINES)
def test_fission_16var_58param_300step_contract(name):
    model = YeastLitModule(
        model_name=name, num_vars=16, param_dim=58, width=8, n_blocks=2, modes=4,
        seq_len=300, loss_type='mse_only', system_id='fission',
    )
    x = torch.zeros(1, 16, 2, 300)
    x[:, :, 0, :] = 0.1
    x[:, :, 1, :] = torch.linspace(0, 1, 300)
    with torch.no_grad():
        out = model(x, torch.ones(1, 58) * 0.1)
    assert out.shape == (1, 16, 300) and torch.isfinite(out).all()


@pytest.mark.parametrize('name', NEW_BASELINES)
def test_bf16_autocast_forward_backward_finite(name):
    model = build_baseline(name, num_vars=3, param_dim=5, width=8, n_blocks=2, modes=4, seq_len=32)
    initial = torch.randn(2, 3)
    times = torch.linspace(0, 1, 32).expand(2, 3, -1)
    x = torch.stack((initial.unsqueeze(-1).expand_as(times), times), dim=2)
    p = torch.randn(2, 5)
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        out = model(x, p)
        loss = out.float().square().mean()
    assert out.shape == (2, 3, 32) and torch.isfinite(out.float()).all()
    loss.backward()
    assert all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None)


def test_saot_handles_odd_sequence_length():
    model = build_baseline('saot', num_vars=3, param_dim=5, width=8, n_blocks=2, modes=4, seq_len=33)
    times = torch.linspace(0, 1, 33).expand(2, 3, -1)
    x = torch.stack((torch.randn(2, 3, 1).expand_as(times), times), dim=2)
    p = torch.randn(2, 5)
    out = model(x, p)
    assert out.shape == (2, 3, 33) and torch.isfinite(out).all()


def test_kano_factored_pdo_matches_naive_o_n3_definition():
    torch.manual_seed(0)
    T, C, modes = 16, 3, 4
    pdo = KohnNirenbergPDO(width=C, modes=modes, use_kan_symbol=False, symbol_hidden=8)
    f = torch.randn(2, C, T)
    t = torch.linspace(0, 1, T)

    # Naive O(N^3) formula directly from KANO_G_1.ipynb (same frequency subset)
    dt = (t[1] - t[0]).item()
    k_full = torch.fft.fftfreq(T, d=dt) * (2.0 * math.pi)
    k_idx = torch.cat([torch.arange(0, modes), torch.arange(T - modes, T)])
    k = k_full[k_idx]
    K = k.shape[0]
    dk = (2.0 * math.pi) / (T * dt)
    t_norm = 2.0 * (t - t[0]) / (t[-1] - t[0]) - 1.0
    k_norm = k / k.abs().max()
    tk = torch.stack([t_norm.view(T, 1).expand(T, K).reshape(-1),
                      k_norm.view(1, K).expand(T, K).reshape(-1)], dim=1)
    sym_raw = pdo.symbol_net(tk).view(T, K, 2, C)
    a = torch.complex(sym_raw[:, :, 0, :], sym_raw[:, :, 1, :])
    exp_kxy = torch.exp(1j * k.view(1, 1, K) * (t.view(T, 1, 1) - t.view(1, T, 1)))
    # g[b, c, n] = factor * sum_{m, k} a[n, k, c] * f[b, c, m] * exp_kxy[n, m, k]
    g_naive = ((dt * dk) / (2.0 * math.pi)) * torch.einsum(
        'nkc,bcm,nmk->bcn', a, f.to(torch.cfloat), exp_kxy
    ).real
    expected = pdo.channel_mix(g_naive)
    actual = pdo(f, t)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_coevol_no_analytical_s_gradient_matches_autograd():
    from budding_yeast_v2.models.baselines._upstream.coevol_no import compute_s_gradient_analytical
    torch.manual_seed(0)
    attn = DualExactStateAttention(dim_lat=8, dim_tok=8, num_heads=2, x_exact_update=True, s_approximate=False)
    x_lat = torch.randn(2, 6, 8, requires_grad=True)
    x_tok = torch.randn(2, 12, 8)
    grad_ana, _ = compute_s_gradient_analytical(attn, x_lat, x_tok)

    # Autograd reference
    B, M, C = x_lat.shape
    N = x_tok.shape[1]
    q = attn.q_lat_proj(x_lat).reshape(B, M, 2, 4).permute(0, 2, 1, 3)
    k = attn.k_tok_proj(x_tok).reshape(B, N, 2, 4).permute(0, 2, 1, 3)
    v = attn.v_tok_proj(x_tok).reshape(B, N, 2, 4).permute(0, 2, 1, 3)
    s_pred = ((q @ k.transpose(-2, -1) * attn.scale_lat).softmax(-1) @ v).transpose(1, 2).reshape(B, M, C)
    loss = -torch.einsum('bmd,bmd->b', x_lat, s_pred).sum()
    grad_auto = torch.autograd.grad(loss, x_lat)[0]
    torch.testing.assert_close(grad_ana, grad_auto, atol=1e-5, rtol=1e-5)


def test_hp_fnoc_compatible_with_sampling_gradient_bank_head():
    model = BASELINE_REGISTRY['hp_fnoc'](num_vars=4, param_dim=6, width=8, modes=4, n_blocks=2)
    assert hasattr(model, 'project') and isinstance(model.project[-1], torch.nn.Conv1d)
