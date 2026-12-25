"""Deterministic last-layer NTK + MinVar, adapted from biologicalML/transport_ntk.

For a shared pointwise linear FNO head, the Jacobian trace kernel is
C * sum_t (1 + <hidden_i(t), hidden_j(t)>), including the bias. This follows
train/ntk.py:get_ntk_matrix (ordinary NTK control) with unit GP regularization.
There is no quantile model or transport distribution in this adaptation.
"""
import torch

from ..contracts import SamplingResult


def _hidden(predictor, inputs):
    result = None
    offset = 0
    for start, h in predictor.batches(inputs, latent=True):
        if start != offset or h.ndim != 3:
            raise ValueError('Expected consecutive [batch, hidden, time] features')
        if result is None:
            result = torch.empty((len(inputs.ids), *h.shape[1:]), dtype=h.dtype, device='cpu')
        result[start:start + len(h)].copy_(h)
        offset += len(h)
    if offset != len(inputs.ids) or not offset:
        raise ValueError('Incomplete or empty NTK feature bank')
    return result


def _kernel(x, y, device, channels, block=1024):
    """Tile the hidden dimension to avoid a full float64 GPU feature bank."""
    if channels < 1 or x.ndim != 3 or x.shape[1:] != y.shape[1:]:
        raise ValueError('Incompatible hidden feature shapes')
    gram = torch.full((len(x), len(y)), channels * x.shape[-1], dtype=torch.float64, device=device)
    for a, b in zip(x.flatten(1).split(block, 1), y.flatten(1).split(block, 1), strict=True):
        u = a.to(device=device, dtype=gram.dtype)
        v = u if x is y else b.to(device=device, dtype=gram.dtype)
        gram.addmm_(u, v.T, alpha=channels)
    return gram


def _posterior(train, pool, device, channels):
    # S = previous queries, C = candidates. For unit observation variance,
    # P_SC = (K_SS + I)^-1 K_SC. Targets include both S and C, as in MinVar.
    kss = _kernel(train, train, device, channels)
    kss.diagonal().add_(1.)
    factor = torch.linalg.cholesky(kss)
    del kss
    ksc = _kernel(train, pool, device, channels)
    cross = torch.cholesky_solve(ksc, factor)
    del factor
    cov = _kernel(pool, pool, device, channels)
    cov.addmm_(ksc.T, cross, alpha=-1.)
    return cov, cross


def _minvar_steps(cov, cross, budget):
    """Yield pool index and trace reduction, updating the two Gram matrices in place."""
    if not 0 < budget <= len(cov):
        raise ValueError('Invalid MinVar budget')
    # H = P_:C.T @ P_:C. After choosing j, P_:C -= P_:j u.T.
    # Thus H -= u v.T + v u.T where v = H_:j - H_jj u / 2.
    h = cross.T @ cross
    h.addmm_(cov.T, cov)
    selected = torch.zeros(len(cov), device=cov.device, dtype=torch.bool)
    for _ in range(budget):
        denom = cov.diagonal() + 1.
        gains = h.diagonal() / denom
        gains.masked_fill_(selected, -torch.inf)
        j = int(gains.argmax())
        if not torch.isfinite(gains[j]) or gains[j] < 0 or denom[j] <= 0:
            raise FloatingPointError('Invalid NTK posterior variance reduction')
        yield j, float(gains[j])
        selected[j] = True
        column = cov[:, j].clone()
        u = column / denom[j]
        v = h[:, j] - (0.5 * h[j, j]) * u
        h.addr_(u, v, alpha=-1.)
        h.addr_(v, u, alpha=-1.)
        cov.addr_(column, u, alpha=-1.)


@torch.no_grad()
def select(context, budget):
    from budding_yeast_v2.models.baselines.fno import FNO
    member = context.predictor.members[0]
    model = getattr(member, "model", member)
    if not isinstance(model, FNO):
        raise ValueError('ntk_minvar_ll requires the temporal FNO pointwise output head')
    train = _hidden(context.predictor, context.train.inputs)
    pool = _hidden(context.predictor, context.pool)
    cov, cross = _posterior(train, pool, context.device, model.num_vars)
    steps = list(_minvar_steps(cov, cross, budget))
    return SamplingResult(context.pool.ids[[j for j, _ in steps]], diagnostics=dict(
        kernel='last_layer_ntk_trace', output_channels=model.num_vars,
        time_steps=train.shape[-1], noise_variance=1.,
        targets=len(train) + len(pool), first_gain=steps[0][1], last_gain=steps[-1][1]))
