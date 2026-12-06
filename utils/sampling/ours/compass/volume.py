"""Labeled-conditioned Risk-Weighted Volume / Generalized Leverage Selection.

Maximizes the heteroscedastic log-determinant volume over unit-normalized
penultimate representations conditioned on the full already-labeled cohort L:

    score(i) = r_i^alpha * h_i^T (Sigma_{L U S} + lmbda * I)^{-1} h_i

Strictly submodular (1 - 1/e greedy log-det guarantee), immune to raw Euclidean
norm hijacking (||h_i||_2 = 1), and prevents both outlier clustering (Power)
and low-order basis starvation (unnormalized LCMD).
"""
import math
import numpy as np
import torch


@torch.no_grad()
def unit_normalize_rows(features):
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2 or not arr.shape[1]:
        raise ValueError('Features must be a non-empty 2D array')
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


@torch.no_grad()
def conditioned_risk_volume_select(
    candidate_features,
    budget,
    *,
    labeled_features=None,
    risk_weights=None,
    alpha=1.0,
    lmbda=1e-4,
    step_size=10,
    device='cpu',
):
    """Greedily select `budget` unique indices via L-conditioned risk-weighted leverage."""
    n_cand = len(candidate_features)
    budget = min(int(budget), n_cand)
    if budget <= 0:
        return np.empty(0, dtype=np.int64)
    if budget == n_cand:
        return np.arange(n_cand, dtype=np.int64)

    x_np = unit_normalize_rows(candidate_features)
    d = x_np.shape[1]
    if not np.isfinite(x_np).all():
        raise ValueError('Nonfinite candidate features in conditioned_risk_volume_select')

    dev = torch.device(device if (str(device).startswith('cuda') and torch.cuda.is_available()) else 'cpu')
    x = torch.as_tensor(x_np, dtype=torch.float64, device=dev)

    if risk_weights is None:
        r_pow = torch.ones(n_cand, dtype=torch.float64, device=dev)
    else:
        r_arr = np.asarray(risk_weights, dtype=np.float64)
        if r_arr.shape != (n_cand,) or not np.isfinite(r_arr).all():
            raise ValueError('Invalid risk_weights for conditioned_risk_volume_select')
        r_pos = np.maximum(r_arr, 1e-12)
        med = float(np.median(r_pos))
        r_norm = np.clip(r_pos / max(med, 1e-12), 0.15, 10.0)
        r_pow = torch.as_tensor(np.power(r_norm, float(alpha)), dtype=torch.float64, device=dev)

    # Initialize Gram matrix with already-labeled cohort L (prevents re-querying saturated directions)
    gram = torch.zeros((d, d), dtype=torch.float64, device=dev)
    n_obs = 0
    if labeled_features is not None and len(labeled_features) > 0:
        l_np = unit_normalize_rows(labeled_features)
        if not np.isfinite(l_np).all():
            raise ValueError('Nonfinite labeled features in conditioned_risk_volume_select')
        # Keep effective prior weight balanced against new round budget so new
        # selections actively repel duplicates within the same round.
        chunk = 4096
        for start in range(0, len(l_np), chunk):
            lb = torch.as_tensor(l_np[start:start + chunk], dtype=torch.float64, device=dev)
            gram.add_(lb.T @ lb)
        n_obs = len(l_np)

    # Scale prior Gram to at most 2 * budget effective observations so within-round
    # rank-step updates remain crisp even at late rounds (|L| = 27,500).
    max_prior_weight = float(max(2 * budget, d))
    if n_obs > max_prior_weight:
        scale_down = max_prior_weight / float(n_obs)
        gram.mul_(scale_down)
        n_obs = int(round(max_prior_weight))

    reg = float(lmbda) * torch.eye(d, dtype=torch.float64, device=dev)
    available_mask = torch.ones(n_cand, dtype=torch.bool, device=dev)
    selected = []
    step = max(1, int(step_size))
    xt = x.T  # (d, n_cand)

    for _ in range(math.ceil(budget / step)):
        need = min(step, budget - len(selected))
        if need <= 0:
            break
        denom = float(max(n_obs, 1))
        sigma = gram / denom + reg
        lower = torch.linalg.cholesky(sigma)
        whitened = torch.linalg.solve_triangular(lower, xt, upper=False)
        leverage = whitened.square().sum(dim=0)
        scores = r_pow * leverage
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite conditioned risk-volume scores')
        avail_idx = torch.nonzero(available_mask, as_tuple=False).flatten()
        order = torch.argsort(scores[avail_idx], descending=True, stable=True)[:need]
        picked = avail_idx[order]
        picked_list = picked.tolist()
        selected.extend(picked_list)
        available_mask[picked] = False
        xp = x[picked]
        gram.add_(xp.T @ xp)
        n_obs += len(picked_list)

    if dev.type == 'cuda':
        del x, xt, gram, reg, r_pow, available_mask
        torch.cuda.empty_cache()
    return np.asarray(selected, dtype=np.int64)
