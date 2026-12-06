"""Zero-Leverage Dynamical-Response & Compositional-Topology Diverse Batch Selection.

Replaces leverage/Gram-matrix selection entirely with probabilistic risk-weighted
D^beta seeding directly in standardized physical trajectory-summary space
([mean, std, max_down] per species) augmented with optional motif-unit topology
indicators:

    P(i | L U S_{<t})  proportional to  r_i^alpha * d_min(z_i, L U S_{<t})^beta

Properties:
- Completely independent of lev_ll (zero leverage scores, zero Gram/Cholesky inversion);
- Treats flat arrested steady states (P3/P4) and oscillating dividing trajectories (P1/P2)
  with equal geometric weight via robust median/IQR standardization + soft tanh clipping;
- Avoids deterministic farthest-point outlier collapse (LCMD) via smooth probabilistic D^beta;
- Enforces online within-round diversity by updating exact minimum distances after every draw.
"""
import numpy as np
import torch


def _build_response_embeddings(cand_summary, labeled_summary=None, *,
                               cand_unit_mat=None, labeled_unit_mat=None, topo_weight=0.25):
    """Build robust standardized physical-trajectory + compositional-motif feature vectors."""
    c_sum = np.asarray(cand_summary, dtype=np.float64)
    if c_sum.ndim != 2 or c_sum.shape[1] == 0:
        raise ValueError('cand_summary must be a non-empty 2D array')
    has_l = labeled_summary is not None and len(labeled_summary) > 0
    l_sum = np.asarray(labeled_summary, dtype=np.float64) if has_l else None
    joint = np.vstack((l_sum, c_sum)) if has_l else c_sum

    med = np.median(joint, axis=0)
    q25, q75 = np.percentile(joint, [25.0, 75.0], axis=0)
    iqr = (q75 - q25) / 1.349
    std = np.std(joint, axis=0)
    scale = np.maximum(np.maximum(iqr, 0.5 * std), 1e-4)

    # Soft tanh saturation prevents extreme single-variable blow-ups from hijacking geometry
    c_dyn = np.tanh(((c_sum - med) / scale) / 4.0) * 4.0
    l_dyn = np.tanh(((l_sum - med) / scale) / 4.0) * 4.0 if has_l else None

    # Normalize dynamical block to unit average L2 norm so topo_weight has clean scale
    rms_norm = float(np.sqrt(np.mean(np.sum(c_dyn ** 2, axis=1))))
    norm_div = max(rms_norm, 1e-6)
    c_dyn = c_dyn / norm_div
    if l_dyn is not None:
        l_dyn = l_dyn / norm_div

    if cand_unit_mat is not None and cand_unit_mat.shape[1] > 0 and float(topo_weight) > 0.0:
        w_t = float(np.sqrt(topo_weight))
        cu = np.asarray(cand_unit_mat, dtype=np.float64)
        cu_norm = cu / np.maximum(np.linalg.norm(cu, axis=1, keepdims=True), 1.0)
        c_feat = np.concatenate((c_dyn, w_t * cu_norm), axis=1)
        if l_dyn is not None and labeled_unit_mat is not None and len(labeled_unit_mat) == len(l_dyn):
            lu = np.asarray(labeled_unit_mat, dtype=np.float64)
            lu_norm = lu / np.maximum(np.linalg.norm(lu, axis=1, keepdims=True), 1.0)
            l_feat = np.concatenate((l_dyn, w_t * lu_norm), axis=1)
        else:
            l_feat = None
    else:
        c_feat = c_dyn
        l_feat = l_dyn
    return c_feat, l_feat


@torch.no_grad()
def trajectory_response_diverse_select(
    cand_summary,
    budget,
    *,
    labeled_summary=None,
    cand_unit_mat=None,
    labeled_unit_mat=None,
    risk_weights=None,
    alpha=0.75,
    beta=0.80,
    topo_weight=0.25,
    rng=None,
    device='cpu',
):
    """Select `budget` unique candidate indices via risk-weighted D^beta seeding in dynamical-response space."""
    n_cand = len(cand_summary)
    budget = min(int(budget), n_cand)
    if budget <= 0:
        return np.empty(0, dtype=np.int64)
    if budget == n_cand:
        return np.arange(n_cand, dtype=np.int64)

    c_feat, l_feat = _build_response_embeddings(
        cand_summary, labeled_summary,
        cand_unit_mat=cand_unit_mat, labeled_unit_mat=labeled_unit_mat,
        topo_weight=topo_weight,
    )
    if not np.isfinite(c_feat).all():
        raise ValueError('Nonfinite candidate embeddings in trajectory_response_diverse_select')

    dev = torch.device(device if (str(device).startswith('cuda') and torch.cuda.is_available()) else 'cpu')
    c_t = torch.as_tensor(c_feat, dtype=torch.float32, device=dev)

    if risk_weights is None:
        r_pow = np.ones(n_cand, dtype=np.float64)
    else:
        r_arr = np.asarray(risk_weights, dtype=np.float64)
        if r_arr.shape != (n_cand,) or not np.isfinite(r_arr).all():
            raise ValueError('Invalid risk_weights in trajectory_response_diverse_select')
        r_pos = np.maximum(r_arr, 1e-12)
        med_r = float(np.median(r_pos))
        r_norm = np.clip(r_pos / max(med_r, 1e-12), 0.15, 8.0)
        r_pow = np.power(r_norm, float(alpha))

    # Compute exact initial minimum squared distance from every candidate to already-labeled cohort L
    min_d2 = torch.full((n_cand,), float('inf'), dtype=torch.float32, device=dev)
    if l_feat is not None and len(l_feat) > 0:
        if not np.isfinite(l_feat).all():
            raise ValueError('Nonfinite labeled embeddings in trajectory_response_diverse_select')
        # Chunked exact pairwise distances to bound peak VRAM/RAM
        c_norm2 = (c_t * c_t).sum(dim=1, keepdim=True)
        chunk = 4096
        for start in range(0, len(l_feat), chunk):
            lb = torch.as_tensor(l_feat[start:start + chunk], dtype=torch.float32, device=dev)
            l_norm2 = (lb * lb).sum(dim=1).unsqueeze(0)
            d2 = (c_norm2 + l_norm2 - 2.0 * (c_t @ lb.T)).clamp_min_(0.0)
            min_d2 = torch.minimum(min_d2, d2.min(dim=1).values)
            del lb, d2
    else:
        min_d2.fill_(1.0)

    local_rng = rng if rng is not None else np.random.default_rng(42)
    available = np.ones(n_cand, dtype=bool)
    selected = []
    # Base distance scale prevents extreme single outliers from soaking up all mass
    init_d = torch.sqrt(min_d2.clamp_min(1e-10)).cpu().numpy().astype(np.float64)
    finite_d = init_d[np.isfinite(init_d) & (init_d > 0)]
    d_scale = float(np.median(finite_d)) if len(finite_d) else 1.0
    d_scale = max(d_scale, 1e-4)

    beta_f = float(beta)
    min_d2_np = min_d2.cpu().numpy().astype(np.float64)
    c_np = c_feat.astype(np.float32)
    c_norm2_np = np.einsum('ij,ij->i', c_np, c_np).astype(np.float64)

    # Exact online D^beta seeding via BLAS matvec (c_dyn is already tanh-bounded, so no artificial upper clamp needed)
    for _ in range(budget):
        d_cur = np.sqrt(np.maximum(min_d2_np, 0.0))
        d_norm = np.maximum(d_cur / d_scale, 1e-3)
        weights = np.where(available, r_pow * np.power(d_norm, beta_f), 0.0)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0.0:
            rem = np.flatnonzero(available)
            pick = int(local_rng.choice(rem))
        else:
            probs = weights / total
            pick = int(local_rng.choice(n_cand, p=probs))
        selected.append(pick)
        available[pick] = False
        dot = (c_np @ c_np[pick]).astype(np.float64)
        d2_new = np.maximum(c_norm2_np + c_norm2_np[pick] - 2.0 * dot, 0.0)
        np.minimum(min_d2_np, d2_new, out=min_d2_np)

    if dev.type == 'cuda':
        del c_t, min_d2
        torch.cuda.empty_cache()
    return np.asarray(selected, dtype=np.int64)
