"""Dual-Space (PCA-16 Dynamical + Motif Topology + Active Parameter) Submodular Facility Location.

Maximizes the monotone submodular weighted coverage objective conditioned on already-labeled cohort L:

    F(S | L) = sum_{j in C} w_j * max_{i in L U S} K(z_j, z_i)

where z_i combines:
1. Top-r PCA subspace (r=16) of robust-standardized trajectory summaries ([mean, std, max_down, late_std, late_tv]);
2. Compositional motif-unit topology indicators (unit-normalized);
3. Robust-standardized active parameter / fiber-dosage coordinates (eliminating FNO blind-spot collapse
   when distinct continuous dosages produce similar early-round predictions).

Properties:
- Pure black-box, closed-form kernel matrix without matrix inversion;
- Eliminates high-dimensional Euclidean distance concentration via compact PCA-16 projection;
- Directly reduces local k-NN parameter gaps while giving higher resolution to dynamically active trajectories;
- Deterministic accelerated lazy-greedy optimization (Minoux 1978) with exact (1 - 1/e)
  submodular optimality guarantee and zero random-draw seed variance.
"""
import heapq
import numpy as np
import torch


def _build_compact_response_embeddings(cand_summary, labeled_summary=None, *,
                                       cand_unit_mat=None, labeled_unit_mat=None,
                                       cand_param_mat=None, labeled_param_mat=None,
                                       pca_dim=16, topo_weight=0.25, param_weight=0.35):
    """Build dual-space embeddings: PCA-r dynamical trajectory axes + motif topology + active parameter geometry."""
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

    c_std = np.tanh(((c_sum - med) / scale) / 4.0) * 4.0
    l_std = np.tanh(((l_sum - med) / scale) / 4.0) * 4.0 if has_l else None

    # Fit compact top-r PCA on joint dynamical summaries (subsampling L if large for speed)
    if has_l and len(l_std) > 4096:
        idx = np.linspace(0, len(l_std) - 1, 4096, dtype=int)
        fit_mat = np.vstack((l_std[idx], c_std))
    else:
        fit_mat = np.vstack((l_std, c_std)) if has_l else c_std

    mean_fit = fit_mat.mean(axis=0)
    centered = fit_mat - mean_fit[None, :]
    r = min(int(pca_dim), centered.shape[0], centered.shape[1])
    if r >= 1 and centered.shape[1] > r:
        # Covariance eigendecomposition (D x D where D <= 120) is instant (< 2ms)
        cov = (centered.T @ centered) / max(len(centered), 1)
        evals, evecs = np.linalg.eigh(cov)
        basis = evecs[:, -r:][:, ::-1]  # (D, r) descending variance
        c_dyn = (c_std - mean_fit[None, :]) @ basis
        l_dyn = (l_std - mean_fit[None, :]) @ basis if has_l else None
    else:
        c_dyn = c_std - mean_fit[None, :]
        l_dyn = (l_std - mean_fit[None, :]) if has_l else None

    # Normalize dynamical block to unit RMS radius (use fit_mat if candidate bucket is very small)
    ref_mat = ((fit_mat - mean_fit[None, :]) @ basis) if (r >= 1 and centered.shape[1] > r) else (fit_mat - mean_fit[None, :])
    rms_src = c_dyn if len(c_dyn) >= 16 else ref_mat
    rms_norm = float(np.sqrt(np.mean(np.sum(rms_src ** 2, axis=1))))
    norm_div = max(rms_norm, 1e-6)
    c_dyn = c_dyn / norm_div
    if l_dyn is not None:
        l_dyn = l_dyn / norm_div

    c_blocks = [c_dyn]
    l_blocks = [l_dyn] if l_dyn is not None else None

    if cand_unit_mat is not None and cand_unit_mat.shape[1] > 0 and float(topo_weight) > 0.0:
        w_t = float(np.sqrt(topo_weight))
        cu = np.asarray(cand_unit_mat, dtype=np.float64)
        cu_norm = cu / np.maximum(np.linalg.norm(cu, axis=1, keepdims=True), 1.0)
        c_blocks.append(w_t * cu_norm)
        if l_blocks is not None and labeled_unit_mat is not None and len(labeled_unit_mat) == len(l_dyn):
            lu = np.asarray(labeled_unit_mat, dtype=np.float64)
            lu_norm = lu / np.maximum(np.linalg.norm(lu, axis=1, keepdims=True), 1.0)
            l_blocks.append(w_t * lu_norm)
        else:
            l_blocks = None

    if cand_param_mat is not None and cand_param_mat.shape[1] > 0 and float(param_weight) > 0.0:
        w_p = float(np.sqrt(param_weight))
        cp = np.asarray(cand_param_mat, dtype=np.float64)
        has_lp = (l_blocks is not None and labeled_param_mat is not None and len(labeled_param_mat) == len(l_dyn))
        lp = np.asarray(labeled_param_mat, dtype=np.float64) if has_lp else None
        joint_p = np.vstack((lp, cp)) if has_lp else cp
        mean_p = joint_p.mean(axis=0)
        std_p = joint_p.std(axis=0)
        # Scale by active range (p99 - p01) floored by 2*std so rare sparse perturbations don't blow up Euclidean distance
        p01, p99 = np.percentile(joint_p, [1.0, 99.0], axis=0)
        span_p = np.maximum(np.maximum(p99 - p01, 2.0 * std_p), 1e-6)
        cp_s = np.tanh(((cp - mean_p) / span_p) * 1.5)
        lp_s = np.tanh(((lp - mean_p) / span_p) * 1.5) if has_lp else None
        ref_p = np.tanh(((joint_p - mean_p) / span_p) * 1.5) if len(cp_s) < 16 else cp_s
        rms_p = max(float(np.sqrt(np.mean(np.sum(ref_p ** 2, axis=1)))), 1e-6)
        c_blocks.append(w_p * (cp_s / rms_p))
        if has_lp:
            l_blocks.append(w_p * (lp_s / rms_p))
        else:
            l_blocks = None

    c_feat = np.concatenate(c_blocks, axis=1) if len(c_blocks) > 1 else c_blocks[0]
    if l_blocks is not None and len(l_blocks) == len(c_blocks):
        l_feat = np.concatenate(l_blocks, axis=1) if len(l_blocks) > 1 else l_blocks[0]
    else:
        l_feat = None
    return c_feat, l_feat


@torch.no_grad()
def trajectory_response_diverse_select(
    cand_summary,
    budget,
    *,
    labeled_summary=None,
    cand_unit_mat=None,
    labeled_unit_mat=None,
    cand_param_mat=None,
    labeled_param_mat=None,
    risk_weights=None,
    alpha=0.80,
    pca_dim=16,
    topo_weight=0.25,
    param_weight=0.35,
    bandwidth_quantile=0.25,
    device='cpu',
    # Legacy kwargs accepted cleanly for backward-compatible test/caller signatures
    beta=None,
    rng=None,
):
    """Deterministic Lazy-Greedy Submodular Risk-Weighted Facility Location in Dual Dynamical+Parameter space."""
    n_cand = len(cand_summary)
    budget = min(int(budget), n_cand)
    if budget <= 0:
        return np.empty(0, dtype=np.int64)
    if budget == n_cand:
        return np.arange(n_cand, dtype=np.int64)

    c_feat, l_feat = _build_compact_response_embeddings(
        cand_summary, labeled_summary,
        cand_unit_mat=cand_unit_mat, labeled_unit_mat=labeled_unit_mat,
        cand_param_mat=cand_param_mat, labeled_param_mat=labeled_param_mat,
        pca_dim=pca_dim, topo_weight=topo_weight, param_weight=param_weight,
    )
    if not np.isfinite(c_feat).all():
        raise ValueError('Nonfinite candidate embeddings in trajectory_response_diverse_select')

    dev = torch.device(device if (str(device).startswith('cuda') and torch.cuda.is_available()) else 'cpu')
    c_t = torch.as_tensor(c_feat, dtype=torch.float32, device=dev)

    if risk_weights is None:
        w = np.ones(n_cand, dtype=np.float64)
    else:
        r_arr = np.asarray(risk_weights, dtype=np.float64)
        if r_arr.shape != (n_cand,) or not np.isfinite(r_arr).all():
            raise ValueError('Invalid risk_weights in trajectory_response_diverse_select')
        r_pos = np.maximum(r_arr, 1e-12)
        med_r = float(np.median(r_pos))
        r_norm = np.clip(r_pos / max(med_r, 1e-12), 0.10, 10.0)
        w = np.power(r_norm, float(alpha))

    # Pairwise squared distances inside candidate pool (exact on GPU/CPU)
    c_norm2 = (c_t * c_t).sum(dim=1, keepdim=True)
    d2_cc = (c_norm2 + c_norm2.T - 2.0 * (c_t @ c_t.T)).clamp_min_(0.0)

    # Auto-calibrate RBF bandwidth sigma^2 from local neighborhood quantile of candidate distances
    sub_n = min(n_cand, 512)
    sub_idx = torch.linspace(0, n_cand - 1, sub_n, dtype=torch.long, device=dev)
    d2_sub = d2_cc.index_select(0, sub_idx).index_select(1, sub_idx)
    pos_d2 = d2_sub[d2_sub > 1e-8]
    if len(pos_d2):
        sigma2 = float(torch.quantile(pos_d2, float(bandwidth_quantile)).item())
    else:
        sigma2 = 1.0
    sigma2 = max(sigma2, 1e-4)
    inv_2s2 = -0.5 / sigma2

    # Initial coverage from already-labeled cohort L: m_0(j) = max_{l in L} exp(-d^2(j, l) / (2 sigma^2))
    cur_max = np.zeros(n_cand, dtype=np.float64)
    if l_feat is not None and len(l_feat) > 0:
        if not np.isfinite(l_feat).all():
            raise ValueError('Nonfinite labeled embeddings in trajectory_response_diverse_select')
        min_d2_l = torch.full((n_cand,), float('inf'), dtype=torch.float32, device=dev)
        chunk = 4096
        for start in range(0, len(l_feat), chunk):
            lb = torch.as_tensor(l_feat[start:start + chunk], dtype=torch.float32, device=dev)
            l_norm2 = (lb * lb).sum(dim=1).unsqueeze(0)
            d2_cl = (c_norm2 + l_norm2 - 2.0 * (c_t @ lb.T)).clamp_min_(0.0)
            min_d2_l = torch.minimum(min_d2_l, d2_cl.min(dim=1).values)
            del lb, d2_cl
        cur_max = torch.exp(min_d2_l * inv_2s2).cpu().numpy().astype(np.float64)
        del min_d2_l

    # Precompute similarity matrix K_cc in float32 on CPU for ultra-fast Minoux Lazy Greedy
    k_cc = torch.exp(d2_cc * inv_2s2).cpu().numpy().astype(np.float32)
    if dev.type == 'cuda':
        del c_t, c_norm2, d2_cc
        torch.cuda.empty_cache()

    w32 = w.astype(np.float32)
    cur_max32 = cur_max.astype(np.float32)

    # Initial exact marginal gains for all candidates (vectorized)
    init_gains = np.maximum(k_cc - cur_max32[None, :], 0.0) @ w32
    # Max-heap via negative gain, deterministic tie-break by candidate index
    heap = [(-float(init_gains[i]), i) for i in range(n_cand)]
    heapq.heapify(heap)

    selected = []
    chosen_mask = np.zeros(n_cand, dtype=bool)

    for _ in range(budget):
        while heap:
            neg_g, idx = heapq.heappop(heap)
            if chosen_mask[idx]:
                continue
            # Re-evaluate exact current marginal gain for top candidate
            exact_g = float(np.dot(np.maximum(k_cc[idx] - cur_max32, 0.0), w32))
            if not heap or exact_g >= -heap[0][0] - 1e-9:
                selected.append(idx)
                chosen_mask[idx] = True
                np.maximum(cur_max32, k_cc[idx], out=cur_max32)
                break
            heapq.heappush(heap, (-exact_g, idx))

    if len(selected) < budget:
        rem = np.flatnonzero(~chosen_mask)[:budget - len(selected)]
        selected.extend(rem.tolist())

    return np.asarray(selected, dtype=np.int64)


def _allocate_strata_quotas(bucket_sizes, strata_weights, total_budget):
    """Deterministically allocate integer quotas across strata, redistributing unfillable shortfall cleanly."""
    keys = sorted(bucket_sizes.keys())
    total_avail = sum(bucket_sizes.values())
    target = min(int(total_budget), int(total_avail))
    if target <= 0 or not keys:
        return {k: 0 for k in keys}

    quotas = {k: 0 for k in keys}
    rem_cap = {k: int(bucket_sizes[k]) for k in keys}
    weights = {k: max(float(strata_weights.get(k, 1.0)), 1e-8) for k in keys}
    remaining = target

    while remaining > 0:
        active = [k for k in keys if rem_cap[k] > 0]
        if not active:
            break
        w_sum = sum(weights[k] for k in active)
        raw = {k: remaining * (weights[k] / max(w_sum, 1e-12)) for k in active}
        added = 0
        for k in active:
            take = min(rem_cap[k], int(np.floor(raw[k])))
            if take > 0:
                quotas[k] += take
                rem_cap[k] -= take
                added += take
        remaining -= added
        if remaining <= 0:
            break
        # Largest remainder tie-broken deterministically by key
        still = [k for k in active if rem_cap[k] > 0]
        if not still:
            break
        still.sort(key=lambda k: (-(raw[k] - np.floor(raw[k])), k))
        progressed = False
        for k in still:
            if remaining <= 0:
                break
            if rem_cap[k] > 0:
                quotas[k] += 1
                rem_cap[k] -= 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quotas


@torch.no_grad()
def stratified_trajectory_diverse_select(
    cand_summary,
    budget,
    *,
    strata_keys,
    strata_weights,
    labeled_summary=None,
    cand_unit_mat=None,
    labeled_unit_mat=None,
    cand_param_mat=None,
    labeled_param_mat=None,
    risk_weights=None,
    alpha=0.50,
    pca_dim=16,
    topo_weight=0.25,
    param_weight=0.35,
    bandwidth_quantile=0.25,
    device='cpu',
):
    """Quota-protected deterministic Dual-Space Submodular Facility Location across (order, context) strata."""
    n_cand = len(cand_summary)
    budget = min(int(budget), n_cand)
    if budget <= 0:
        return np.empty(0, dtype=np.int64)
    if budget == n_cand:
        return np.arange(n_cand, dtype=np.int64)
    if strata_keys is None or len(strata_keys) != n_cand or not strata_weights:
        return trajectory_response_diverse_select(
            cand_summary, budget,
            labeled_summary=labeled_summary,
            cand_unit_mat=cand_unit_mat,
            labeled_unit_mat=labeled_unit_mat,
            cand_param_mat=cand_param_mat,
            labeled_param_mat=labeled_param_mat,
            risk_weights=risk_weights,
            alpha=alpha, pca_dim=pca_dim, topo_weight=topo_weight, param_weight=param_weight,
            bandwidth_quantile=bandwidth_quantile, device=device,
        )

    buckets = {}
    for i, key in enumerate(strata_keys):
        buckets.setdefault(key, []).append(i)
    quotas = _allocate_strata_quotas({k: len(v) for k, v in buckets.items()}, strata_weights, budget)

    per_key_lists = {}
    for key in sorted(buckets.keys()):
        q = int(quotas.get(key, 0))
        if q <= 0:
            continue
        idxs = np.asarray(buckets[key], dtype=np.int64)
        if q >= len(idxs):
            per_key_lists[key] = idxs.tolist()
            continue
        sub_unit = cand_unit_mat[idxs] if cand_unit_mat is not None else None
        sub_param = cand_param_mat[idxs] if cand_param_mat is not None else None
        sub_risk = np.asarray(risk_weights, dtype=np.float64)[idxs] if risk_weights is not None else None
        loc_sel = trajectory_response_diverse_select(
            cand_summary[idxs], q,
            labeled_summary=labeled_summary,
            cand_unit_mat=sub_unit,
            labeled_unit_mat=labeled_unit_mat,
            cand_param_mat=sub_param,
            labeled_param_mat=labeled_param_mat,
            risk_weights=sub_risk,
            alpha=alpha, pca_dim=pca_dim, topo_weight=topo_weight, param_weight=param_weight,
            bandwidth_quantile=bandwidth_quantile, device=device,
        )
        per_key_lists[key] = idxs[loc_sel].tolist()

    # Deterministically interleave strata proportionally by (taken + 0.5) / quota so any prefix
    # preserves exact target strata proportions while retaining greedy Facility Location order inside each stratum.
    selected_global = []
    pos = {k: 0 for k in per_key_lists}
    totals = {k: len(v) for k, v in per_key_lists.items() if len(v) > 0}
    total_out = sum(totals.values())
    active_keys = sorted(totals.keys())
    for _ in range(total_out):
        best_k = min(
            (k for k in active_keys if pos[k] < totals[k]),
            key=lambda k: ((pos[k] + 0.5) / totals[k], k),
        )
        selected_global.append(per_key_lists[best_k][pos[best_k]])
        pos[best_k] += 1

    return np.asarray(selected_global, dtype=np.int64)
