"""Single-model (M=1) Trajectory-Relative Safe Physics Residual (RelPRE) & Surrogate Risk Scoring.

Strictly zero unseen candidate labels and zero domain-specific species hardcoding.
"""
import numpy as np
import torch

from budding_yeast_v2.utils.physics.canonical_rhs import rhs as canonical_budding_rhs
from budding_yeast_v2.utils.sampling.baseline.geometry import gaussian_projection
from budding_yeast_v2.utils.sampling.baseline.physics_pre import continuous_mask
from budding_yeast_v2.utils.sampling.baseline.regression import resolve_criterion
from ...contracts import PoolInputs


@torch.no_grad()
def trajectory_summary_and_jumps(norm_pred):
    """Domain-agnostic trajectory shape descriptors and generic downward-jump proxy.

    Args:
        norm_pred: Tensor of shape (B, C, T) in normalized coordinates.

    Returns:
        summary: np.ndarray of shape (B, 3*C) float32 [mean, std, max_down_step].
        jump_proxy: np.ndarray of shape (B,) float64 generic macroscopic reset count proxy.
    """
    mean_c = norm_pred.mean(dim=-1)
    std_c = norm_pred.std(dim=-1, unbiased=False)
    diff = norm_pred[:, :, :-1] - norm_pred[:, :, 1:]  # positive on downward reset/drop
    max_down = diff.clamp_min(0.0).amax(dim=-1)
    sharp = (diff > 0.75).float()
    onset = sharp.clone()
    onset[:, :, 1:] = sharp[:, :, 1:] * (1.0 - sharp[:, :, :-1])
    jump_proxy = onset.sum(dim=(1, 2)) / max(float(norm_pred.shape[1]), 1.0)
    summary = torch.cat((mean_c, std_c, max_down), dim=1).cpu().numpy().astype(np.float32)
    return summary, jump_proxy.cpu().numpy().astype(np.float64)


@torch.no_grad()
def forward_latent_and_summary(predictor, view, sketch_dim=512, *, need_physical=False):
    """Single-pass forward extracting projected latent features, trajectory summaries, and optional physical preds."""
    n = len(view.ids)
    latent_out = np.empty((n, int(sketch_dim)), dtype=np.float32)
    summary_out = None
    jump_out = np.empty(n, dtype=np.float64)
    phys_chunks = [] if need_physical else None

    use_single_pass = hasattr(predictor, 'batches_with_latent')
    if use_single_pass:
        try:
            iterator = predictor.batches_with_latent(view)
            first = next(iterator, None)
        except (ValueError, AttributeError):
            use_single_pass = False
            first = None
    else:
        first = None

    if use_single_pass and first is not None:
        def _chain():
            yield first
            yield from iterator

        for start, pred_norm, hidden in _chain():
            end = start + len(pred_norm)
            raw = hidden.transpose(1, 2).flatten(1)
            key = (True, int(sketch_dim))
            if key not in predictor.sketches:
                predictor.sketches[key] = gaussian_projection(raw.shape[1], int(sketch_dim), predictor.sketch_seed)
            latent_out[start:end] = (raw @ predictor.sketches[key]).numpy()
            sm, jp = trajectory_summary_and_jumps(pred_norm)
            if summary_out is None:
                summary_out = np.empty((n, sm.shape[1]), dtype=np.float32)
            summary_out[start:end] = sm
            jump_out[start:end] = jp
            if need_physical:
                phys_chunks.append(predictor.normalization.decode(pred_norm).float().cpu().numpy())
    else:
        latent_out = predictor.features(view, int(sketch_dim), latent=True)
        for start, pred_norm in predictor.batches(view):
            end = start + len(pred_norm)
            sm, jp = trajectory_summary_and_jumps(pred_norm)
            if summary_out is None:
                summary_out = np.empty((n, sm.shape[1]), dtype=np.float32)
            summary_out[start:end] = sm
            jump_out[start:end] = jp
            if need_physical:
                phys_chunks.append(predictor.normalization.decode(pred_norm).float().cpu().numpy())

    if summary_out is None:
        summary_out = np.empty((0, 0), dtype=np.float32)
    phys_out = np.concatenate(phys_chunks, axis=0) if (need_physical and phys_chunks) else None
    return latent_out, summary_out, jump_out, phys_out


@torch.no_grad()
def forward_latent_summary_and_epistasis(
    predictor, view, *, cand_topos=None, cand_ctx_keys=None,
    wt_preds=None, delta_preds=None, sketch_dim=512,
):
    """Single-pass forward extracting latent, summary, and exact 0-ODE compositional epistasis E_epi.

    Computes E_epi(u_1..u_k; c) = RMS(F(u_1..u_k; c) - [F(WT; c) + sum_j (F(u_j; c) - F(WT; c))])
    on the fly inside each batch with zero full-trajectory memory retention.
    """
    n = len(view.ids)
    latent_out = np.empty((n, int(sketch_dim)), dtype=np.float32)
    summary_out = None
    epi_out = np.zeros(n, dtype=np.float64)
    compute_epi = (
        cand_topos is not None and cand_ctx_keys is not None
        and wt_preds is not None and delta_preds is not None
    )

    def _accumulate_epi(start, pred_norm):
        if not compute_epi:
            return
        pred_cpu = pred_norm.detach().cpu().float()
        for j in range(len(pred_cpu)):
            idx = start + j
            uids = cand_topos[idx]
            if len(uids) < 2:
                continue
            ck = cand_ctx_keys[idx]
            y_wt = wt_preds.get(ck)
            if y_wt is None:
                continue
            y_add = y_wt.clone()
            ok = True
            for uid in uids:
                d_u = delta_preds.get((ck, int(uid)))
                if d_u is None:
                    ok = False
                    break
                y_add.add_(d_u)
            if ok:
                epi_out[idx] = float(torch.sqrt(torch.mean((pred_cpu[j] - y_add).square())).item())

    use_single_pass = hasattr(predictor, 'batches_with_latent')
    if use_single_pass:
        try:
            iterator = predictor.batches_with_latent(view)
            first = next(iterator, None)
        except (ValueError, AttributeError):
            use_single_pass = False
            first = None
    else:
        first = None

    if use_single_pass and first is not None:
        def _chain():
            yield first
            yield from iterator
        for start, pred_norm, hidden in _chain():
            end = start + len(pred_norm)
            raw = hidden.transpose(1, 2).flatten(1)
            key = (True, int(sketch_dim))
            if key not in predictor.sketches:
                predictor.sketches[key] = gaussian_projection(raw.shape[1], int(sketch_dim), predictor.sketch_seed)
            latent_out[start:end] = (raw @ predictor.sketches[key]).numpy()
            sm, _ = trajectory_summary_and_jumps(pred_norm)
            if summary_out is None:
                summary_out = np.empty((n, sm.shape[1]), dtype=np.float32)
            summary_out[start:end] = sm
            _accumulate_epi(start, pred_norm)
    else:
        latent_out = predictor.features(view, int(sketch_dim), latent=True)
        for start, pred_norm in predictor.batches(view):
            end = start + len(pred_norm)
            sm, _ = trajectory_summary_and_jumps(pred_norm)
            if summary_out is None:
                summary_out = np.empty((n, sm.shape[1]), dtype=np.float32)
            summary_out[start:end] = sm
            _accumulate_epi(start, pred_norm)

    if summary_out is None:
        summary_out = np.empty((0, 0), dtype=np.float32)
    return latent_out, summary_out, epi_out


@torch.no_grad()
def labeled_badcase_metrics(predictor, inputs, truth, sketch_dim=512):
    """Compute regime-symmetric labeled badcase severity + latent/summary features on queried training data."""
    n = len(inputs.ids)
    criterion = resolve_criterion(predictor)
    e_rel = np.empty(n, dtype=np.float64)
    e_mae = np.empty(n, dtype=np.float64)
    latent_out = np.empty((n, int(sketch_dim)), dtype=np.float32)
    summary_out = None

    use_single_pass = hasattr(predictor, 'batches_with_latent')
    if use_single_pass:
        try:
            iterator = predictor.batches_with_latent(inputs)
            first = next(iterator, None)
        except (ValueError, AttributeError):
            use_single_pass = False
            first = None
    else:
        first = None

    if use_single_pass and first is not None:
        def _batches():
            yield first
            yield from iterator
        for start, pred_norm, hidden in _batches():
            end = start + len(pred_norm)
            raw = hidden.transpose(1, 2).flatten(1)
            key = (True, int(sketch_dim))
            if key not in predictor.sketches:
                predictor.sketches[key] = gaussian_projection(raw.shape[1], int(sketch_dim), predictor.sketch_seed)
            latent_out[start:end] = (raw @ predictor.sketches[key]).numpy()
            sm, _ = trajectory_summary_and_jumps(pred_norm)
            if summary_out is None:
                summary_out = np.empty((n, sm.shape[1]), dtype=np.float32)
            summary_out[start:end] = sm
            target_norm = predictor.normalization.targets(truth[start:end])
            if criterion is not None:
                e_rel[start:end] = criterion.per_sample(pred_norm, target_norm).cpu().numpy()
            else:
                e_rel[start:end] = torch.linalg.vector_norm((pred_norm - target_norm).flatten(1), dim=1).cpu().numpy()
            e_mae[start:end] = (pred_norm - target_norm).abs().mean(dim=(1, 2)).cpu().numpy()
    else:
        latent_out = predictor.features(inputs, int(sketch_dim), latent=True)
        for start, pred_norm in predictor.batches(inputs):
            end = start + len(pred_norm)
            sm, _ = trajectory_summary_and_jumps(pred_norm)
            if summary_out is None:
                summary_out = np.empty((n, sm.shape[1]), dtype=np.float32)
            summary_out[start:end] = sm
            target_norm = predictor.normalization.targets(truth[start:end])
            if criterion is not None:
                e_rel[start:end] = criterion.per_sample(pred_norm, target_norm).cpu().numpy()
            else:
                e_rel[start:end] = torch.linalg.vector_norm((pred_norm - target_norm).flatten(1), dim=1).cpu().numpy()
            e_mae[start:end] = (pred_norm - target_norm).abs().mean(dim=(1, 2)).cpu().numpy()

    def _med_norm(arr):
        pos = arr[arr > 0]
        m = float(np.median(pos)) if len(pos) else 1.0
        return arr / max(m, 1e-8)

    severity = _med_norm(e_rel) + 0.3 * _med_norm(e_mae)
    severity = np.maximum(np.nan_to_num(severity, nan=1.0, posinf=10.0, neginf=0.1), 1e-4)
    return dict(
        severity=severity,
        e_rel=e_rel,
        e_mae=e_mae,
        latent=latent_out,
        summary=summary_out if summary_out is not None else np.empty((0, 0), dtype=np.float32),
    )


@torch.no_grad()
def _gpu_ode_residual_and_deriv(y_phys, params, device, horizon=210.0):
    """Vectorized 39D budding-yeast ODE central-difference residual & derivative on GPU/CPU in float64."""
    dev = torch.device(device if (str(device).startswith('cuda') and torch.cuda.is_available()) else 'cpu')
    y = torch.as_tensor(np.array(y_phys, dtype=np.float64, copy=True), device=dev)
    p = torch.as_tensor(np.array(params, dtype=np.float64, copy=True), device=dev)
    dt = float(horizon) / float(y.shape[-1] - 1)
    cont = continuous_mask(y)
    mask = cont[:, :-2] & cont[:, 1:-1] & cont[:, 2:]
    minimum = min(8, y.shape[-1] - 2)
    for window in (3, 2, 1, 0):
        sparse = mask.sum(1) < minimum
        if not sparse.any():
            break
        safe = continuous_mask(y[sparse], window)
        mask[sparse] = safe[:, :-2] & safe[:, 1:-1] & safe[:, 2:]
    empty = ~mask.any(1)
    if empty.any():
        mask[empty] = True
    deriv = (y[:, :, 2:] - y[:, :, :-2]) / (2.0 * dt)
    time = torch.linspace(dt, float(horizon) - dt, y.shape[-1] - 2, dtype=torch.float64, device=dev)
    pred_rhs = canonical_budding_rhs(y[:, :, 1:-1].transpose(1, 2), p, time).transpose(1, 2)
    abs_err = (deriv - pred_rhs).abs()
    finite = torch.isfinite(abs_err).all(1) & torch.isfinite(deriv).all(1)
    mask = mask & finite
    still_empty = ~mask.any(1)
    if still_empty.any():
        abs_err = torch.nan_to_num(abs_err, nan=0.0, posinf=1e3, neginf=0.0)
        deriv = torch.nan_to_num(deriv, nan=0.0, posinf=1e3, neginf=-1e3)
        mask[still_empty] = True
    return abs_err, deriv, mask


@torch.no_grad()
def calibrate_and_score_physics(predictor, train_inputs, cand_view, *,
                                seed=42, max_cal=512, floor=1e-3, safety_scale=0.5):
    """Trajectory-Relative Safe Physics Residual (RelPRE) accelerated on predictor.device.

    Normalizes each trajectory's per-channel ODE residual by its own derivative energy
    plus a calibrated safety floor:
        RelPRE_i = mean_v [ RMS_t(err_{i,v}) / sqrt(mean_t(deriv_{i,v}^2) + (safety_scale * s_v)^2) ]
    Eliminates global CP-PRE's 2x bias against flat arrested trajectories (dy/dt ~ 0).
    """
    n_cand = len(cand_view.ids)
    if cand_view.params.shape[1] != 141 or cand_view.initial.shape[1] != 39:
        return np.ones(n_cand, dtype=np.float64), None, False

    device = getattr(predictor, 'device', 'cpu')
    n_train = len(train_inputs.ids)
    if n_train > max_cal:
        pick = np.sort(np.random.default_rng(int(seed)).choice(n_train, int(max_cal), replace=False))
        cal_view = PoolInputs(train_inputs.ids[pick], train_inputs.params[pick], train_inputs.initial[pick])
    else:
        cal_view = train_inputs

    sum_sq = np.zeros(39, dtype=np.float64)
    total_stencils = 0
    for start, pred_phys in predictor.batches(cal_view, physical=True):
        end = start + len(pred_phys)
        abs_err, _, mask = _gpu_ode_residual_and_deriv(pred_phys.numpy(), cal_view.params[start:end], device)
        valid_sq = torch.where(mask[:, None, :], abs_err.square(), 0.0)
        sum_sq += valid_sq.sum(dim=(0, 2)).cpu().numpy()
        total_stencils += int(mask.sum().item())
    channel_scale = np.maximum(np.sqrt(sum_sq / max(total_stencils, 1)), float(floor))
    dev = torch.device(device if (str(device).startswith('cuda') and torch.cuda.is_available()) else 'cpu')
    floor_sq = torch.as_tensor((float(safety_scale) * channel_scale) ** 2, dtype=torch.float64, device=dev)[None, :]

    scores = np.empty(n_cand, dtype=np.float64)
    for start, pred_phys in predictor.batches(cand_view, physical=True):
        end = start + len(pred_phys)
        abs_err, deriv, mask = _gpu_ode_residual_and_deriv(pred_phys.numpy(), cand_view.params[start:end], device)
        m3 = mask[:, None, :]
        denom_t = mask.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float64)
        err_rms = torch.sqrt(torch.where(m3, abs_err.square(), 0.0).sum(dim=2) / denom_t)
        deriv_ms = torch.where(m3, deriv.square(), 0.0).sum(dim=2) / denom_t
        rel_ch = err_rms / torch.sqrt(deriv_ms + floor_sq)
        scores[start:end] = rel_ch.mean(dim=1).cpu().numpy()

    if dev.type == 'cuda':
        del floor_sq
        torch.cuda.empty_cache()

    scores = np.maximum(np.nan_to_num(scores, nan=1.0, posinf=10.0, neginf=1e-4), 1e-6)
    return scores, channel_scale, True


def fit_and_predict_ridge_risk(train_latent, train_summary, train_severity,
                               cand_latent, cand_summary, *, ridge_ratio=0.15):
    """Closed-form standardized Ridge regressor predicting log-severity from [unit_latent, summary]."""
    def _build_x(lat, summ):
        ln = np.linalg.norm(lat.astype(np.float64), axis=1, keepdims=True)
        u_lat = lat.astype(np.float64) / np.maximum(ln, 1e-12)
        if summ is not None and summ.size > 0:
            return np.concatenate((u_lat, summ.astype(np.float64)), axis=1)
        return u_lat

    x_tr = _build_x(train_latent, train_summary)
    x_ca = _build_x(cand_latent, cand_summary)
    n, d = x_tr.shape
    mean = x_tr.mean(axis=0)
    std = np.maximum(x_tr.std(axis=0), 1e-6)
    x_tr_s = (x_tr - mean) / std
    x_ca_s = (x_ca - mean) / std

    b_tr = np.concatenate((x_tr_s, np.ones((n, 1), dtype=np.float64)), axis=1)
    b_ca = np.concatenate((x_ca_s, np.ones((len(x_ca_s), 1), dtype=np.float64)), axis=1)
    reg = np.eye(d + 1, dtype=np.float64) * max(float(ridge_ratio) * float(n), 10.0)
    reg[-1, -1] = 1e-4

    y_log = np.log(np.maximum(np.asarray(train_severity, dtype=np.float64), 1e-4) + 1e-3)
    w = np.linalg.solve(b_tr.T @ b_tr + reg, b_tr.T @ y_log)
    pred_log = np.clip(b_ca @ w, -4.0, 4.0)
    tr_pred = b_tr @ w
    r2 = float(1.0 - np.var(y_log - tr_pred) / max(np.var(y_log), 1e-12))
    return np.exp(pred_log), r2
