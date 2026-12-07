"""Pure Black-Box Single-Model (M=1) Surrogate Scoring for COMPASS.

Computes three domain-agnostic, equation-free signals from a single forward pass of the
surrogate operator FNO (zero analytical ODE equations, zero ensemble, zero test labels):
1. Closed-form Ridge error predictor over [unit-normalized latent, trajectory summary];
2. Exact 0-ODE compositional epistasis E_epi (non-additive deviation from single-unit basis);
3. 0-ODE Persistent Dynamical Activity (late-horizon sustained temporal variation across channels).
"""
import numpy as np
import torch

from budding_yeast_v2.utils.sampling.baseline.geometry import gaussian_projection
from budding_yeast_v2.utils.sampling.baseline.regression import resolve_criterion


@torch.no_grad()
def trajectory_summary_and_activity(norm_pred):
    """Domain-agnostic trajectory descriptors and scalar persistent dynamical activity.

    Args:
        norm_pred: Tensor of shape (B, C, T) in frozen-initial normalized coordinates.

    Returns:
        summary: np.ndarray of shape (B, 5*C) float32
            [mean, std, max_down_step, late_std, late_tv] per channel.
        activity: np.ndarray of shape (B,) float64
            Dimensionless late-horizon sustained dynamical activity (robust across channels;
            near zero for flat steady-state trajectories, large for persistent oscillations).
    """
    t_len = int(norm_pred.shape[-1])
    t_late = max(1, t_len // 3)
    mean_c = norm_pred.mean(dim=-1)
    std_c = norm_pred.std(dim=-1, unbiased=False)
    diff = norm_pred[:, :, :-1] - norm_pred[:, :, 1:]
    max_down = diff.clamp_min(0.0).amax(dim=-1)

    late = norm_pred[:, :, t_late:]
    late_std = late.std(dim=-1, unbiased=False)
    if late.shape[-1] > 1:
        late_tv = (late[:, :, 1:] - late[:, :, :-1]).abs().mean(dim=-1)
    else:
        late_tv = torch.zeros_like(late_std)

    # Channel-median late temporal spread (immune to single-channel blow-ups) + active channel fraction
    late_std_med = late_std.median(dim=1).values
    active_frac = (late_std > 0.15).float().mean(dim=1)
    activity = (late_std_med + 0.5 * active_frac).clamp_min(1e-4)

    summary = torch.cat((mean_c, std_c, max_down, late_std, late_tv), dim=1).cpu().numpy().astype(np.float32)
    return summary, activity.cpu().numpy().astype(np.float64)


def _iter_predictor_latent_batches(predictor, view, sketch_dim):
    """Yield (start, pred_norm, latent_np) in a single pass when supported."""
    use_single_pass = hasattr(predictor, 'batches_with_latent')
    first = None
    iterator = None
    if use_single_pass:
        try:
            iterator = predictor.batches_with_latent(view)
            first = next(iterator, None)
        except (ValueError, AttributeError):
            use_single_pass = False
            first = None

    if use_single_pass and first is not None:
        def _chain():
            yield first
            yield from iterator

        for start, pred_norm, hidden in _chain():
            raw = hidden.transpose(1, 2).flatten(1)
            key = (True, int(sketch_dim))
            if key not in predictor.sketches:
                predictor.sketches[key] = gaussian_projection(raw.shape[1], int(sketch_dim), predictor.sketch_seed)
            yield start, pred_norm, (raw @ predictor.sketches[key]).numpy()
    else:
        latent_all = predictor.features(view, int(sketch_dim), latent=True)
        for start, pred_norm in predictor.batches(view):
            yield start, pred_norm, latent_all[start:start + len(pred_norm)]


@torch.no_grad()
def forward_blackbox_signals(
    predictor, view, *, cand_topos=None, cand_ctx_keys=None,
    wt_preds=None, delta_preds=None, sketch_dim=512,
):
    """Single-pass black-box forward extracting latent, 5C summary, activity, and 0-ODE E_epi."""
    n = len(view.ids)
    latent_out = np.empty((n, int(sketch_dim)), dtype=np.float32)
    summary_out = None
    activity_out = np.empty(n, dtype=np.float64)
    epi_out = np.zeros(n, dtype=np.float64)
    compute_epi = (
        cand_topos is not None and cand_ctx_keys is not None
        and wt_preds is not None and delta_preds is not None
    )

    for start, pred_norm, lat_np in _iter_predictor_latent_batches(predictor, view, sketch_dim):
        end = start + len(pred_norm)
        latent_out[start:end] = lat_np
        sm, act = trajectory_summary_and_activity(pred_norm)
        if summary_out is None:
            summary_out = np.empty((n, sm.shape[1]), dtype=np.float32)
        summary_out[start:end] = sm
        activity_out[start:end] = act

        if compute_epi:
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

    if summary_out is None:
        summary_out = np.empty((0, 0), dtype=np.float32)
    return latent_out, summary_out, activity_out, epi_out


@torch.no_grad()
def labeled_badcase_metrics(predictor, inputs, truth, sketch_dim=512):
    """Compute regime-symmetric labeled severity + latent/summary/activity on queried training data."""
    n = len(inputs.ids)
    criterion = resolve_criterion(predictor)
    e_rel = np.empty(n, dtype=np.float64)
    e_mae = np.empty(n, dtype=np.float64)
    latent_out = np.empty((n, int(sketch_dim)), dtype=np.float32)
    summary_out = None
    activity_out = np.empty(n, dtype=np.float64)

    for start, pred_norm, lat_np in _iter_predictor_latent_batches(predictor, inputs, sketch_dim):
        end = start + len(pred_norm)
        latent_out[start:end] = lat_np
        sm, act = trajectory_summary_and_activity(pred_norm)
        if summary_out is None:
            summary_out = np.empty((n, sm.shape[1]), dtype=np.float32)
        summary_out[start:end] = sm
        activity_out[start:end] = act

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
        activity=activity_out,
    )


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
