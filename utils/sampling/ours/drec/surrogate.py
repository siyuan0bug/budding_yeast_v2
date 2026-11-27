"""Closed-form Dual-Residual Error-Calibrated (DREC) & Prospective Out-of-Sample (OOS-DREC) surrogate.

Zero pool labels read; zero test/real access; zero extra ODEs; zero gene/system hardcoding.
Fits closed-form Ridge error regressors on dual residuals (normalized Relative L2 and physical MAE)
in the joint representation space [trajectory_summary(mean_pred), latent_sketch(h_0), log(u_power)].

Supported calibration modes:
- 'insample': R28 baseline fitted on post-training residuals of the current training set.
- 'oos': R29 Prospective Out-of-Sample DREC fitted on cumulative pre-retraining OOS residuals of
  newly acquired batches (eliminating differential in-sample memorization bias on L1/L2 & discrete KO).
  Falls back cleanly to 'insample' on Round 0 when no previous round exists.
- 'hybrid': 50/50 geometric blend of 'insample' (low variance) and 'oos' (unbiased) Ridge predictors.
"""
import inspect
import numpy as np
import torch

from ...baseline.geometry import gaussian_projection


def smooth_fiber_scores(u_coords, scores):
    """3-point local kernel smoothing [0.25, 0.5, 0.25] along sorted 1D fiber coordinates."""
    n = len(scores)
    s = np.maximum(np.asarray(scores, dtype=np.float64), 1e-12)
    if n <= 2:
        return s.copy()
    order = np.argsort(np.asarray(u_coords, dtype=np.float64))
    ordered = s[order]
    sm = np.empty_like(ordered)
    sm[0] = 0.75 * ordered[0] + 0.25 * ordered[1]
    sm[-1] = 0.25 * ordered[-2] + 0.75 * ordered[-1]
    if n > 2:
        sm[1:-1] = 0.25 * ordered[:-2] + 0.50 * ordered[1:-1] + 0.25 * ordered[2:]
    out = np.empty_like(s)
    out[order] = sm
    return np.maximum(out, 1e-12)


def jittered_stratified_quantiles(rng, k=9):
    """Full [0, 1] Latin-hypercube stratified jittered quantiles (zero comb spikes, zero boundary dead-zone)."""
    edges = np.arange(int(k), dtype=np.float64)
    u = (edges + rng.uniform(0.0, 1.0, size=int(k))) / float(k)
    return np.clip(u, 1e-4, 1.0 - 1e-4)


def _solve_dual_ridge(raw_x, y_rel_arr, y_mae_arr, ridge_ratio):
    """Closed-form standardized Ridge solver returning (mean, std, w_rel, w_mae, r2_rel, r2_mae)."""
    n = len(raw_x)
    mean = raw_x.mean(dim=0)
    std = raw_x.std(dim=0, unbiased=False).clamp_min(1e-6)
    x_std = (raw_x - mean) / std
    b_mat = torch.cat([x_std, torch.ones((n, 1), dtype=torch.float32)], dim=1).double()

    d = b_mat.shape[1]
    reg = torch.eye(d, dtype=torch.float64) * max(float(ridge_ratio) * float(n), 10.0)
    reg[-1, -1] = 1e-4
    ata = b_mat.T @ b_mat + reg

    y_rel = torch.tensor(np.log(np.maximum(y_rel_arr, 0.0) + 1e-4), dtype=torch.float64)
    y_mae = torch.tensor(np.log(np.maximum(y_mae_arr, 0.0) + 1e-4), dtype=torch.float64)

    w_rel = torch.linalg.solve(ata, b_mat.T @ y_rel)
    w_mae = torch.linalg.solve(ata, b_mat.T @ y_mae)

    pred_rel_log = (b_mat @ w_rel).numpy()
    pred_mae_log = (b_mat @ w_mae).numpy()
    r2_rel = float(1.0 - np.var(y_rel.numpy() - pred_rel_log) / max(np.var(y_rel.numpy()), 1e-12))
    r2_mae = float(1.0 - np.var(y_mae.numpy() - pred_mae_log) / max(np.var(y_mae.numpy()), 1e-12))
    return mean, std, w_rel.float(), w_mae.float(), r2_rel, r2_mae


def _predict_dual_ridge(raw_x, mean, std, w_rel, w_mae):
    x_std = (raw_x - mean) / std
    b_mat = torch.cat([x_std, torch.ones((len(raw_x), 1), dtype=torch.float32)], dim=1)
    log_rel = np.clip((b_mat @ w_rel).numpy(), -12.0, 12.0)
    log_mae = np.clip((b_mat @ w_mae).numpy(), -12.0, 12.0)
    return np.exp(log_rel), np.exp(log_mae)


class DualResidualCalibrator:
    """Closed-form Ridge residual calibrator (insample / prospective OOS / hybrid)."""

    def __init__(self, *, sketch_dim=512, ridge_ratio=0.08, oos_ridge_ratio=0.10,
                 mode='insample', alpha_u=0.5, gamma_rel=1.0, gamma_mae=0.5,
                 clip_bounds=(0.1, 10.0), rel_eps=0.01, min_oos_rows=64):
        if mode not in ('insample', 'oos', 'hybrid'):
            raise ValueError(f'Unknown DREC calibration mode: {mode!r}')
        self.sketch_dim = int(sketch_dim)
        self.ridge_ratio = float(ridge_ratio)
        self.oos_ridge_ratio = float(oos_ridge_ratio)
        self.mode = str(mode)
        self.alpha_u = float(alpha_u)
        self.gamma_rel = float(gamma_rel)
        self.gamma_mae = float(gamma_mae)
        self.clip_bounds = (float(clip_bounds[0]), float(clip_bounds[1]))
        self.rel_eps = float(rel_eps)
        self.min_oos_rows = int(min_oos_rows)

        self._in_model = None
        self._oos_model = None
        self._effective_mode = None
        self._fit_diagnostics = {}

    @staticmethod
    def compute_residuals(predictor, params_arr, y0_arr, y_true, *, rel_eps=0.01):
        """Compute ensemble-mean normalized Relative L2 and physical MAE residuals on revealed trajectories."""
        n = len(params_arr)
        device = predictor.device
        steps = predictor.steps
        bs = predictor.batch_size
        members = [m.to(device).eval() for m in predictor.members]
        err_rel = np.empty(n, dtype=np.float64)
        err_mae = np.empty(n, dtype=np.float64)
        with torch.no_grad():
            for start in range(0, n, bs):
                stop = min(start + bs, n)
                x, p = predictor.normalization.encode(params_arr[start:stop], y0_arr[start:stop], steps)
                x_d, p_d = x.to(device), p.to(device)
                preds = []
                for m in members:
                    fwd = getattr(m, 'forward_ic_time', m)
                    out = fwd(x_d, p_d).float()
                    if not torch.isfinite(out).all():
                        raise FloatingPointError(f'Nonfinite prediction in compute_residuals batch {start}')
                    preds.append(out)
                mean = torch.stack(preds, dim=0).mean(dim=0)
                yt = predictor.normalization.targets(y_true[start:stop]).to(device).float()
                diff = mean - yt
                num = torch.linalg.vector_norm(diff, dim=-1)
                den = torch.hypot(torch.linalg.vector_norm(yt, dim=-1), yt.new_tensor(rel_eps))
                err_rel[start:stop] = (num / den).mean(dim=-1).cpu().numpy()
                yp = predictor.normalization.decode(mean).cpu().numpy()
                err_mae[start:stop] = np.abs(yp - y_true[start:stop]).mean(axis=(1, 2))
        return err_rel, err_mae

    @staticmethod
    def _extract_batch(predictor, params_arr, y0_arr, *, sketch_dim=512, y_true=None, rel_eps=0.01):
        """Single batched GPU pass extracting u_power, trajectory summary F, latent sketch L, and optional residuals."""
        n = len(params_arr)
        device = predictor.device
        steps = predictor.steps
        bs = predictor.batch_size
        if len(predictor.members) < 2:
            raise ValueError('DualResidualCalibrator requires an ensemble of at least 2 members')

        m0 = predictor.members[0].to(device).eval()
        backbone0 = getattr(m0, 'model', m0)
        has_latent = 'return_features' in inspect.signature(backbone0.forward).parameters
        other_members = [m.to(device).eval() for m in predictor.members[1:]]

        u_power = np.empty(n, dtype=np.float64)
        feats_f = []
        feats_l = []
        err_rel = np.empty(n, dtype=np.float64) if y_true is not None else None
        err_mae = np.empty(n, dtype=np.float64) if y_true is not None else None

        proj = None
        with torch.no_grad():
            for start in range(0, n, bs):
                stop = min(start + bs, n)
                x, p = predictor.normalization.encode(params_arr[start:stop], y0_arr[start:stop], steps)
                x_d, p_d = x.to(device), p.to(device)

                if has_latent:
                    out0, lat0 = backbone0(x_d, p_d, return_features=True)
                    out0 = out0.float()
                    raw_lat = lat0.float().transpose(1, 2).flatten(1)
                else:
                    fwd0 = getattr(m0, 'forward_ic_time', m0)
                    out0 = fwd0(x_d, p_d).float()
                    raw_lat = out0.transpose(1, 2).flatten(1)

                if not torch.isfinite(out0).all():
                    raise FloatingPointError(f'Nonfinite primary prediction in DREC batch {start}')

                if proj is None:
                    proj_cpu = gaussian_projection(raw_lat.shape[1], sketch_dim, predictor.sketch_seed)
                    proj = proj_cpu.to(device=device, dtype=torch.float32)
                feats_l.append((raw_lat @ proj).cpu())

                preds = [out0]
                for om in other_members:
                    fwd = getattr(om, 'forward_ic_time', om)
                    out_m = fwd(x_d, p_d).float()
                    if not torch.isfinite(out_m).all():
                        raise FloatingPointError(f'Nonfinite ensemble member prediction in DREC batch {start}')
                    preds.append(out_m)

                stack = torch.stack(preds, dim=0)                              # (M, B, V, T)
                mean = stack.mean(dim=0)                                       # (B, V, T)
                var = (stack - mean.unsqueeze(0)).square().mean(dim=(0, 2, 3)) # (B,)
                u_power[start:stop] = var.cpu().numpy()

                f_sum = torch.cat([
                    mean.mean(dim=-1),
                    mean.std(dim=-1, unbiased=False),
                    mean.amax(dim=-1),
                    mean[:, :, -1],
                ], dim=-1)
                feats_f.append(f_sum.cpu())

                if y_true is not None:
                    yt = predictor.normalization.targets(y_true[start:stop]).to(device).float()
                    diff = mean - yt
                    num = torch.linalg.vector_norm(diff, dim=-1)
                    den = torch.hypot(torch.linalg.vector_norm(yt, dim=-1), yt.new_tensor(rel_eps))
                    err_rel[start:stop] = (num / den).mean(dim=-1).cpu().numpy()

                    yp = predictor.normalization.decode(mean).cpu().numpy()
                    err_mae[start:stop] = np.abs(yp - y_true[start:stop]).mean(axis=(1, 2))

        f_all = torch.cat(feats_f, dim=0)
        l_all = torch.cat(feats_l, dim=0)
        lu = torch.tensor(np.log(np.maximum(u_power, 1e-12)), dtype=torch.float32).unsqueeze(1)
        design = torch.cat([f_all, l_all, lu], dim=1)
        return u_power, design, err_rel, err_mae

    @staticmethod
    def _match_oos_rows(train_inputs, oos_residuals):
        """Align stored prospective OOS residuals against current train_inputs by ID or effective signature."""
        if not oos_residuals:
            return None, None, None
        rel_arr = np.asarray(oos_residuals.get('rel_norm', ()), dtype=np.float64)
        mae_arr = np.asarray(oos_residuals.get('mae_norm', ()), dtype=np.float64)
        if len(rel_arr) == 0 or len(rel_arr) != len(mae_arr):
            return None, None, None

        if 'ids' in oos_residuals and oos_residuals['ids'] is not None:
            oos_ids = np.asarray(oos_residuals['ids'], dtype=np.int64)
            lookup = {int(rid): idx for idx, rid in enumerate(oos_ids)}
            matched_pos, matched_rel, matched_mae = [], [], []
            for pos, rid in enumerate(train_inputs.ids):
                hit = lookup.get(int(rid))
                if hit is not None:
                    matched_pos.append(pos)
                    matched_rel.append(rel_arr[hit])
                    matched_mae.append(mae_arr[hit])
            if matched_pos:
                return (
                    np.asarray(matched_pos, dtype=np.int64),
                    np.asarray(matched_rel, dtype=np.float64),
                    np.asarray(matched_mae, dtype=np.float64),
                )

        if 'signatures' in oos_residuals and oos_residuals['signatures'] is not None:
            import hashlib
            oos_sigs = list(oos_residuals['signatures'])
            lookup = {str(sig): idx for idx, sig in enumerate(oos_sigs)}
            p_arr = np.round(np.asarray(train_inputs.params, dtype=np.float64), 8)
            y_arr = np.round(np.asarray(train_inputs.initial, dtype=np.float64), 8)
            matched_pos, matched_rel, matched_mae = [], [], []
            for pos in range(len(train_inputs.ids)):
                h = hashlib.sha256()
                h.update(np.ascontiguousarray(p_arr[pos], dtype=np.float64).tobytes())
                h.update(np.ascontiguousarray(y_arr[pos], dtype=np.float64).tobytes())
                hit = lookup.get(h.hexdigest())
                if hit is not None:
                    matched_pos.append(pos)
                    matched_rel.append(rel_arr[hit])
                    matched_mae.append(mae_arr[hit])
            if matched_pos:
                return (
                    np.asarray(matched_pos, dtype=np.int64),
                    np.asarray(matched_rel, dtype=np.float64),
                    np.asarray(matched_mae, dtype=np.float64),
                )
        return None, None, None

    def fit(self, predictor, train_inputs, train_trajectories, *, oos_residuals=None):
        """Fit closed-form Ridge regressors on already-queried training inputs & residuals."""
        u_tr, raw_x, err_rel, err_mae = self._extract_batch(
            predictor,
            train_inputs.params,
            train_inputs.initial,
            sketch_dim=self.sketch_dim,
            y_true=train_trajectories,
            rel_eps=self.rel_eps,
        )
        n = len(u_tr)
        matched_pos, oos_rel, oos_mae = (None, None, None)
        if self.mode in ('oos', 'hybrid') and oos_residuals is not None:
            matched_pos, oos_rel, oos_mae = self._match_oos_rows(train_inputs, oos_residuals)
        n_oos = 0 if matched_pos is None else len(matched_pos)
        has_oos = n_oos >= self.min_oos_rows

        self._in_model = None
        self._oos_model = None

        diag = dict(
            drec_mode=self.mode,
            drec_train_rows=int(n),
            drec_oos_matched_rows=int(n_oos),
            drec_train_rel_mean=float(np.mean(err_rel)),
            drec_train_mae_mean=float(np.mean(err_mae)),
            drec_train_u_mean=float(np.mean(u_tr)),
        )

        if self.mode == 'insample' or not has_oos:
            mean, std, wr, wm, r2r, r2m = _solve_dual_ridge(raw_x, err_rel, err_mae, self.ridge_ratio)
            self._in_model = (mean, std, wr, wm)
            self._effective_mode = 'insample'
            diag.update(drec_effective_mode='insample', drec_ridge_r2_rel=r2r, drec_ridge_r2_mae=r2m)
        elif self.mode == 'oos':
            pos_t = torch.as_tensor(matched_pos, dtype=torch.long)
            mean, std, wr, wm, r2r, r2m = _solve_dual_ridge(raw_x[pos_t], oos_rel, oos_mae, self.oos_ridge_ratio)
            self._oos_model = (mean, std, wr, wm)
            self._effective_mode = 'oos'
            diag.update(drec_effective_mode='oos', drec_ridge_r2_rel=r2r, drec_ridge_r2_mae=r2m)
        else:  # hybrid
            m_in = _solve_dual_ridge(raw_x, err_rel, err_mae, self.ridge_ratio)
            pos_t = torch.as_tensor(matched_pos, dtype=torch.long)
            m_oos = _solve_dual_ridge(raw_x[pos_t], oos_rel, oos_mae, self.oos_ridge_ratio)
            self._in_model = m_in[:4]
            self._oos_model = m_oos[:4]
            self._effective_mode = 'hybrid'
            diag.update(
                drec_effective_mode='hybrid',
                drec_ridge_r2_rel=m_in[4],
                drec_ridge_r2_mae=m_in[5],
                drec_oos_ridge_r2_rel=m_oos[4],
                drec_oos_ridge_r2_mae=m_oos[5],
            )

        self._fit_diagnostics = diag
        return dict(diag)

    def score(self, predictor, params_arr, y0_arr, *, ref_medians=None):
        """Predict dual residual multipliers & calibrated scores on unlabelled candidates."""
        if self._effective_mode is None:
            raise RuntimeError('DualResidualCalibrator must be fit() before score()')
        u_pow, raw_x, _, _ = self._extract_batch(
            predictor,
            params_arr,
            y0_arr,
            sketch_dim=self.sketch_dim,
            y_true=None,
            rel_eps=self.rel_eps,
        )
        if self._effective_mode in ('insample', 'oos'):
            model = self._in_model if self._effective_mode == 'insample' else self._oos_model
            pred_rel, pred_mae = _predict_dual_ridge(raw_x, *model)
            if ref_medians is None:
                med_rel = max(float(np.median(pred_rel)), 1e-8)
                med_mae = max(float(np.median(pred_mae)), 1e-8)
            else:
                med_rel, med_mae = float(ref_medians[0]), float(ref_medians[1])
            medians_out = (med_rel, med_mae)
            rel_ratio = pred_rel / med_rel
            mae_ratio = pred_mae / med_mae
        else:  # hybrid 50/50 geometric blend of median-normalized ratios
            pr_in, pm_in = _predict_dual_ridge(raw_x, *self._in_model)
            pr_oos, pm_oos = _predict_dual_ridge(raw_x, *self._oos_model)
            if ref_medians is None:
                m_ri = max(float(np.median(pr_in)), 1e-8)
                m_mi = max(float(np.median(pm_in)), 1e-8)
                m_ro = max(float(np.median(pr_oos)), 1e-8)
                m_mo = max(float(np.median(pm_oos)), 1e-8)
            else:
                m_ri, m_mi, m_ro, m_mo = (float(x) for x in ref_medians)
            medians_out = (m_ri, m_mi, m_ro, m_mo)
            rel_in = pr_in / m_ri
            mae_in = pm_in / m_mi
            rel_oos = pr_oos / m_ro
            mae_oos = pm_oos / m_mo
            rel_ratio = np.sqrt(np.maximum(rel_in * rel_oos, 1e-12))
            mae_ratio = np.sqrt(np.maximum(mae_in * mae_oos, 1e-12))
            pred_rel, pred_mae = rel_ratio, mae_ratio

        lo, hi = self.clip_bounds
        r_rel = np.clip(rel_ratio, lo, hi)
        r_mae = np.clip(mae_ratio, lo, hi)

        u_safe = np.maximum(u_pow, 1e-12)
        u_term = (u_safe ** self.alpha_u) if self.alpha_u > 0.0 else np.ones_like(u_safe)
        rel_term = (r_rel ** self.gamma_rel) if self.gamma_rel > 0.0 else np.ones_like(r_rel)
        mae_term = (r_mae ** self.gamma_mae) if self.gamma_mae > 0.0 else np.ones_like(r_mae)
        s_drec = u_term * rel_term * mae_term
        return dict(
            score=np.maximum(s_drec, 1e-12),
            u_power=u_safe,
            pred_rel=pred_rel,
            pred_mae=pred_mae,
            r_rel=r_rel,
            r_mae=r_mae,
            medians=medians_out,
        )
