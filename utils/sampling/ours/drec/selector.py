"""Track A fixed-pool DREC & Prospective OOS-DREC selectors (zero pool labels read)."""
import numpy as np
import torch

from ...baseline.uncertainty import _power_sample_indices
from ...contracts import SamplingResult
from .surrogate import DualResidualCalibrator

OOS_DREC_POOL_METHODS = (
    'ours_oos_drec_pool',
    'ours_hyb_drec_pool',
    'ours_oos_pure_drec_pool',
    'ours_hyb_pure_drec_pool',
    'ours_oos_rel_drec_pool',
)


def _run_drec_pool(context, budget, *, method, mode, alpha_u, gamma_rel, gamma_mae, clip_bounds):
    cal = DualResidualCalibrator(
        sketch_dim=context.sketch_dim,
        ridge_ratio=0.08,
        oos_ridge_ratio=0.10,
        mode=mode,
        alpha_u=alpha_u,
        gamma_rel=gamma_rel,
        gamma_mae=gamma_mae,
        clip_bounds=clip_bounds,
    )
    fit_diag = cal.fit(
        context.predictor,
        context.train.inputs,
        context.train.trajectories,
        oos_residuals=getattr(context, 'oos_residuals', None),
    )
    scored = cal.score(context.predictor, context.pool.params, context.pool.initial)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(context.seed) & 0x7FFFFFFF)
        indices = _power_sample_indices(scored['score'], int(budget), beta=1.0)
    indices = np.asarray(indices, dtype=np.int64)

    diagnostics = dict(
        method=method,
        ensemble_members=len(context.predictor.members),
        alpha_u=cal.alpha_u,
        gamma_rel=cal.gamma_rel,
        gamma_mae=cal.gamma_mae,
        clip_bounds=list(cal.clip_bounds),
        power_beta=1.0,
        **fit_diag,
        u_power_selected_mean=float(np.mean(scored['u_power'][indices])),
        u_power_pool_mean=float(np.mean(scored['u_power'])),
        pred_rel_selected_mean=float(np.mean(scored['pred_rel'][indices])),
        pred_rel_pool_mean=float(np.mean(scored['pred_rel'])),
        pred_mae_selected_mean=float(np.mean(scored['pred_mae'][indices])),
        pred_mae_pool_mean=float(np.mean(scored['pred_mae'])),
    )
    return SamplingResult(context.pool.ids[indices], diagnostics=diagnostics)


def select_drec_pool(context, budget):
    """R28 Track A baseline: in-sample dual-residual calibrated Power sampling."""
    return _run_drec_pool(
        context, budget,
        method='ours_drec_pool', mode='insample',
        alpha_u=0.5, gamma_rel=1.0, gamma_mae=0.5, clip_bounds=(0.1, 10.0),
    )


def select_oos_drec_pool(context, budget):
    """R29 Flagship #1: Cumulative Prospective Out-of-Sample DREC (0.5 / 1.0 / 0.5)."""
    return _run_drec_pool(
        context, budget,
        method='ours_oos_drec_pool', mode='oos',
        alpha_u=0.5, gamma_rel=1.0, gamma_mae=0.5, clip_bounds=(0.1, 10.0),
    )


def select_hyb_drec_pool(context, budget):
    """R29 Flagship #2: 50/50 In-Sample + Prospective OOS Hybrid DREC (0.5 / 1.0 / 0.5)."""
    return _run_drec_pool(
        context, budget,
        method='ours_hyb_drec_pool', mode='hybrid',
        alpha_u=0.5, gamma_rel=1.0, gamma_mae=0.5, clip_bounds=(0.1, 10.0),
    )


def select_oos_pure_drec_pool(context, budget):
    """R29 Flagship #3: Pure Prospective OOS Dual-Residual Surrogate (learned U weight, alpha_u=0.0)."""
    return _run_drec_pool(
        context, budget,
        method='ours_oos_pure_drec_pool', mode='oos',
        alpha_u=0.0, gamma_rel=1.5, gamma_mae=0.5, clip_bounds=(0.05, 50.0),
    )


def select_hyb_pure_drec_pool(context, budget):
    """R29 Flagship #4: Pure Hybrid Dual-Residual Surrogate (learned U weight, alpha_u=0.0)."""
    return _run_drec_pool(
        context, budget,
        method='ours_hyb_pure_drec_pool', mode='hybrid',
        alpha_u=0.0, gamma_rel=1.5, gamma_mae=0.5, clip_bounds=(0.05, 50.0),
    )


def select_oos_rel_drec_pool(context, budget):
    """R29 Ablation: Single-Residual (Rel L2 only, gamma_mae=0.0) Prospective OOS-DREC."""
    return _run_drec_pool(
        context, budget,
        method='ours_oos_rel_drec_pool', mode='oos',
        alpha_u=0.5, gamma_rel=1.5, gamma_mae=0.0, clip_bounds=(0.1, 10.0),
    )
