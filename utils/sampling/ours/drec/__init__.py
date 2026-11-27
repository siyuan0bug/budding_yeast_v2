"""Dual-Residual Error-Calibrated (DREC) & Prospective OOS-DREC active learning package."""
from .surrogate import DualResidualCalibrator, smooth_fiber_scores, jittered_stratified_quantiles
from .selector import (
    OOS_DREC_POOL_METHODS,
    select_drec_pool,
    select_oos_drec_pool,
    select_hyb_drec_pool,
    select_oos_pure_drec_pool,
    select_hyb_pure_drec_pool,
    select_oos_rel_drec_pool,
)
from .synthesis import DRECBifSynthesis, DREC_GEN_METHODS

__all__ = [
    'DualResidualCalibrator',
    'smooth_fiber_scores',
    'jittered_stratified_quantiles',
    'OOS_DREC_POOL_METHODS',
    'select_drec_pool',
    'select_oos_drec_pool',
    'select_hyb_drec_pool',
    'select_oos_pure_drec_pool',
    'select_hyb_pure_drec_pool',
    'select_oos_rel_drec_pool',
    'DRECBifSynthesis',
    'DREC_GEN_METHODS',
]
