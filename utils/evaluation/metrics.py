import math
import numpy as np
import torch
import torch.nn.functional as F


RELATIVE_L2_METRIC_VERSION = 'physical_bvrmse_safe_rel_l2_v4'
PHYSICAL_RELATIVE_L2_EPS = 0.01
SAMPLE_CHANNEL_REL_L2_NAME = 'Relative L2'  # One displayed metric; compatibility constant.
BOUNDED_VRMSE_VAR_FLOOR = 1e-10
BOUNDED_VRMSE_CAP = 1.0
BOUNDED_VRMSE_FIT_THRESHOLD = 0.50


def channel_reference_scales(targets, var_floor=BOUNDED_VRMSE_VAR_FLOOR):
    """Frozen per-channel fallback scale for zero-variance trajectories.

    Uses dataset-level std for variables that vary across samples, falling back
    to dataset-level RMS for globally constant conserved totals (e.g. CDC14T/NET1T),
    and 1.0 only if a channel is identically zero across every sample and time step.
    """
    y = torch.as_tensor(targets, dtype=torch.float64)
    if y.ndim == 2:
        y = y[None]
    if y.ndim != 3 or not torch.isfinite(y).all():
        raise ValueError('channel_reference_scales requires aligned finite V,T or N,V,T trajectories')
    g_var = y.var(dim=(0, 2), unbiased=False)
    g_rms = y.square().mean(dim=(0, 2)).sqrt()
    scale = torch.where(g_var > var_floor, g_var.sqrt(), g_rms)
    return torch.where(scale > 1e-12, scale, torch.ones_like(scale))


def normalized_channel_errors(predictions, targets, *, channel_scales=None,
                              var_floor=BOUNDED_VRMSE_VAR_FLOOR):
    """Dataset-scale channel-normalized signed errors in physical units.

    Mathematically identical to Z-score normalizing predictions and targets per
    channel using frozen test-set scale ``s_v = channel_reference_scales(targets)``
    (mean subtraction cancels in ``p_hat - y_hat``):
      - varying channels (Var > var_floor): ``s_v = Std_{i,t}(y_{i,v,t})``
      - constant conserved channels (Var <= var_floor): ``s_v = RMS_{i,t}(y_{i,v,t})``
      - identically zero channels (scale <= 1e-12): ``s_v = 1.0``
    """
    p = torch.as_tensor(predictions, dtype=torch.float64)
    y = torch.as_tensor(targets, dtype=torch.float64, device=p.device)
    if p.shape != y.shape or p.ndim not in (2, 3):
        raise ValueError('Expected aligned V,T or N,V,T physical trajectories')
    if p.ndim == 2:
        p, y = p[None], y[None]
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError('normalized_channel_errors requires finite prediction and truth')
    scales = (channel_reference_scales(y, var_floor=var_floor)
              if channel_scales is None
              else torch.as_tensor(channel_scales, dtype=torch.float64, device=p.device))
    if scales.ndim != 1 or len(scales) != y.shape[1]:
        raise ValueError('channel_scales must be a 1D tensor matching the channel count V')
    return (p - y) / scales.view(1, -1, 1).clamp_min(1e-12)


def channel_r2_metrics(predictions, targets, *, var_floor=BOUNDED_VRMSE_VAR_FLOOR):
    """Per-channel global R^2 averaged over non-constant channels.

    Matches valid_channel_correlation: constant or identically zero channels
    (Var_{i,t}(y_{i,v,t}) <= var_floor) are excluded from the R^2 mean and counted
    in undefined_r2_channels instead of dividing 0/0 or arbitrarily setting R^2=0.
    """
    p = torch.as_tensor(predictions, dtype=torch.float64)
    y = torch.as_tensor(targets, dtype=torch.float64, device=p.device)
    if p.shape != y.shape or p.ndim not in (2, 3):
        raise ValueError('Expected aligned V,T or N,V,T physical trajectories')
    if p.ndim == 2:
        p, y = p[None], y[None]
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError('channel_r2_metrics requires finite prediction and truth')
    g_var = y.var(dim=(0, 2), unbiased=False)
    valid = g_var > var_floor
    undefined = int((~valid).sum())
    if not bool(valid.any()):
        return None, undefined
    mse_v = (p - y).square().mean(dim=(0, 2))
    r2_v = 1.0 - mse_v[valid] / g_var[valid]
    return float(r2_v.mean()), undefined


def _normalized_scalar_metrics(p, y, *, channel_scales=None, var_floor=BOUNDED_VRMSE_VAR_FLOOR):
    norm_err = normalized_channel_errors(p, y, channel_scales=channel_scales, var_floor=var_floor)
    nmse = float(norm_err.square().mean())
    nrmse = float(math.sqrt(max(nmse, 0.0)))
    nmae = float(norm_err.abs().mean())
    nmaxe = float(norm_err.abs().amax(dim=-1).mean())
    return {
        'NMSE': nmse,
        'NRMSE': nrmse,
        'NMAE': nmae,
        'NMaxE': nmaxe,
    }


def bounded_vrmse_channels(predictions, targets, *, channel_scales=None,
                           var_floor=BOUNDED_VRMSE_VAR_FLOOR, cap=BOUNDED_VRMSE_CAP):
    """Per-sample, per-channel bounded VRMSE in [0, cap] (The Well / ODEBench R2+ twin).

    For each sample i and channel v:
      bVRMSE_{i,v} = min(RMSE(p_{i,v}, y_{i,v}) / sigma_{i,v}, cap),
    where sigma_{i,v} = Std_t(y_{i,v}) when Var_t(y_{i,v}) > var_floor, else the
    per-channel reference scale sigma_v^{ref}.
    """
    p = torch.as_tensor(predictions, dtype=torch.float64)
    y = torch.as_tensor(targets, dtype=torch.float64, device=p.device)
    if p.shape != y.shape or p.ndim not in (2, 3):
        raise ValueError('Expected aligned V,T or N,V,T physical trajectories')
    if p.ndim == 2:
        p, y = p[None], y[None]
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError('bounded_vrmse_channels requires finite prediction and truth')
    scales = (channel_reference_scales(y, var_floor=var_floor)
              if channel_scales is None
              else torch.as_tensor(channel_scales, dtype=torch.float64, device=p.device))
    if scales.ndim != 1 or len(scales) != y.shape[1]:
        raise ValueError('channel_scales must be a 1D tensor matching the channel count V')
    mse = (p - y).square().mean(dim=-1)
    var = y.var(dim=-1, unbiased=False)
    denom = torch.where(var > var_floor, var.sqrt(), scales.unsqueeze(0)).clamp_min(1e-12)
    return (mse.sqrt() / denom).clamp(max=float(cap))


def safe_sample_channel_relative_errors(predictions, targets, *, channel_scales=None,
                                        var_floor=BOUNDED_VRMSE_VAR_FLOOR):
    """Zero-hyperparameter physical sample/channel Safe Relative L2:

      SafeRelL2_{i,v} = RMSE_t(p_{i,v}, y_{i,v}) / sqrt(mean_t(y_{i,v}^2) + (s_v^{ref})^2),

    where s_v^{ref} is the frozen per-channel reference scale from channel_reference_scales.
    Eliminates zero-channel eps blow-up without any ad-hoc epsilon or ratio cap.
    """
    p = torch.as_tensor(predictions, dtype=torch.float64)
    y = torch.as_tensor(targets, dtype=torch.float64, device=p.device)
    if p.shape != y.shape or p.ndim not in (2, 3):
        raise ValueError('Expected aligned V,T or N,V,T physical trajectories')
    if p.ndim == 2:
        p, y = p[None], y[None]
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError('safe_sample_channel_relative_errors requires finite prediction and truth')
    scales = (channel_reference_scales(y, var_floor=var_floor)
              if channel_scales is None
              else torch.as_tensor(channel_scales, dtype=torch.float64, device=p.device))
    if scales.ndim != 1 or len(scales) != y.shape[1]:
        raise ValueError('channel_scales must be a 1D tensor matching the channel count V')
    rmse_t = (p - y).square().mean(dim=-1).sqrt()
    denom = (y.square().mean(dim=-1) + scales.unsqueeze(0).square()).sqrt().clamp_min(1e-12)
    return rmse_t / denom


def sample_channel_relative_errors(pred, target, eps=PHYSICAL_RELATIVE_L2_EPS):
    """Uncapped physical relative L2 for each sample/channel, norm over time.

    Same denominator structure as RelativeL2Loss, evaluated on physical values:
    ||prediction-target||_t / sqrt(||target||_t^2 + eps^2).
    eps is an energy-norm protection, not the legacy per-time amplitude floor.
    No log transform, recentering, output cap, or target clipping occurs here.
    """
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError('Physical Relative L2 requires a finite positive eps')
    p, y = torch.as_tensor(pred), torch.as_tensor(target)
    if p.shape != y.shape or p.ndim not in (2, 3):
        raise ValueError('Expected aligned V,T or N,V,T physical trajectories')
    if p.ndim == 2:
        p, y = p[None], y[None]
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError('Physical Relative L2 requires finite prediction and truth')
    # Double accumulation also avoids float32 energy overflow for finite inputs.
    numerator = torch.linalg.vector_norm(p-y, dim=-1, dtype=torch.float64)
    energy = torch.linalg.vector_norm(y, dim=-1, dtype=torch.float64)
    return numerator / torch.hypot(energy, energy.new_tensor(eps))


def relative_l2_loss(pred, target, eps=PHYSICAL_RELATIVE_L2_EPS):
    """Canonical physical, uncapped sample/channel Relative L2 scalar."""
    return sample_channel_relative_errors(pred, target, eps).mean()


def relative_error_decomposition(pred, target, *, variable_names=None, eps=PHYSICAL_RELATIVE_L2_EPS):
    """Read-only decomposition at the existing denominator-protection scale.

    Group sample/channel trajectories by target time-L2 energy: exactly zero,
    positive but <=eps, and >eps. No output clipping or metric reweighting.
    """
    original_p, original_y = torch.as_tensor(pred).detach().cpu(), torch.as_tensor(target).detach().cpu()
    p, y = original_p.double(), original_y.double()
    if p.ndim != 3 or p.shape != y.shape or min(p.shape) < 1:
        raise ValueError('Decomposition requires aligned nonempty N,V,T trajectories')
    relative = sample_channel_relative_errors(original_p, original_y, eps)
    energy = torch.linalg.vector_norm(y, dim=-1)
    mae, mse = (p-y).abs().mean(-1), (p-y).square().mean(-1)
    names = list(variable_names) if variable_names is not None else [str(i) for i in range(y.shape[1])]
    if len(names) != y.shape[1]:
        raise ValueError('Variable names must match the physical trajectory channels')
    total = float(relative.sum())
    def record(mask):
        count = int(mask.sum())
        return dict(sample_channel_count=count, fraction=count/relative.numel(),
            relative_mean=float(relative[mask].mean()) if count else None,
            MAE=float(mae[mask].mean()) if count else None,
            MSE=float(mse[mask].mean()) if count else None,
            share_of_total_relative_pct=100*float(relative[mask].sum())/total if total else 0.)
    exact = energy == 0
    near = energy <= eps
    return dict(eps=float(eps), definition='target time-L2 norm, physical; unchanged canonical Relative',
        groups=dict(exact_zero=record(exact), positive_near_zero=record(near & ~exact),
                    above_eps=record(~near)), near_zero_including_exact=record(near),
        per_variable=[dict(variable=name, exact_zero_count=int(exact[:, i].sum()),
            near_zero_count=int(near[:, i].sum()), sample_count=len(y),
            relative_mean=float(relative[:, i].mean()), MAE=float(mae[:, i].mean()), MSE=float(mse[:, i].mean()),
            share_of_total_relative_pct=100*float(relative[:, i].sum())/total if total else 0.)
            for i, name in enumerate(names)])


def calculate_metrics(pred, target, eps=PHYSICAL_RELATIVE_L2_EPS, *, channel_scales=None):
    # 动态适应维度：正常传入的 pred 和 target 形状是 (Batch, Vars, Time)
    if pred.dim() == 3:
        B, V, T = pred.shape
        # 将维度转换为 (Vars, Batch, Time) 后，展平为 (Vars, Batch * Time)
        # 这样就把同一变量的所有样本和时间步拼在了一起
        pred_v = pred.transpose(0, 1).reshape(V, -1)
        target_v = target.transpose(0, 1).reshape(V, -1)
    elif pred.dim() == 2:
        # 如果传入的是 (Vars, Time)
        pred_v = pred
        target_v = target
    else:
        # 兜底防错
        pred_v = pred.view(1, -1)
        target_v = target.view(1, -1)

    # ==========================================
    # 1. Canonical sample/channel physical RelL2, no ratio cap.
    # ==========================================
    rel_l2 = relative_l2_loss(pred, target, eps=eps)

    # ==========================================
    # 2. 计算 Per-variable Correlation (Pearson)
    # ==========================================
    pred_mean = pred_v.mean(dim=1, keepdim=True)
    target_mean = target_v.mean(dim=1, keepdim=True)

    pred_centered = pred_v - pred_mean
    target_centered = target_v - target_mean

    # 协方差与标准差乘积，同样分别得到 39 个值
    cov = torch.sum(pred_centered * target_centered, dim=1)
    std_prod = torch.sqrt(torch.sum(pred_centered ** 2, dim=1) * torch.sum(target_centered ** 2, dim=1))
    
    # 算出 39 个相关系数后求平均
    correlation = (cov / (std_prod + 1e-8)).mean()

    # ==========================================
    # 3. 计算 MAE 和 MSE（以及测试集冻结尺度线性归一化指标）
    # ==========================================
    # 对于这两个绝对绝对误差指标，不管展平算还是先求变量再求平均，数学上是完全等价的
    mae = torch.mean(torch.abs(pred_v - target_v))
    mse = F.mse_loss(pred_v, target_v)

    result = {
        'Relative L2': rel_l2.item(),
        'Correlation': correlation.item(),
        'MAE': mae.item(),
        'MSE': mse.item(),
    }
    if pred.dim() in (2, 3):
        result.update(_normalized_scalar_metrics(pred, target, channel_scales=channel_scales))
    return result


def trajectory_relative_errors(predictions, targets):
    """Per-input physical trajectory RelL2, shared by validation and reporting."""
    p=torch.as_tensor(predictions,dtype=torch.float64)
    y=torch.as_tensor(targets,dtype=torch.float64,device=p.device)
    return (torch.linalg.vector_norm((p-y).flatten(1),dim=1)
            /(torch.linalg.vector_norm(y.flatten(1),dim=1)+1e-8))


def per_sample_metrics(prediction, target, *, channel_scales=None,
                       fit_threshold=BOUNDED_VRMSE_FIT_THRESHOLD):
    p,y=torch.as_tensor(prediction),torch.as_tensor(target)
    values=calculate_metrics(p,y,channel_scales=channel_scales)
    bv=bounded_vrmse_channels(p,y,channel_scales=channel_scales)[0]
    safe_rel=safe_sample_channel_relative_errors(p,y,channel_scales=channel_scales)[0]
    bv_mean=float(bv.mean())
    r2_pos=float((1.0-bv.square()).mean())
    return dict(bounded_vrmse=bv_mean,
                r2_pos=r2_pos,
                fit_pass=bool(bv_mean<=float(fit_threshold)),
                MAE=values['MAE'],
                RMSE=float(math.sqrt(max(values['MSE'],0.0))),
                NMSE=values['NMSE'],
                NRMSE=values['NRMSE'],
                NMAE=values['NMAE'],
                NMaxE=values['NMaxE'],
                safe_rel_l2=float(safe_rel.mean()),
                MSE=values['MSE'],
                correlation=values['Correlation'],
                rel_l2=values['Relative L2'],
                trajectory_rel_l2=float(trajectory_relative_errors(p[None],y[None])[0]))


def summarize(predictions, targets, system_id=None):
    """One summary for static, pool-selection and Budding/Fission evaluation."""
    original_p,original_y=torch.as_tensor(predictions),torch.as_tensor(targets)
    p=original_p.detach().cpu().double();y=original_y.detach().cpu().double()
    if p.shape!=y.shape or p.ndim!=3 or not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise ValueError('Evaluation requires aligned finite B,V,T physical trajectories')
    if system_id is None:system_id='fission' if p.shape[1]==16 else 'budding' if p.shape[1]==39 else 'unspecified'
    metrics=calculate_metrics(original_p,original_y) if len(y) else None
    result=dict(count=len(y),metric_version=RELATIVE_L2_METRIC_VERSION,
        primary_metric='mean_bounded_vrmse',metric_space='physical',
        sample_channel_rel_l2=None if metrics is None else metrics[SAMPLE_CHANNEL_REL_L2_NAME],
        all_variables=metrics)
    result['all_16_vars' if system_id=='fission' else 'all_39_vars']=metrics
    if system_id=='budding':
        core=[0,1,2,3,4,20,22,33,35]
        result['core_9_vars']=calculate_metrics(original_p[:,core],original_y[:,core]) if len(y) else None
    if not len(y):return result
    rel=trajectory_relative_errors(p,y).numpy()
    scales=channel_reference_scales(y)
    norm_err=normalized_channel_errors(p,y,channel_scales=scales)
    sample_nrmse=norm_err.square().mean(dim=(1,2)).sqrt().numpy()
    r2_mean,r2_undef=channel_r2_metrics(p,y)
    bv=bounded_vrmse_channels(p,y,channel_scales=scales)
    sample_bv=bv.mean(dim=1).numpy()
    sample_r2p=(1.0-bv.square()).mean(dim=1).numpy()
    safe_rel=safe_sample_channel_relative_errors(p,y,channel_scales=scales)
    sample_safe_rel=safe_rel.mean(dim=1).numpy()
    fit_ok=sample_bv<=float(BOUNDED_VRMSE_FIT_THRESHOLD)
    a,b=p-p.mean(-1,keepdim=True),y-y.mean(-1,keepdim=True)
    denominator=(a.square().sum(-1)*b.square().sum(-1)).sqrt();valid=denominator>1e-12
    correlation=(a*b).sum(-1)[valid]/denominator[valid]
    result.update(macro_trajectory_rel_l2=float(rel.mean()),median_rel_l2=float(np.median(rel)),
        p90_rel_l2=float(np.quantile(rel,.9)),p95_rel_l2=float(np.quantile(rel,.95)),
        worst_10pct_mean_rel_l2=float(np.sort(rel)[-max(1,int(np.ceil(.1*len(rel)))):].mean()),
        global_frobenius_rel_l2=float(torch.linalg.vector_norm(p-y)/(torch.linalg.vector_norm(y)+1e-8)),
        valid_channel_correlation=float(correlation.mean()) if correlation.numel() else None,
        undefined_channel_correlations=int((~valid).sum()),
        mean_bounded_vrmse=float(sample_bv.mean()),
        median_bounded_vrmse=float(np.median(sample_bv)),
        p75_bounded_vrmse=float(np.quantile(sample_bv,.75)),
        p90_bounded_vrmse=float(np.quantile(sample_bv,.90)),
        mean_r2_pos=float(sample_r2p.mean()),
        fit_pass_count=int(fit_ok.sum()),
        fit_pass_rate=float(fit_ok.mean()),
        fit_pass_threshold=float(BOUNDED_VRMSE_FIT_THRESHOLD),
        rmse=float(math.sqrt(max(metrics['MSE'],0.0))),
        nmse=metrics['NMSE'],
        nrmse=metrics['NRMSE'],
        nmae=metrics['NMAE'],
        nmaxe=metrics['NMaxE'],
        valid_channel_r2=r2_mean,
        undefined_r2_channels=r2_undef,
        mean_sample_nrmse=float(sample_nrmse.mean()),
        median_sample_nrmse=float(np.median(sample_nrmse)),
        p90_sample_nrmse=float(np.quantile(sample_nrmse,.9)),
        p95_sample_nrmse=float(np.quantile(sample_nrmse,.95)),
        worst_10pct_mean_nrmse=float(np.sort(sample_nrmse)[-max(1,int(np.ceil(.1*len(sample_nrmse)))):].mean()),
        max_sample_nrmse=float(sample_nrmse.max()),
        std_sample_nrmse=float(sample_nrmse.std(ddof=0)),
        safe_sample_channel_rel_l2=float(sample_safe_rel.mean()),
        median_safe_rel_l2=float(np.median(sample_safe_rel)),
        p90_safe_rel_l2=float(np.quantile(sample_safe_rel,.90)),
        metric_definition='primary_metric: mean_bounded_vrmse = mean_i,v min(RMSE_iv/sigma_iv, 1.0) '
                          'with zero-var fallback to frozen dataset channel scale s_v^ref '
                          '(The Well VRMSE / ODEBench R2+ = 1 - bVRMSE^2, fit_pass <= 0.50); '
                          'channel-normalized metrics (NMSE, NRMSE, NMAE, NMaxE, valid_channel_r2): '
                          'evaluated in frozen test-set per-channel normalized space (p-y)/s_v^ref '
                          'with zero-variance fallback to channel RMS then 1.0, plus valid_channel_r2 '
                          'excluding zero-variance channels; '
                          'safe_sample_channel_rel_l2: mean_i,v RMSE_t(p_iv, y_iv)/sqrt(mean_t(y_iv^2)+(s_v^ref)^2), '
                          'physical, zero hyperparameters, no cap; '
                          'physical absolute metrics: MAE and RMSE=sqrt(MSE); '
                          'legacy compatibility: sample_channel_rel_l2 (eps=0.01) and macro_trajectory_rel_l2 retained.')
    if system_id=='budding':
        from budding_yeast_v2.data.systems.budding.pattern_groups import pattern_group_metadata
        core_r2,core_r2_undef=channel_r2_metrics(p[:,core],y[:,core])
        truth,pred=pattern_group_metadata(y.numpy()),pattern_group_metadata(p.numpy())
        matrix=np.zeros((6,6),dtype=np.int64)
        np.add.at(matrix,(truth['pattern_group_ids'],pred['pattern_group_ids']),1)
        total_n=int(matrix.sum())
        result.update(core_9_valid_channel_r2=core_r2,core_9_undefined_r2_channels=core_r2_undef,
                      six_group_accuracy=float(np.trace(matrix)/total_n) if total_n else 0.0,
                      six_group_confusion=matrix.tolist(),division_count_mae=float(np.abs(
                          truth['observed_division_counts']-pred['observed_division_counts']).mean()))
    return result
