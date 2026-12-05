"""Polanska Eq.5 ODE residual with CP-PRE per-channel calibration modulation."""
import numpy as np
import torch

from budding_yeast_v2.utils.physics.canonical_rhs import rhs
from .uncertainty import _power_sample_indices
from ..contracts import PoolInputs, SamplingResult


def continuous_mask(y, window=4):
    """Bracket directed event crossings and observed resets, not whole threshold bands.

    A slowly varying prediction near CLB2=.3 is not an event at every point.
    No true candidate event times are needed or accepted by this function.
    """
    clb2, clb5, ori, spn = y[:, 2], y[:, 3], y[:, 33], y[:, 35]
    events = torch.zeros((len(y), y.shape[-1]), dtype=torch.bool, device=y.device)
    for signal, downward in ((clb2 - .3, True), (clb2 + clb5 - .2, True),
                             (ori - 1., False), (spn - 1., False)):
        a, b = signal[:, :-1], signal[:, 1:]
        events[:, 1:] |= ((a >= 0) & (b < 0)) if downward else ((a <= 0) & (b > 0))
    # MASS grows continuously; only downward drops are division evidence.
    events[:, 1:] |= y[:, 0, :-1] - y[:, 0, 1:] > .1
    for channel, threshold in ((33, .5), (34, .3), (35, .3)):
        a, b = y[:, channel, :-1], y[:, channel, 1:]
        events[:, 1:] |= ((a - b) > threshold) & (b < .25 * a)
    # Event flags have zero between-event derivative in the canonical model.
    for channel in (36, 38):
        events[:, 1:] |= (y[:, channel, 1:] - y[:, channel, :-1]).abs() > .3
    near = torch.nn.functional.max_pool1d(events[:, None].to(y.dtype),
        kernel_size=2 * window + 1, stride=1, padding=window)[:, 0].bool()
    return ~near


def _continuous_residual(trajectories, params, horizon=210., *, sample_ids=None):
    y = torch.as_tensor(np.asarray(trajectories).copy(), dtype=torch.float64)
    p = torch.as_tensor(np.asarray(params).copy(), dtype=torch.float64)
    if (y.ndim!=3 or y.shape[1]!=39 or y.shape[-1]<5 or p.ndim!=2 or len(p)!=len(y)
            or not torch.isfinite(y).all() or not torch.isfinite(p).all()
            or not np.isfinite(horizon) or horizon<=0):
        raise ValueError('PRE requires aligned finite 39D physical trajectories and positive horizon')
    ids=np.arange(len(y)) if sample_ids is None else np.asarray(sample_ids)
    if ids.shape!=(len(y),):raise ValueError('PRE sample IDs must align with trajectories')
    dt = horizon / (y.shape[-1] - 1)
    continuous = continuous_mask(y)
    # Every point in a central-difference stencil must be continuous.
    mask = continuous[:, :-2] & continuous[:, 1:-1] & continuous[:, 2:]
    # Four-point padding is conservative, not part of the event itself. A
    # noisy surrogate may make these neighborhoods overlap over the full
    # horizon. Shrink only the extra padding, retaining every detected event
    # and requiring all three points of each difference to be event-free.
    windows=torch.full((len(y),),4,dtype=torch.int64)
    minimum=min(8,y.shape[-1]-2)
    for window in (3,2,1,0):
        sparse=mask.sum(1)<minimum
        if not sparse.any():break
        safe=continuous_mask(y[sparse],window)
        mask[sparse]=safe[:,:-2]&safe[:,1:-1]&safe[:,2:]
        windows[sparse]=window
    empty=~mask.any(1)
    if empty.any():
        bad=ids[empty.numpy()].tolist()
        raise ValueError(f'Physics-PRE has no event-free three-point stencil even without padding; sample_ids={bad}')
    derivative = (y[:, :, 2:] - y[:, :, :-2]) / (2 * dt)
    time = torch.linspace(dt, horizon - dt, y.shape[-1] - 2, dtype=y.dtype)
    predicted_rhs = rhs(y[:, :, 1:-1].transpose(1, 2), p, time).transpose(1, 2)
    abs_error = (derivative - predicted_rhs).abs()
    finite_ch = torch.isfinite(abs_error).all(1)
    invalid = mask & ~finite_ch
    if invalid.any():
        bad=ids[invalid.any(1).numpy()].tolist()
        raise FloatingPointError(f'Physics-PRE nonfinite ODE residual on continuous stencils; sample_ids={bad}')
    diagnostics=dict(adaptive_event_padding=[dict(sample_id=int(ids[i]),window=int(windows[i]),
        continuous_stencils=int(mask[i].sum())) for i in torch.where(windows<4)[0].tolist()],
        minimum_continuous_stencils=int(mask.sum(1).min()),
        masked_nonfinite_points=int((~mask&~finite_ch).sum()))
    return abs_error, mask, diagnostics


def residual_scores(trajectories, params, horizon=210., *, sample_ids=None,
                    channel_scale=None, return_diagnostics=False):
    abs_error, mask, diagnostics = _continuous_residual(
        trajectories, params, horizon, sample_ids=sample_ids
    )
    if channel_scale is not None:
        scale = np.asarray(channel_scale, dtype=np.float64)
        if scale.shape != (39,) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('PRE channel_scale must be a finite positive 39D vector')
        abs_error = abs_error / torch.as_tensor(scale, dtype=abs_error.dtype)[None, :, None]
    error = abs_error.mean(1)
    # Multiplication would propagate NaN from a masked singular event point.
    scores=(torch.where(mask,error,0.).sum(1)/mask.sum(1)).numpy()
    return (scores,diagnostics) if return_diagnostics else scores


def calibration_channel_scale(context, *, max_samples=512, floor=1e-3):
    """CP-PRE per-channel modulation scale from already-queried training inputs."""
    train_inputs = context.train.inputs
    n_train = len(train_inputs.ids)
    if n_train > max_samples:
        pick = np.sort(np.random.default_rng(context.seed).choice(n_train, max_samples, replace=False))
        ref_view = PoolInputs(train_inputs.ids[pick], train_inputs.params[pick], train_inputs.initial[pick])
    else:
        ref_view = train_inputs
    sum_sq = np.zeros(39, dtype=np.float64)
    total_stencils = 0
    padding_audit = []
    masked_nonfinite = 0
    for start, predicted in context.predictor.batches(ref_view, physical=True):
        end = start + len(predicted)
        abs_error, mask, details = _continuous_residual(
            predicted.numpy(), ref_view.params[start:end], sample_ids=ref_view.ids[start:end]
        )
        padding_audit.extend(details['adaptive_event_padding'])
        masked_nonfinite += details['masked_nonfinite_points']
        valid_sq = torch.where(mask[:, None, :], abs_error.square(), 0.0)
        sum_sq += valid_sq.sum((0, 2)).numpy()
        total_stencils += int(mask.sum().item())
    rms = np.sqrt(sum_sq / max(total_stencils, 1))
    scale = np.maximum(rms, float(floor))
    return scale, dict(
        calibration_samples=int(len(ref_view.ids)),
        calibration_stencils=int(total_stencils),
        padding_audit=padding_audit,
        masked_nonfinite_points=int(masked_nonfinite),
    )


def select(context, budget, name):
    floor = 1e-3
    channel_scale, cal_audit = calibration_channel_scale(context, max_samples=512, floor=floor)
    audit = dict(
        calibration_reference=cal_audit['padding_audit'],
        candidates=[],
        masked_nonfinite_points=cal_audit['masked_nonfinite_points'],
    )
    scores = np.empty(len(context.pool.ids), dtype=np.float64)
    for start, predicted in context.predictor.batches(context.pool, physical=True):
        end = start + len(predicted)
        params = context.pool.params[start:end]
        values, details = residual_scores(
            predicted.numpy(), params,
            sample_ids=context.pool.ids[start:end],
            channel_scale=channel_scale,
            return_diagnostics=True,
        )
        audit['candidates'].extend(details['adaptive_event_padding'])
        audit['masked_nonfinite_points'] += details['masked_nonfinite_points']
        scores[start:end] = values
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite normalized PRE acquisition score')
    if name == 'physics_pre_topk':
        indices = np.argsort(-scores, kind='stable')[:budget]
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(context.seed)
            indices = _power_sample_indices(scores, budget).numpy()
    return SamplingResult(context.pool.ids[indices], diagnostics=dict(
        source='Polanska2026 Eq.5 + CP-PRE per-channel calibration modulation',
        task_adaptation='canonical 39D ODE, central difference, predicted-event mask, per-channel RMS modulation (no nearest-truth division)',
        channel_scale=channel_scale.tolist(),
        channel_scale_floor=floor,
        calibration_samples=cal_audit['calibration_samples'],
        event_padding_audit=audit,
        selected_scores=scores[indices].tolist(),
        training_reference_labels_only=True))
