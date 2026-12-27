"""Sequential integrated-variance design on predicted trajectory summaries.

The first labeled batch is a fixed reference measure. Its losses are
recomputed under the current network. Only the design matrix changes
inside an acquisition round. No candidate targets or target-domain rows.
"""
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from ..baseline.regression import resolve_criterion
from ..contracts import SamplingResult


def summaries(predictor, inputs, reference=None):
    """Channel-wise temporal means and population stds in training coordinates."""
    n = len(inputs.ids)
    m = 0 if reference is None else len(reference)
    criterion = resolve_criterion(predictor)
    if not n or m > n or (m and criterion is None):
        raise ValueError("Expected a nonempty batch and active per_sample criterion")
    features, losses = [], np.empty(m)
    offset = 0
    for start, pred in predictor.batches(inputs):
        if start != offset or pred.ndim != 3:
            raise ValueError("Expected consecutive [batch, channel, time] predictions")
        offset += len(pred)
        features.append(np.column_stack((pred.mean(-1).numpy(), pred.std(-1, unbiased=False).numpy())))
        if start < m:
            stop = min(m, offset)
            y = predictor.normalization.targets(reference[start:stop])
            values = criterion.per_sample(pred[:stop-start], y.to(pred.device))
            if values.shape != (stop-start,):
                raise ValueError("Loss must be sample-wise")
            losses[start:stop] = values.detach().cpu().numpy()
    if offset != n:
        raise ValueError("Incomplete prediction stream")
    return np.vstack(features).astype(float), losses


def encode(features, anchors):
    """An intercept plus reference-centered summaries, unit norm per trajectory."""
    if not np.isfinite(features).all() or not np.isfinite(anchors).all():
        raise ValueError("Nonfinite summary")
    center = anchors.mean(0)
    radius = np.linalg.norm(anchors - center) / np.sqrt(len(anchors))
    phi = np.column_stack((np.ones(len(features)), (features-center) / (radius or 1.0)))
    return phi / np.linalg.norm(phi, axis=1, keepdims=True)


def moment(anchors, loss):
    if loss.shape != (len(anchors),) or not np.isfinite(loss).all() or (loss < 0).any():
        raise ValueError("Invalid reference losses")
    w = rankdata(loss) - 0.5
    return anchors.T @ ((w / w.sum())[:, None] * anchors)


def draw(train, pool, target, budget, seed):
    """Sample sequentially in proportion to gains, updating both quadratic forms."""
    if not 0 < budget <= len(pool):
        raise ValueError("Invalid selection budget")
    rng = np.random.default_rng(seed)
    chosen = np.empty(budget, dtype=np.int64)
    active = np.ones(len(pool), dtype=bool)
    with threadpool_limits(limits=1, user_api='blas'):
        precision = np.eye(train.shape[1]) + train.T @ train
        inverse = np.linalg.inv(precision)
        before = np.trace(target @ inverse)
        sandwich = inverse @ target @ inverse
        def diagonal(matrix):
            return np.einsum('ij,ij->i', pool @ matrix, pool)
        den = 1 + diagonal(inverse)
        num = diagonal(sandwich)
        reduction = 0.
        for step in range(budget):
            if not np.isfinite(num).all() or num.min() < -1e-10 or den.min() < 1-1e-9:
                raise FloatingPointError("Invalid design update")
            prob = np.where(active, np.maximum(num, 0.) / den, 0.)
            if prob.sum() == 0:
                prob = active.astype(float)
            i = rng.choice(len(pool), p=prob/prob.sum())
            chosen[step] = i
            active[i] = False
            v, b = inverse @ pool[i], sandwich @ pool[i]
            scale = 1 / den[i]
            change = num[i] * scale
            reduction += change
            # B' = B - vv'/d, S' = B' target B' with B = inverse.
            a = pool @ v
            num += scale * a * (change * a - 2 * (pool @ b))
            den -= scale * a**2
            vv = np.outer(v, v)
            inverse -= scale * vv
            sandwich += scale * (change * vv - np.outer(v, b) - np.outer(b, v))
        batch = pool[chosen]
        after = np.trace(np.linalg.solve(precision + batch.T @ batch, target))
        if not np.isclose(before - after, reduction, rtol=1e-7, atol=1e-12):
            raise FloatingPointError("Cumulative gain failed independent solve")
    return chosen, dict(proxy_before=float(before), proxy_after=float(after),
                        gain_sum=float(reduction), dimensions=int(train.shape[1]))


def select(ctx, budget, initial_budget, *, weighted=True):
    train, pool = ctx.train, ctx.pool
    if ctx.label_reader is not None:
        raise PermissionError("Reference design cannot read candidate labels")
    if not 0 < initial_budget <= len(train.inputs.ids) or len(train.trajectories) != len(train.inputs.ids):
        raise ValueError("Missing initial labeled prefix")
    ids = np.r_[train.inputs.ids, pool.ids]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Repeated or overlapping IDs")
    x, losses = summaries(ctx.predictor, train.inputs, train.trajectories[:initial_budget])
    y, _ = summaries(ctx.predictor, pool)
    anchors = x[:initial_budget]
    labeled = encode(x, anchors)
    target = moment(labeled[:initial_budget], losses if weighted else np.ones_like(losses))
    positions, details = draw(labeled, encode(y, anchors), target, budget, ctx.seed)
    details.update(reference_weighting='loss_rank' if weighted else 'uniform',
                   reference_count=int(initial_budget), reference_mean_loss=float(losses.mean()),
                   forward_rows=len(ids), criterion=type(resolve_criterion(ctx.predictor)).__name__)
    return SamplingResult(pool.ids[positions], diagnostics=details).validate(pool.ids, budget)
