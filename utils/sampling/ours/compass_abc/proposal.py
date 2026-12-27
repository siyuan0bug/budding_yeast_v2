"""Loss-guided reweighting of an existing legal prior, without oracle calls."""
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata


def units(pairs):
    """A composite mode on a single family counts once."""
    grouped = defaultdict(list)
    for family, mode in pairs:
        if not family or not mode or mode in grouped[family]:
            raise ValueError("Invalid or duplicate variant")
        grouped[family].append(mode)
    if not grouped:
        raise ValueError("Missing variant metadata")
    return tuple(sorted((f, tuple(sorted(m))) for f, m in grouped.items()))


def feedback(recipes, losses):
    """Midrank by order with one neutral observation per variant."""
    losses = np.asarray(losses, dtype=float)
    if losses.shape != (len(recipes),) or not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("Expected one finite nonnegative loss per recipe")
    rows = [units(pairs) for pairs in recipes]
    order = np.array([len(row) for row in rows])
    credits = defaultdict(list)
    for k in np.unique(order):
        idx = np.flatnonzero(order == k)
        ranks = (rankdata(losses[idx]) - 0.5) / len(idx)
        for i, r in zip(idx, ranks):
            for unit in rows[i]:
                credits[unit].append(r)
    return {a: (0.5 + sum(r)) / (1 + len(r)) for a, r in credits.items()}


def labeled_feedback(predictor, train, recipes):
    """Re-evaluate QueriedTraining in ID order using the current criterion."""
    from ...baseline.regression import resolve_criterion
    criterion = resolve_criterion(predictor)
    if criterion is None:
        raise ValueError("Active loss must support per_sample")
    ids = train.inputs.ids
    if len(set(ids)) != len(ids) or len(train.trajectories) != len(ids):
        raise ValueError("Expected unique, labeled training rows")
    losses = []
    for start, prediction in predictor.batches(train.inputs):
        if start != len(losses):
            raise ValueError("Non-contiguous prediction batches")
        truth = predictor.normalization.targets(train.trajectories[start:start + len(prediction)])
        values = criterion.per_sample(prediction, truth.to(prediction.device))
        if values.shape != (len(prediction),):
            raise ValueError("Loss reduction must preserve one value per row")
        losses.extend(values.detach().cpu().tolist())
    return feedback([recipes[i] for i in ids], losses)


def guided_candidates(prior, weights, count, rng, admissible, key, max_attempts):
    """Rejection sample P0(c)*mean(w) over actual post-policy candidates.

    prior(index) returns a Candidate or None. The caller owns the frozen
    exclusion service and unique draw indices. No trajectory is queried here.
    """
    if count <= 0 or max_attempts < count:
        raise ValueError("Invalid candidate budget")
    ceiling = max([0.5, *weights.values()])
    if not all(0 < w <= 1 for w in weights.values()):
        raise ValueError("Invalid feedback weights")
    chosen, seen = [], set()
    audit = dict(attempts=0, excluded=0, duplicate=0, rejected=0)
    for index in range(max_attempts):
        audit["attempts"] += 1
        item = prior(index)
        if item is None or item.is_real or not admissible(item):
            audit["excluded"] += 1
            continue
        identity = key(item)
        if identity in seen:
            audit["duplicate"] += 1
            continue
        row = units(item.metadata["pairs"])
        # Uniform choice of the distinguished unit gives mean(w) on marginalization.
        anchor = row[rng.integers(len(row))]
        if rng.random() * ceiling >= weights.get(anchor, 0.5):
            audit["rejected"] += 1
            continue
        chosen.append((item, anchor))
        seen.add(identity)
        if len(chosen) == count:
            return chosen, audit
    raise RuntimeError(f"Candidate shortfall: {len(chosen)}/{count}, {audit}")


def budding_prior(source, start_index):
    """Adapt a caller-owned mutation Proposals stream starting at a fresh offset."""
    if source.kind != "mutation" or start_index < 0:
        raise ValueError("Invalid mutation source or offset")

    def draw(index):
        result, reason = source.propose(start_index + index)
        return None if reason is not None else result[0]

    return draw
