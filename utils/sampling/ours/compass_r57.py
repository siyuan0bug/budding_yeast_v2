"""Pool-only R57. Reuse one normalized forward pass per reference input."""
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

METHODS = {
    'compass_r57_pool': 'itv',
    'compass_r57_tv_only': 'tv',
    'compass_r57_perm_i': 'perm_i',
}


def decode_with_tv(normalization, values):
    """Compute TV before decoding. The interaction contrast uses physical units."""
    tv = values.double().diff(dim=-1).abs().sum(dim=-1).mean(dim=1).numpy()
    physical = normalization.decode(values).float()
    if not np.isfinite(tv).all() or not np.isfinite(physical.numpy()).all():
        raise FloatingPointError('Nonfinite R57 prediction')
    return physical, tv


def combine(groups, interaction, tv, seed, variant):
    """Only matched rows contribute. R56 draw converts the result into mass ranks."""
    if variant not in METHODS.values():
        raise ValueError('Unknown R57 score')
    scores = np.zeros(len(groups), dtype=float)
    matched = defaultdict(list)
    for i, group in enumerate(groups):
        if group[-1]:
            matched[group].append(i)
    shuffle = np.random.default_rng([seed, 0xC057])
    changed = 0
    for rows in matched.values():
        t = (rankdata(tv[rows]) - .5) / len(rows)
        if variant == 'tv':
            scores[rows] = t
            continue
        i = (rankdata(interaction[rows]) - .5) / len(rows)
        if variant == 'perm_i':
            shuffled = shuffle.permutation(i)
            changed += int(np.count_nonzero(i != shuffled))
            i = shuffled
        scores[rows] = i * t
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite R57 score')
    return scores, dict(score_variant=variant, interaction_permuted=variant == 'perm_i',
                        interaction_ranks_changed=changed, tv_space='normalized')
