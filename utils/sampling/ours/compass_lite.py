"""R56. Input-only matched contrasts and frequency-weighted concave coverage."""
from collections import Counter, defaultdict
from itertools import combinations
import json

import numpy as np
from scipy.stats import rankdata

from budding_yeast_v2.data.systems.budding.parameters import PARAM_KEYS
from ..contracts import PoolInputs
from .compass_abc.proposal import units
from . import compass_r57
from .compass_abc.references import build_panel
from .compass_abc.scoring import score

POOL = {'compass_lite_pool': False, 'compass_lite_pool_perm': True}
POOL_METHODS = set(POOL) | set(compass_r57.METHODS)
R58 = "compass_r58_generate"
R59 = "compass_r59_generate_tv_only"
GEN_SCORES = {R58: 'itv', R59: 'tv'}
GEN = {**dict.fromkeys(GEN_SCORES, False), 'compass_lite_generate': False, 'compass_lite_generate_perm': True}
BACKGROUND = PARAM_KEYS.index('mdt')


def read_metadata(source, allowed):
    # Sequential reads avoid decompressing the whole archive for each block.
    ordered = np.sort(allowed)
    metadata = {}
    field = 'mutation_pairs_json' if 'mutation_pairs_json' in source.fields else 'candidate_metadata_json'
    keys = [field] + (['overrides_json'] if 'overrides_json' in source.fields else [])
    for start in range(0, len(ordered), 4096):
        ids = ordered[start:start+4096]
        raw = source.read(ids, keys)
        for j, i in enumerate(ids):
            stored = json.loads(str(raw[field][j]))
            pairs = stored if field == 'mutation_pairs_json' else stored['pairs']
            if 'overrides_json' not in raw and len(pairs) > 1:
                raise ValueError('Missing joint reference overrides')
            overrides = json.loads(str(raw['overrides_json'][j])) if 'overrides_json' in raw else {}
            metadata[i] = dict(pairs=pairs, _effective_overrides=overrides)
    return metadata


def describe(params, meta):
    row = units(meta['pairs'])
    bg = float(params[BACKGROUND])
    return (bg, len(row)), tuple((bg, a, b) for a, b in combinations(row, 2))


def frequencies(view):
    return Counter(e for p, m in zip(view.params, view.metadata, strict=True)
                   for e in describe(p, m)[1])


def _predict(panels, predictor, scales, scores, tv=None):
    # Bound peak memory even with many different doses. IDs are local to inference.
    lookup, params, initial, index = {}, [], [], []
    for panel in panels.values():
        row = []
        for p, y in zip(panel.params, panel.initial, strict=True):
            key = (p.tobytes(), y.tobytes())
            if key not in lookup:
                lookup[key] = len(params)
                params.append(p)
                initial.append(y)
            row.append(lookup[key])
        index.append(row)
    batch = PoolInputs(np.arange(len(params)), params, initial)
    out, offset = [], 0
    variation = []
    for start, value in predictor.batches(batch, physical=tv is None):
        if start != offset:
            raise ValueError('Out-of-order reference predictions')
        if tv is not None:
            value, batch_tv = compass_r57.decode_with_tv(predictor.normalization, value)
            variation.append(batch_tv)
        out.append(np.asarray(value))
        offset += len(value)
    if offset != len(params):
        raise ValueError('Missing reference predictions')
    scores[list(panels)] = score('A', np.concatenate(out)[index], scales)
    if tv is not None:
        tv[list(panels)] = np.concatenate(variation)[np.asarray(index)[:, -1]]
    return offset


def draw(groups, edges, scores, prior, history, count, seed, permute):
    """Use the random template's strata, including exact fallback slots."""
    rng = np.random.default_rng(seed)
    shuffle = np.random.default_rng([seed, 0xC056])
    chosen = rng.choice(len(groups), count, replace=False)
    slots, ids = defaultdict(list), defaultdict(list)
    for j, i in enumerate(chosen):
        slots[groups[i]].append(j)
    for i, group in enumerate(groups):
        ids[group].append(i)
    keys = {e: j for j, e in enumerate(dict.fromkeys(e for row in edges for e in row))}
    freq = np.asarray([prior[e] for e in keys], dtype=float)
    denom = np.asarray([1. + history[e] for e in keys])
    tables, changed = {}, 0
    for group, rows in ids.items():
        if not group[-1]:
            continue
        q = (rankdata(scores[rows]) - .5) * (2 / len(rows))
        if permute:
            shuffled = shuffle.permutation(q)
            changed += int(np.count_nonzero(q != shuffled))
            q = shuffled
        ix = np.asarray([[keys[e] for e in edges[i]] for i in rows])
        tables[group] = np.asarray(rows), ix, q, freq[ix], np.ones(len(rows), bool)
    for j, i in enumerate(chosen):
        group = groups[i]
        if not group[-1]:
            continue
        rows, ix, q, weight, available = tables[group]
        gain = (weight * np.log1p(q[:, None] / denom[ix])).sum(axis=1)
        gain[~available] = 0
        if not np.isfinite(gain).all() or gain.sum() <= 0:
            raise ValueError('Invalid coverage gain or missing prior')
        k = rng.choice(len(rows), p=gain / gain.sum())
        chosen[j] = rows[k]
        available[k] = False
        denom[ix[k]] += q[k]
    return chosen, dict(permuted=permute, changed_ranks=changed, strata=[
        dict(background=g[0], order=g[1], matched=g[2], size=len(rows), selected=len(slots[g]))
        for g, rows in ids.items()])


def select(view, train_inputs, predictor, scales, prior, count, seed, permute, *, variant=None):
    if not 0 < count <= len(view.ids) or len(np.unique(view.ids)) != len(view.ids):
        raise ValueError('Invalid candidate budget or duplicate IDs')
    groups, edges, reasons = [], [], Counter()
    scores = np.zeros(len(view.ids))
    tv = np.full(len(view.ids), np.nan) if variant is not None else None
    pending = defaultdict(dict)
    calls = 0
    for i, (p, y, meta) in enumerate(zip(view.params, view.initial, view.metadata, strict=True)):
        group, row = describe(p, meta)
        panel, reason = build_panel(meta['pairs'], meta['_effective_overrides'], p, y)
        groups.append((*group, panel is not None))
        edges.append(row)
        reasons[reason] += 1
        if panel is not None:
            block = pending[len(panel.params)]
            block[i] = panel
            if len(block) >= 128:
                calls += _predict(block, predictor, scales, scores, tv)
                block.clear()
    for block in pending.values():
        if block:
            calls += _predict(block, predictor, scales, scores, tv)
    diagnostics = {}
    if variant is not None:
        if permute:
            raise ValueError('R57 only permits interaction permutation')
        scores, diagnostics = compass_r57.combine(groups, scores, tv, seed, variant)
    idx, info = draw(groups, edges, scores, prior, frequencies(train_inputs), count, seed, permute)
    info.update(diagnostics, reference_status=dict(reasons), inference_rows=calls, available_candidates=len(view.ids),
                matched_selected=sum(groups[i][-1] for i in idx))
    return idx, info


def validate(method, pool, config):
    if method in POOL_METHODS or method in GEN:
        if pool != 'mutation' or config.candidate_window != 'disjoint_shard' or config.candidate_pool_size is not None:
            raise ValueError('COMPASS-Lite requires full disjoint mutation shards')
        if method in GEN and config.generation_mode != 'continuous':
            raise ValueError('COMPASS-Lite generation requires continuous mode')
