"""Read-only input overlap audit for the Budding 5k/30k protocol. Print JSON to stdout."""
import argparse
import hashlib
from itertools import chain
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from budding_yeast_v2.data.dataset_archive import file_sha256, _array_digest
from budding_yeast_v2.data.systems.budding.parameters import PARAM_KEYS, get_default_params
from budding_yeast_v2.data.systems.budding.real_mutants import (
    INPUT_ATOL, INPUT_RTOL, REAL_MUTANTS, get_cached_real_params, inputs_close, visible_rows,
)
from budding_yeast_v2.data.systems.budding.specification import BuddingSystem
from budding_yeast_v2.utils.sampling.layout import RESULTS

CORE = [PARAM_KEYS.index(k) for k in sorted(get_default_params())]
COMMON = CORE + list(range(len(PARAM_KEYS), len(PARAM_KEYS) + 39))
WEIGHTS = np.random.default_rng(123).uniform(-1, 1, (len(COMMON), 6))
WEIGHTS /= np.sum(np.abs(WEIGHTS), axis=0)


def project(rows):
    # The transform has derivative 1/(atol+rtol*abs(x)). Along any matching
    # segment its change is <= 1/(1-rtol). Unit-L1 projections preserve this
    # bound. Float32 ties are also inside this envelope. Verify in full below.
    x = rows[:, COMMON].astype(np.float64)
    return (np.sign(x) * np.log1p(np.abs(x) * (INPUT_RTOL / INPUT_ATOL)) / INPUT_RTOL) @ WEIGHTS


def effective(rows):
    reset = np.where(rows[:, PARAM_KEYS.index('BUB2_active')] == 0, 0,
                     rows[:, PARAM_KEYS.index('init_BUB2')])
    return np.column_stack((rows[:, COMMON], reset, np.zeros(len(rows))))


def visible(rows):
    return visible_rows(rows[:, :len(PARAM_KEYS)], rows[:, len(PARAM_KEYS):])


class Protected:
    def __init__(self, rows, solver=None):
        self.rows = rows
        self.solver = effective(rows) if solver is None else solver
        self.visible = visible(rows)
        self.tree = cKDTree(project(rows))

    def matches(self, rows):
        for start in range(0, len(rows), 2048):
            part = rows[start:start+2048]
            raw = visible(part)
            neighbors = self.tree.query_ball_point(project(part), 1.01, p=np.inf, workers=1)
            left = np.repeat(np.arange(len(part)), [len(item) for item in neighbors])
            right = np.fromiter(chain.from_iterable(neighbors), dtype=int)
            for i in range(0, len(left), 4096):
                a, b = left[i:i+4096], right[i:i+4096]
                x, y = effective(part[a]), self.solver[b]
                near = inputs_close(x, y)
                raw_near = inputs_close(part[a], self.rows[b])
                exact = (x == y).all(axis=1)
                tied = (raw[a] == self.visible[b]).all(axis=1)
                for k in np.flatnonzero(near | tied | raw_near):
                    yield (int(start+a[k]), int(b[k]), bool(near[k]), bool(exact[k]), bool(tied[k]), bool(raw_near[k]))


def read_inputs(path, digest=None):
    if digest and file_sha256(path) != digest:
        raise ValueError(f'Changed input archive {path}')
    with np.load(path, allow_pickle=False) as z:
        return np.column_stack((z['params'], z['y_init'])).astype(np.float64, copy=False)


def segments(manifest):
    for seg in manifest['segments']:
        source = manifest['sources'][seg['source']]
        yield source['sha256'], seg['rows'], seg.get('count'), source['path']


def source_index(info):
    path = Path(info['path'])
    if file_sha256(path) != info['sha256']:
        raise ValueError('Offline manifest changed')
    lookup = {}
    for digest, rows, count, name in segments(json.loads(path.read_text())):
        if rows is None and count is None:
            with np.load(path.parent / name) as block:
                count = len(block['params'])
        for row in range(count) if rows is None else rows:
            lookup[digest, row] = len(lookup)
    if len(lookup) != info['rows']:
        raise ValueError('Ambiguous source rows')
    return lookup


def training(path, pool, lookup, info):
    selection = json.loads(path.read_text())
    ids = np.asarray(selection['rows'], dtype=int)
    if selection['source_sha256'] == info['sha256']:
        return pool[ids], np.zeros(len(ids), bool)
    source = path.parent / selection['source']
    if file_sha256(source) != selection['source_sha256']:
        raise ValueError(f'Changed training manifest {source}')
    manifest = json.loads(source.read_text())
    data = np.empty((manifest['rows'], pool.shape[1]))
    online = np.zeros(len(data), bool)
    offset = 0
    for digest, rows, count, name in segments(manifest):
        if (digest, 0 if rows is None else rows[0]) in lookup:
            for row in range(count) if rows is None else rows:
                data[offset] = pool[lookup[digest, row]]
                offset += 1
        else:
            values = read_inputs(source.parent / name)
            if rows is not None:
                values = values[rows]
            data[offset:offset+len(values)] = values
            online[offset:offset+len(values)] = True
            offset += len(values)
    if offset != len(data):
        raise ValueError('Incomplete training manifest')
    for key, values in [('params', data[:, :len(PARAM_KEYS)]), ('y_init', data[:, len(PARAM_KEYS):])]:
        if _array_digest(values) != manifest['fields'][key]['sha256']:
            raise ValueError(f'Changed training inputs in {source}: {key}')
    return data[ids], online[ids]


def audit(base, seeds, lhs51=False):
    shared = base / 'shared/pool100k_5k_30k_100plus100'
    runs = base / 'protocol_5k_30k_100plus100/fno'
    if lhs51:
        shared = shared.with_name(shared.name + '_lhs51')
        runs = runs.parent.with_name(runs.parent.name + '_lhs51')/'fno'
    results = []
    for seed in seeds:
        root = shared / f'seed_{seed}'
        protocol = json.loads((root / 'protocol.json').read_text())
        ref = protocol['real_reference']
        real = read_inputs(ref['path'], ref['sha256'])
        with np.load(ref['path']) as z:
            if [name.split('_')[0] for name in z['mutant_names']] != list(REAL_MUTANTS):
                raise ValueError('Real reference order changed')
        canonical = get_cached_real_params(BuddingSystem().defaults())
        if not np.array_equal(real[:, COMMON], canonical[:, :-2]):
            raise ValueError('Real reference inputs changed')
        real_guard = Protected(real, canonical)
        pools, splits, refs, labels = {}, {}, [], []
        for name, info in protocol['pools'].items():
            file = name + '_inputs.npz'
            pools[name] = read_inputs(root / file, protocol['artifacts'][file])
            file = name + '_split.npz'
            if file_sha256(root / file) != protocol['artifacts'][file]:
                raise ValueError('Frozen split changed')
            with np.load(root / file) as z:
                splits[name] = {k: z[k] for k in ('candidates', 'validation', 'test')}
            if not np.array_equal(np.sort(np.concatenate(list(splits[name].values()))), np.arange(len(pools[name]))):
                raise ValueError('Incomplete or overlapping split')
            for role in ('validation', 'test'):
                ids = splits[name][role]
                refs.append(pools[name][ids])
                labels.extend((name, role, int(row)) for row in ids)
        held = Protected(np.vstack(refs))

        def check(label, rows, indices, guard, *, mask=None, tests_only=False):
            hits = []
            for i, j, near, exact, tied, raw_near in guard.matches(rows):
                target = labels[j] if guard is held else ('real', 'reference', list(REAL_MUTANTS)[j])
                if tests_only and target[1] != 'test':
                    continue
                hits.append(dict(row=int(indices[i]), reference=target, solver_close=near,
                                 solver_exact=exact, float32_equal=tied, raw_close=raw_near,
                                 generated=bool(mask[i]) if mask is not None else None))
            distinct = len({hashlib.sha256(row.tobytes()).digest() for row in visible(rows)})
            results.append(dict(seed=seed, cohort=label, distinct_float32=distinct, rows=len(rows), generated=int(mask.sum()) if mask is not None else None,
                                protected='real' if guard is real_guard else 'test' if tests_only else 'validation+test',
                                matched_rows=len({h['row'] for h in hits}), pairs=hits))

        for name, values in pools.items():
            check(name+'/all', values, np.arange(len(values)), real_guard)
            for role in ('candidates', 'validation'):
                ids = splits[name][role]
                check(name+'/'+role, values[ids], ids, held, tests_only=role == 'validation')
            info = protocol['pools'][name]
            lookup = source_index(info)
            for done in sorted(runs.glob(f'{name}/*/*/seed_{seed}/completion.json')):
                selection = done.parent / 'data/dataset.json'
                if file_sha256(selection) != json.loads(done.read_text())['artifacts']['data/dataset.json']:
                    raise ValueError(f'Changed selection {selection}')
                data, mask = training(selection, values, lookup, info)
                label = str(done.parent.relative_to(runs))
                for guard in (held, real_guard):
                    check(label, data, np.arange(len(data)), guard, mask=mask)
    return dict(rtol=INPUT_RTOL, atol=INPUT_ATOL, reference_side='held or real',
                row_ids='zero-based pool or final training row, real reference by mutant ID', checks=results)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, default=RESULTS)
    cli.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 1024])
    cli.add_argument('--lhs51', action='store_true')
    args = cli.parse_args()
    print(json.dumps(audit(args.base, args.seeds, args.lhs51), indent=2))
