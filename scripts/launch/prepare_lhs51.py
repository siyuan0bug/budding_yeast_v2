"""Freeze paired LHS-51 splits without changing the historical Mutation protocol."""
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from budding_yeast_v2.data.dataset_archive import TrajectoryStore, atomic_json, file_sha256, fingerprint
from budding_yeast_v2.data.systems.budding.real_mutants import visible_signatures
from budding_yeast_v2.utils.sampling.benchmark.protocol import effective_signatures
from budding_yeast_v2.utils.sampling.layout import RESULTS, DATA

ORIGINAL = RESULTS/'shared/pool100k_5k_30k_100plus100'
DEST = RESULTS/'shared/pool100k_5k_30k_100plus100_lhs51'
POOL = DATA/'offline_pools/lhs_matched_51_100000_seed42'
ROLES = ('candidates', 'validation', 'test')


def identities(data):
    args = data['params'], data['y_init']
    return list(zip(effective_signatures(*args), visible_signatures(*args), strict=True))


def split_for(seed, original, mutation, lhs, hold=5000, initial=5000):
    roles = {}
    for role in ROLES:
        for i in original[role]:
            for key in mutation[i]:
                if roles.setdefault(key, role) != role:
                    raise ValueError('Conflicting Mutation roles')
    inherited = {r: [] for r in ROLES}
    free = []
    for i, keys in enumerate(lhs):
        known = {roles[k] for k in keys if k in roles}
        if len(known) > 1:
            raise ValueError('Cross-domain role conflict')
        (inherited[known.pop()] if known else free).append(i)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 51, 202]))
    rest = rng.permutation(np.asarray(free, dtype=int))
    split = {}
    for role in ('validation', 'test'):
        need = hold - len(inherited[role])
        if not 0 <= need <= len(rest):
            raise ValueError('Infeasible holdout sizes')
        split[role] = np.concatenate((np.asarray(inherited[role], int), rest[:need]))
        rest = rest[need:]
    order = rng.permutation(np.concatenate((rest, np.asarray(inherited['candidates'], int))))
    split.update(candidates=np.sort(order), random_order=order, initial=order[:initial])
    return split, {k: len(v) for k, v in inherited.items()}


def prepare():
    manifest = POOL/'dataset.json'
    digest = file_sha256(manifest)
    qc = json.loads((POOL/'validation/numerical_qc.json').read_text())
    audit = json.loads((POOL/'validation/audit.json').read_text())
    if (qc['source_sha256'] != digest or qc['flagged_rows'] or qc['status'] != 'complete'
            or audit['status'] != 'passed' or audit['real_collisions_in_saved_pool']
            or json.loads((POOL/'completion.json').read_text())['manifest_sha256'] != digest):
        raise ValueError('Incomplete pool verification')
    lhs_data = TrajectoryStore(manifest).inputs()
    lhs = identities(lhs_data)
    if len(lhs) != 100000 or any(len(set(column)) != len(lhs) for column in zip(*lhs)):
        raise ValueError('Invalid LHS-51 cardinality')
    first = ORIGINAL/'seed_42/mutation_inputs.npz'
    with np.load(first) as z:
        mutation = identities(z)
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        cache = Path(tmp)/'lhs_inputs.npz'
        np.savez_compressed(cache, **lhs_data)
        for seed in (42, 123, 1024):
            old = ORIGINAL/f'seed_{seed}'
            report = json.loads((old/'protocol.json').read_text())
            ref = report['real_reference']
            mut = report['pools']['mutation']
            if (file_sha256(ref['path']) != ref['sha256'] or file_sha256(mut['path']) != mut['sha256']
                    or file_sha256(first) != report['artifacts']['mutation_inputs.npz']
                    or report['config']['seed'] != seed):
                raise ValueError('Frozen reference changed')
            root = Path(tmp)/old.name
            root.mkdir()
            for name in ('mutation_inputs.npz','mutation_split.npz'):
                shutil.copyfile(old/name, root/name)
                if file_sha256(root/name) != report['artifacts'][name]:
                    raise ValueError('Mutation artifact changed')
            shutil.copyfile(cache, root/cache.name)
            with np.load(root/'mutation_split.npz') as z:
                split, counts = split_for(seed, z, mutation, lhs)
            np.savez_compressed(root/'lhs_split.npz', **split)
            shards = split['random_order'][5000:].reshape(10, 8500)
            np.save(root/'lhs_shards.npy', shards)
            identity = dict(version='lhs51_inherit_mutation_v1', config=report['config'],
                pools=dict(mutation=mut,lhs=dict(path=str(manifest.resolve()),sha256=digest,rows=len(lhs))),
                real_reference=ref, parent_sha256=file_sha256(old/'protocol.json'),
                artifacts={p.name:file_sha256(p) for p in root.iterdir()})
            key = fingerprint(identity)
            atomic_json(root/'protocol.json', dict(identity, fingerprint=key, protocol_id=f'seed{seed}_{key[:12]}',
                inherited=counts,cross_pool_duplicate_groups=sum(counts.values()),
                actual_split_counts={p:{r:len(split[r]) for r in ROLES} for p in identity['pools']},
                source_trajectories_copied=False))
            print(seed, counts, key, flush=True)
        cache.unlink()
        if DEST.exists():
            raise FileExistsError(DEST)
        Path(tmp).rename(DEST)


if __name__ == '__main__':
    prepare()
