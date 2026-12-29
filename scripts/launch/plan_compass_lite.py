"""Print a checked R56–R59 experiment matrix. Never starts training."""
import json
import shlex
import sys

import numpy as np

from budding_yeast_v2.data.dataset_archive import file_sha256
from budding_yeast_v2.scripts.launch.common_rounds_30k import SCHEDULE, SEEDS
from budding_yeast_v2.scripts.launch.prepare_lhs51 import DEST
from budding_yeast_v2.utils.sampling.continual import CONTINUAL_METHODS, ContinualConfig
from budding_yeast_v2.utils.sampling.layout import RESULTS, experiment_directory
from budding_yeast_v2.utils.sampling.ours.compass_lite import POOL, GEN, GEN_SCORES, R58, R59, validate


def plan(*, r57=False, r58=False, r59=False):
    from budding_yeast_v2.utils.sampling.ours.compass_r57 import METHODS
    if sum((r57, r58, r59)) > 1:
        raise ValueError('Select one experiment matrix')
    methods = (*POOL, *(name for name in GEN if name not in GEN_SCORES))
    if r57:
        methods = tuple(METHODS)
    elif r58:
        methods = (R58,)
    elif r59:
        methods = (R59,)
    schedule = RESULTS/'batches/common_rounds_5k_30k_100plus100_lhs10_lhs51/schedule.json'
    output = RESULTS/'protocol_5k_30k_100plus100_lhs51'
    if json.loads(schedule.read_text()) != SCHEDULE:
        raise ValueError('Frozen schedule changed')
    cfg = ContinualConfig(**SCHEDULE).validate()
    jobs = []
    for seed in SEEDS:
        root = DEST/f'seed_{seed}'
        protocol = json.loads((root/'protocol.json').read_text())
        training = protocol['config']
        expected = dict(seed=seed, model='fno', width=192, batch_size=128, loss='rel_l2_safe',
                        budgets=[5000,30000], validation_scope='source', validation_metric='normalized_loss')
        if any(training[k] != v for k,v in expected.items()):
            raise ValueError(f'Unexpected protocol at {root}')
        for name, digest in protocol['artifacts'].items():
            if file_sha256(root/name) != digest:
                raise ValueError(f'Changed split artifact {name}')
        with np.load(root/'mutation_split.npz') as z:
            order = z['random_order']
            if (len(set(order)) != len(order) or len(order) != 90000 or
                    not np.array_equal(order[:5000], z['initial']) or set(order) != set(z['candidates']) or
                    set(order).intersection(np.r_[z['validation'], z['test']])):
                raise ValueError('Unexpected mutation split')
        for method in methods:
            if method not in CONTINUAL_METHODS:
                raise ValueError(method)
            validate(method, 'mutation', cfg)
            folder = experiment_directory(output, training, 'mutation', method, kind='continual_rounds')
            command = [sys.executable, '-m', 'budding_yeast_v2.utils.sampling.benchmark.cli',
                       'continual', '--pool', 'mutation', '--method', method, '--protocol', str(root),
                       '--output', str(output), '--continual-config', str(schedule), '--dry-run']
            jobs.append(dict(seed=seed, method=method, output=str(folder), exists=folder.exists(),
                             dry_run=shlex.join(command)))
    return jobs


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--r59', action='store_true', help='Check the three feedback-driven TV-only jobs')
    group.add_argument('--r58', action='store_true', help='Check the three feedback-driven ITV jobs')
    group.add_argument('--r57', action='store_true', help='Check the nine R57 pool jobs instead of R56')
    print(json.dumps(plan(**vars(parser.parse_args())), indent=2))
