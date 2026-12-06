"""Prepare the adopted 5k-to-30k protocol and check its on-disk run products."""
import csv
import json
import math
from dataclasses import replace

import numpy as np

from budding_yeast_v2.data.dataset_archive import TrajectoryStore, atomic_json, file_sha256
from budding_yeast_v2.utils.sampling.benchmark.protocol import BenchmarkConfig, prepare_protocol
from budding_yeast_v2.utils.sampling.generation.cohorts import verify_frozen_rules
from budding_yeast_v2.utils.sampling.layout import RESULTS, profile

BATCH = RESULTS / 'batches/common_rounds_5k_30k_100plus100'
SHARED = RESULTS / 'shared/pool100k_5k_30k_100plus100'
RUN_ROOT = RESULTS / 'protocol_5k_30k_100plus100'
SCHEDULE = dict(epochs=200, acquisition_epochs=100, acquisition_rounds=10,
                steps_per_epoch=235, warmup=10, lr_schedule='wsd',
                candidate_window='disjoint_shard', generation_mode='continuous')
SEEDS = (42, 123, 1024)
BASE = BenchmarkConfig()
CONFIG = replace(BASE, budgets=(5000, 30000), epochs=(10, 200), warmup=(5, 10))
LEGACY_FILES = (
    'config.json', 'train.log', 'loss.png', 'performance.csv',
    'stream/loss.png', 'stream/history.csv', 'stream/model.ckpt',
    'stream/global_best.ckpt', 'stream/last_weights.ckpt', 'stream/member_state.json',
    'stream/initial_dataset.json', 'stream/dataset.json',
    'eval/global_metrics_denorm.json', 'eval/per_mutant_metrics.csv',
    'eval/per_synth_test_metrics.csv', '_state/continual_state.json',
    '_state/label_access.json', '_state/completion.json',
)


def prepare(seeds, lhs_spec):
    for seed in seeds:
        old = RESULTS/'shared/pool100k_rel_l2_safe'/f'seed_{seed}'/'configurations'/profile(BASE)
        previous = json.loads((old/'protocol.json').read_text())
        cfg = BenchmarkConfig(**dict(previous['config'], budgets=CONFIG.budgets,
                                    epochs=CONFIG.epochs, warmup=CONFIG.warmup)).validate()
        root = prepare_protocol({k: v['path'] for k,v in previous['pools'].items()}, SHARED, cfg)
        report = json.loads((root/'protocol.json').read_text())
        for pool in previous['pools']:
            verify_frozen_rules(TrajectoryStore(report['pools'][pool]['path']), pool, lhs_spec)
            with np.load(root/f'{pool}_split.npz') as new, np.load(old/f'{pool}_split.npz') as prior:
                for key in ('candidates','validation','test','random_order'):
                    np.testing.assert_array_equal(new[key], prior[key])
                np.testing.assert_array_equal(new['initial'], prior['random_order'][:5000])
        ref = previous['real_reference']
        if file_sha256(ref['path']) != ref['sha256']:
            raise ValueError('Frozen real reference changed')
        with np.load(ref['path']) as z:
            if z['mutant_names'].size != 126:
                raise ValueError('Unexpected real reference count')
        atomic_json(root/'protocol.json', dict(report, real_reference=ref))
    atomic_json(BATCH/'schedule.json', SCHEDULE)


def legacy_files(method):
    files = list(LEGACY_FILES)
    if method in ('power', 'topk'):
        files += ['eval_ensemble/global_metrics_denorm.json','_state/member_1/model.ckpt',
                  '_state/member_1/history.csv', 'eval_ensemble/per_mutant_metrics.csv',
                  'eval_ensemble/per_synth_test_metrics.csv', '_state/member_1/member_state.json',
                  '_state/member_1/global_best.ckpt', '_state/member_1/last_weights.ckpt']
    if method in ('ogas_round','oed_temporal','hggs_gf_mgs','random_generate'):
        files += ['_state/generation.json','_state/ode_attempts.jsonl', '_state/acquisition.jsonl']
    if method == 'hggs_gf_mgs':
        files.append('_state/hggs_round_gf.json')
    if method == 'clustering_sensitivity':
        files.append('_state/cluster_distribution.npz')
    return files


COMMON_FILES = (
    'config.json', 'train.log', 'loss.png', 'history.csv', 'performance.csv',
    'acquisitions.csv', 'completion.json', 'model/model.ckpt', 'model/last_weights.ckpt',
    'data/initial_dataset.json', 'data/dataset.json', 'data/label_access.json',
    'eval/global_metrics_denorm.json', 'eval/per_mutant_metrics.csv', 'eval/per_synth_test_metrics.csv',
)


def expected_files(method):
    files = list(COMMON_FILES)
    if method in ('power', 'topk'):
        files += ['model/member_1/model.ckpt', 'eval_ensemble/global_metrics_denorm.json',
                  'eval_ensemble/per_mutant_metrics.csv', 'eval_ensemble/per_synth_test_metrics.csv']
    if method in ('ogas_round', 'oed_temporal', 'hggs_gf_mgs', 'breed', 'random_generate', 'ours_compass'):
        files += ['data/ode_attempts.jsonl', 'data/acquisition.jsonl']
    if method == 'hggs_gf_mgs':
        files.append('data/hggs_round_gf.json')
    if method == 'clustering_sensitivity':
        files.append('data/cluster_distribution.npz')
    return files


def _expected_step_trajectory(config, report):
    stage_budgets = list(report['stage_budgets'])
    stage_epochs = list(report['stage_epochs'])
    step_mode = report.get('step_mode') or config.get('continual', {}).get('step_mode', 'fixed')
    batch_size = int(config.get('training', {}).get('batch_size', CONFIG.batch_size))
    if step_mode == 'natural':
        stage_steps = [math.ceil(int(b) / batch_size) for b in stage_budgets]
    else:
        fixed = report.get('steps_per_epoch') or config.get('continual', {}).get('steps_per_epoch')
        sp = int(fixed) if fixed is not None else math.ceil(int(stage_budgets[-1]) / batch_size)
        stage_steps = [sp] * len(stage_budgets)
    epoch_cum = []
    round_cum = {}
    cum = 0
    ep = 0
    for s_idx, (n_ep, sp) in enumerate(zip(stage_epochs, stage_steps)):
        for _ in range(int(n_ep)):
            ep += 1
            cum += int(sp)
            epoch_cum.append((ep, cum))
        if s_idx < len(stage_budgets) - 1:
            round_cum[s_idx + 1] = cum
    return epoch_cum, round_cum, cum


def verify_result(directory, method):
    compact = (directory/'completion.json').is_file()
    marker = 'completion.json' if compact else '_state/completion.json'
    report = json.loads((directory/marker).read_text())
    config = json.loads((directory/'config.json').read_text())
    protocol = json.loads((SHARED/f"seed_{config['seed']}"/'protocol.json').read_text())
    epoch_cum, round_cum, total_steps = _expected_step_trajectory(config, report)
    if (config['protocol'] != protocol['fingerprint'] or config['pool'] != directory.parents[2].name
            or directory.name != f"seed_{config['seed']}" or report['normalization'] != 'initial_train_frozen'
            or report['main_model_resets'] != 0 or report['training_draw_slots'] != 30000
            or report['status'] != 'complete' or config['method'] != method
            or report['stage_budgets'] != list(range(5000,30001,2500))
            or report['stage_epochs'] != [10]*10+[100] or report['optimizer_steps'] != total_steps
            or report['adam_step'] != total_steps or not 101 <= report['final_best_epoch'] <= 200):
        raise ValueError(f'Unexpected completed protocol in {directory}')
    if report['ensemble_members'] != (2 if method in ('power', 'topk') else 1):
        raise ValueError('Unexpected ensemble size')
    if (config.get('continual', {}).get('candidate_window') == 'disjoint_shard'
            and 'unique_labels_accessed' in report
            and int(report['unique_labels_accessed']) > 30000):
        raise ValueError(f"Exceeded strict 30k ODE/label budget: {report['unique_labels_accessed']}")
    if report['generation_costs'] is not None and not any((directory/'data/chunks').glob('block_*.npz')):
        raise ValueError('Missing generated data blocks')
    for rel in (expected_files(method) if compact else legacy_files(method)):
        path = directory/rel
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing or empty {path}')
    for rel, digest in report['artifacts'].items():
        if file_sha256(directory/rel) != digest:
            raise ValueError(f'Artifact checksum mismatch: {directory/rel}')
    if compact:
        with (directory/'acquisitions.csv').open() as handle:
            slots = csv.DictReader(handle)
            for index, slot in enumerate(slots, start=1):
                expected_round = (index - 1) // 2500 + 1
                if (int(slot['slot']) != 5000 + index or int(slot['round']) != expected_round
                        or int(slot['end_epoch']) != expected_round * 10
                        or int(slot['optimizer_steps']) != round_cum[expected_round]):
                    raise ValueError('Acquisition ledger schedule mismatch')
            if slots.line_num != 25001:
                raise ValueError('Incomplete acquisition ledger')
    log = (directory/'train.log').read_text()
    for token in ('[Epoch 200/200]', f'member=0 steps={total_steps}', '[ACQUIRE]', '[CHECKPOINT]', '[COMPLETE]'):
        if token not in log:
            raise ValueError(f'Missing log entry {token} in {directory}')
    with (directory/'performance.csv').open() as f:
        if {r['domain'] for r in csv.DictReader(f)} != {'mutation_test','lhs_test','real_mutants'}:
            raise ValueError('Missing evaluation domain')
    history = 'history.csv' if compact else 'stream/history.csv'
    with (directory/history).open() as f:
        reader = csv.DictReader(f)
        required = {'epoch','optimizer_steps','train_loss','val_loss_synth','test_loss_real',
                    'test_loss_synth','test_real_bvrmse','test_real_safe_rel_l2','lr'}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError('Missing loss/monitor columns')
        if [(int(r['epoch']),int(r['optimizer_steps'])) for r in reader] != epoch_cum:
            raise ValueError('Incomplete primary epoch history')
    with (directory/'eval/per_synth_test_metrics.csv').open() as f:
        if sum(1 for _ in csv.DictReader(f)) != 5000:
            raise ValueError('Incomplete synthetic metrics')
    with (directory/'eval/per_mutant_metrics.csv').open() as f:
        names = [r['mutant_name'] for r in csv.DictReader(f)]
    with np.load(protocol['real_reference']['path'], allow_pickle=False) as ref:
        reference_names = ref['mutant_names'].astype(str).tolist()
    if len(names) != 126 or names != reference_names:
        raise ValueError('Incomplete per-mutant metrics')
    for name in names:
        path = directory/'eval/real_mutants'/(name.replace('/','_')+'.png')
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing mutant plot {path}')
