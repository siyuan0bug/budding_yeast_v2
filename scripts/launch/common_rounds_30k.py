"""Prepare the adopted 5k-to-30k protocol and check its on-disk run products."""
import csv
import json
import math
import os
from dataclasses import replace

import numpy as np

from budding_yeast_v2.data.dataset_archive import TrajectoryStore, atomic_json, file_sha256
from budding_yeast_v2.utils.sampling.baseline.hggs_full import HGGS_DISTANCE
from budding_yeast_v2.utils.sampling.benchmark.protocol import BenchmarkConfig, prepare_protocol
from budding_yeast_v2.utils.sampling.benchmark.reports import normalized_columns
from budding_yeast_v2.utils.sampling.generation.cohorts import verify_frozen_rules
from budding_yeast_v2.utils.sampling.layout import DATA, RESULTS, profile
from budding_yeast_v2.scripts.launch.round_evidence import check_identity, check_evidence

LHS_SPEC = DATA / 'offline_pools/lhs_matched_100000_seed42/lhs_specification.json'

BASE = BenchmarkConfig()
CONFIG = replace(BASE, budgets=(5000, 30000), epochs=(10, 200), warmup=(5, 10))
# The original split lives under the historical loss profile. Keep its files immutable.
SPLIT_BASE = replace(BASE, loss='rel_l2_safe')
SUFFIX = '' if CONFIG.loss == SPLIT_BASE.loss else '_' + profile(CONFIG)
BATCH = RESULTS / ('batches/common_rounds_5k_30k_100plus100_lhs10' + SUFFIX)
SHARED = RESULTS / ('shared/pool100k_5k_30k_100plus100' + SUFFIX)
RUN_ROOT = RESULTS / 'protocol_5k_30k_100plus100'
USE_LHS51 = os.getenv('BUDDING_LHS51') == '1'
if USE_LHS51:
    from budding_yeast_v2.scripts.launch.prepare_lhs51 import DEST, POOL
    SHARED = DEST
    LHS_SPEC = POOL/'lhs_specification.json'
    RUN_ROOT = RUN_ROOT.with_name(RUN_ROOT.name + '_lhs51')
    BATCH = BATCH.with_name(BATCH.name + '_lhs51')
SCHEDULE = dict(epochs=200, acquisition_epochs=100, acquisition_rounds=10,
                steps_per_epoch=235, warmup=10, lr_schedule='wsd',
                candidate_window='disjoint_shard', generation_mode='continuous',
                test_scope='both', step_mode='fixed', retrain_final=False)
SEEDS = (42, 123, 1024)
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
    if USE_LHS51:
        from budding_yeast_v2.scripts.launch.prepare_lhs51 import ORIGINAL
        for seed in seeds:
            root = SHARED/f'seed_{seed}'
            report = json.loads((root/'protocol.json').read_text())
            if (report['parent_sha256'] != file_sha256(ORIGINAL/root.name/'protocol.json')
                    or report['pools']['lhs']['sha256'] != file_sha256(POOL/'dataset.json')
                    or any(file_sha256(root/k) != v for k,v in report['artifacts'].items())):
                raise ValueError('Frozen LHS-51 protocol changed')
            with np.load(root/'lhs_split.npz') as split:
                order = split['random_order']
                np.testing.assert_array_equal(split['initial'], order[:5000])
                np.testing.assert_array_equal(np.load(root/'lhs_shards.npy'), order[5000:].reshape(10,8500))
            if file_sha256(lhs_spec) != json.loads((POOL/'run_config.json').read_text())['lhs_spec_sha256']:
                raise ValueError('Changed LHS-51 specification')
        atomic_json(BATCH/'schedule.json', SCHEDULE)
        return
    for seed in seeds:
        old = RESULTS/'shared/pool100k_rel_l2_safe'/f'seed_{seed}'/'configurations'/profile(SPLIT_BASE)
        previous = json.loads((old/'protocol.json').read_text())
        cfg = BenchmarkConfig(**dict(previous['config'], budgets=CONFIG.budgets, loss=CONFIG.loss,
                                    relative_l2_eps=CONFIG.relative_l2_eps,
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
        if 'real_reference' not in report:
            atomic_json(root/'protocol.json', dict(report, real_reference=ref))
        elif report['real_reference'] != ref:
            raise ValueError('Shared protocol real reference mismatch')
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
    if method in HGGS_DISTANCE:
        files += ['data/hggs_full_gf.json', 'data/ode_attempts.jsonl', 'data/acquisition.jsonl']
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


def _verify_full_hggs(directory, method, config, report):
    prefix = CONFIG.budgets[0]
    gf = json.loads((directory/'data/hggs_full_gf.json').read_text())
    labels = json.loads((directory/'data/label_access.json').read_text())
    if (gf['distance_mode'] != HGGS_DISTANCE[method]
            or config['pool'] != 'lhs' or report['generation_mode'] != 'continuous'
            or report['optimizer_steps'] != 47000 or report['steps_per_epoch'] != 235
            or report['unique_labels_accessed'] != 35000 or report['unique_training_inputs'] != 30000
            or report['coarse_labels'] != 10000 or report['gf_count'] != prefix
            or report['newly_accepted'] != 25000 or report['mgs_cycles'] != 10
            or gf['budgets'] != [2000, 2600, 3200, 3800, 4400, 5000]
            or len(gf['selected_ids']) != prefix or len(set(gf['selected_ids'])) != prefix
            or gf['boundary_ids'] != gf['selected_ids'][:2000]
            or len(gf['coarse_source_ids']) != 10000 or len(set(gf['coarse_source_ids'])) != 10000
            or sorted(gf['coarse_source_ids']) != labels['revealed_ids']
            or not set(gf['selected_ids']) <= set(gf['coarse_source_ids'])
            or report['gf_optimizer_steps'] != gf['pilot_optimizer_steps'] or report['gf_optimizer_steps'] != 14100
            or len(report['stage_records']) != 11):
        raise ValueError('Inconsistent full HGGS GF or query accounting')
    for stage in report['stage_records'][:-1]:
        details = stage['selection']['diagnostics']
        if (details['phase'], details['crossover_count'], details['mutation_count']) != ('mgs', 1500, 1000):
            raise ValueError('Unexpected HGGS A/D quota')


def verify_performance(path, metrics):
    """Check new runs against the full-precision summaries saved in completion.json."""
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(metrics) or {row['domain'] for row in rows} != set(metrics):
        raise ValueError('Incorrect performance domains')
    for row in rows:
        values = metrics[row['domain']]
        for key, expected in normalized_columns(values).items():
            if key == 'valid_channel_r2' and expected is None and row.get(key) == '':
                continue  # Every channel is constant.
            if (not row.get(key) or expected in ('', None)
                    or not math.isfinite(float(row[key])) or float(row[key]) != expected):
                raise ValueError(f"Missing or inconsistent {row['domain']} {key} in {path}")


def verify_public_tests(directory, metrics):
    summary = json.loads((directory/'eval/global_metrics_denorm.json').read_text())
    domains = {'lhs_test': ('synth_test', 5000), 'mutation_test': ('cross_pool_test', 5000),
               'real_mutants': ('real_mutants', 126)}
    if set(metrics) != set(domains):
        raise ValueError('Missing public test metrics')
    for domain, (key, count) in domains.items():
        data = summary.get(key, {})
        if (data.get('count') != count or metrics[domain]['count'] != count
                or (key != 'real_mutants' and data.get('source') != domain.removesuffix('_test'))
                or normalized_columns(data.get('trajectory_metrics', {})) != normalized_columns(metrics[domain])):
            raise ValueError(f'Invalid public test summary: {domain}')


def verify_result(directory, method):
    compact = (directory/'completion.json').is_file()
    marker = 'completion.json' if compact else '_state/completion.json'
    report = json.loads((directory/marker).read_text())
    config = json.loads((directory/'config.json').read_text())
    protocol = json.loads((SHARED/f"seed_{config['seed']}"/'protocol.json').read_text())
    formal = directory.parents[2].name == 'lhs'
    if formal:
        root = SHARED/directory.name
        check_identity(directory, method, root, SCHEDULE, LHS_SPEC,
                       backfill=report.get('cross_test_backfill'))
        required = set(expected_files(method)) - {'completion.json', 'train.log'}
        if not compact or not required.issubset(report['artifacts']):
            raise ValueError('Formal result lacks checksummed artifacts')
    epoch_cum, round_cum, total_steps = _expected_step_trajectory(config, report)
    full_hggs = method in HGGS_DISTANCE
    prefix, increment = 5000, 2500
    if (config['protocol'] != protocol['fingerprint'] or config['pool'] != directory.parents[2].name
            or directory.name != f"seed_{config['seed']}" or report['normalization'] != 'initial_train_frozen'
            or report['main_model_resets'] != int(full_hggs) or report['training_draw_slots'] != 30000
            or report['status'] != 'complete' or config['method'] != method
            or report['stage_budgets'] != list(range(prefix, 30001, increment))
            or report['stage_epochs'] != [10]*10+[100] or report['optimizer_steps'] != total_steps
            or report['adam_step'] != total_steps or not 101 <= report['final_best_epoch'] <= 200):
        raise ValueError(f'Unexpected completed protocol in {directory}')
    if report['ensemble_members'] != (2 if method in ('power', 'topk') else 1):
        raise ValueError('Unexpected ensemble size')
    if full_hggs:
        _verify_full_hggs(directory, method, config, report)
    elif (config.get('continual', {}).get('candidate_window') == 'disjoint_shard'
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
                expected_round = (index - 1) // increment + 1
                if (int(slot['slot']) != prefix + index or int(slot['round']) != expected_round
                        or int(slot['end_epoch']) != expected_round * 10
                        or int(slot['optimizer_steps']) != round_cum[expected_round]):
                    raise ValueError('Acquisition ledger schedule mismatch')
            if slots.line_num != 30000 - prefix + 1:
                raise ValueError('Incomplete acquisition ledger')
    if formal:
        check_evidence(directory, method, root, protocol, report)
    log = (directory/'train.log').read_text()
    for token in ('[Epoch 200/200]', f'member=0 steps={total_steps}', '[ACQUIRE]', '[CHECKPOINT]', '[COMPLETE]'):
        if token not in log:
            raise ValueError(f'Missing log entry {token} in {directory}')
    with (directory/'performance.csv').open() as f:
        expected = {'real_mutants', config['pool'] + '_test'}
        if formal or config.get('continual', {}).get('test_scope', 'both') == 'both':
            expected.update(('mutation_test', 'lhs_test'))
        if {r['domain'] for r in csv.DictReader(f)} != expected:
            raise ValueError('Missing evaluation domain')
    if formal:
        verify_public_tests(directory, report['stream_metrics'])
    if formal or config.get('continual', {}).get('test_scope') == 'source':
        verify_performance(directory/'performance.csv', report['stream_metrics'])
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
