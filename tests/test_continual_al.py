"""Tests for unified 200-epoch WSD continual AL (single-model & M=2 ensemble)."""
import csv
from dataclasses import replace
import json
import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

from budding_yeast_v2.models.yeast_lit_module import YeastLitModule
from budding_yeast_v2.utils.sampling.benchmark.protocol import prepare_protocol
from budding_yeast_v2.utils.sampling.continual import (
    CONTINUAL_METHODS,
    ContinualConfig,
    continual_schedule,
    run_continual,
)
from test_sampling_benchmark import config, make_pool


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setenv('SAMPLING_RESOURCE_DIR', str(tmp_path / 'locks'))
    monkeypatch.setenv('SAMPLING_IO_ADMISSION', 'warn')
    monkeypatch.setenv('SAMPLING_MEMORY_PRESSURE_POLICY', 'available')


def test_wsd_lr_schedule_matches_warmup_stable_decay():
    mod = YeastLitModule(
        model_name='fno',
        width=8,
        modes=4,
        n_blocks=1,
        loss_type='rel_l2_safe',
        lr=1e-3,
        min_lr=1e-5,
        max_epochs=200,
        warmup_epochs=10,
        lr_schedule='wsd',
        stable_epochs=120,
    )
    opt_cfg = mod.configure_optimizers()
    sched = opt_cfg['lr_scheduler']['scheduler']
    lrs = []
    for _ in range(200):
        lrs.append(sched.get_last_lr()[0])
        opt_cfg['optimizer'].step()
        sched.step()
    assert lrs[:10] == pytest.approx([1e-3 * i / 10 for i in range(1, 11)])
    # Epoch 10..119 constant peak LR (WSD stable plateau)
    assert lrs[10] == pytest.approx(1e-3)
    assert lrs[60] == pytest.approx(1e-3)
    assert lrs[119] == pytest.approx(1e-3)
    # Epoch 120..199 cosine decay to min_lr
    assert lrs[120] == pytest.approx(1e-3)
    assert lrs[160] == pytest.approx(0.5 * (1e-3 + 1e-5), rel=1e-3)
    assert lrs[199] < 2e-5 and lrs[199] >= 1e-5


def test_continual_schedule_exact_200_epoch_10_round_contract():
    cfg = ContinualConfig().validate()
    assert cfg.acquisition_rounds == 10 and cfg.lr_schedule == 'wsd'
    assert cfg.candidate_pool_size is None and cfg.retrain_final is False
    rounds, budgets, epochs = continual_schedule(2000, 10000, 200, 120, cfg.acquisition_rounds)
    assert rounds == 10
    assert budgets == (2000, 2800, 3600, 4400, 5200, 6000, 6800, 7600, 8400, 9200, 10000)
    assert epochs == (12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 80)
    assert sum(epochs) == 200 and math.ceil(10000 / 128) * 200 == 15800


@pytest.mark.parametrize('method,expected_members', [('lcmd_ll', 1), ('power', 2)])
def test_continual_single_and_ensemble_m2_no_reset_full_pool_and_resume(tmp_path, method, expected_members):
    assert method in CONTINUAL_METHODS
    source, _ = make_pool(tmp_path / 'pool', count=32)
    cfg = replace(
        config(),
        budgets=(4, 8),
        epochs=(1, 4),
        warmup=(0, 1),
        batch_size=4,
        ensemble_members=2,
        loss='rel_l2_safe',
        validation_metric='normalized_loss',
    )
    root = prepare_protocol({'mutation': source, 'lhs': source}, tmp_path / 'protocol', cfg)
    c_cfg = dict(epochs=4, acquisition_epochs=2, warmup=1, acquisition_rounds=2, lr_schedule='wsd')

    # Inject interruption after stage 0 selection to verify stage-boundary recovery without AdamW reset.
    from budding_yeast_v2.utils.sampling.continual import runner as crunner
    original_advance = crunner._advance_member
    interrupted = {'done': False}

    def flaky_advance(member_index, stage_end, *args, **kwargs):
        if stage_end == 2 and member_index == 0 and not interrupted['done']:
            interrupted['done'] = True
            raise RuntimeError('injected continual interruption at stage 1')
        return original_advance(member_index, stage_end, *args, **kwargs)

    with patch.object(crunner, '_advance_member', flaky_advance):
        with pytest.raises(RuntimeError, match='injected continual interruption'):
            run_continual(root, 'mutation', method, tmp_path / 'runs', continual_config=c_cfg, diagnostic_only=True)

    output = run_continual(root, 'mutation', method, tmp_path / 'runs', continual_config=c_cfg, diagnostic_only=True)
    report = json.loads((output / 'completion.json').read_text())
    assert not (output/'_state').exists() and not (output/'stream').exists()
    assert report['status'] == 'complete'
    assert report['accepted'] == 8 and report['newly_accepted'] == 4
    assert report['main_model_resets'] == 0
    assert report['ensemble_members'] == expected_members
    assert report['lr_schedule'] == 'wsd'
    assert report['steps_per_epoch'] == 2  # ceil(8 / 4) = 2
    assert report['optimizer_steps'] == 8 and report['adam_step'] == 8.0
    assert report['stage_budgets'] == [4, 6, 8]
    assert report['stage_epochs'] == [1, 1, 2]
    assert [r['adam_step'] for r in report['stage_records']] == [2.0, 4.0, 8.0]
    # Full remaining candidate pool was scored (no subsampling).
    with np.load(root / 'mutation_split.npz') as z:
        n_candidates = len(z['candidates'])
        holdout = set(np.r_[z['validation'], z['test']])
    assert report['stage_records'][0]['selection']['candidate_pool_evaluated'] == n_candidates - 4
    assert report['stage_records'][1]['selection']['candidate_pool_evaluated'] == n_candidates - 6
    access = json.loads((output / 'data/label_access.json').read_text())
    assert not holdout & set(access['revealed_ids'])
    assert (output / 'eval/global_metrics_denorm.json').exists()
    assert not list(output.rglob('*.npz'))
    if expected_members > 1:
        assert report['ensemble_metrics'] is not None
        assert (output / 'eval_ensemble/global_metrics_denorm.json').exists()
    else:
        assert report['ensemble_metrics'] is None
    # Idempotent reload check
    assert run_continual(root, 'mutation', method, tmp_path / 'runs', continual_config=c_cfg, diagnostic_only=True) == output


def test_continual_cli_dry_run(tmp_path, capsys):
    from budding_yeast_v2.utils.sampling.benchmark.cli import main
    main([
        'continual',
        '--protocol', str(tmp_path / 'proto'),
        '--pool', 'mutation',
        '--method', 'power',
        '--dry-run',
    ])
    payload = json.loads(capsys.readouterr().out)
    assert payload['method'] == 'power' and payload['workflow'] == 'continual_rounds_wsd_v2'
    assert payload['continual']['acquisition_rounds'] == 10 and payload['continual']['lr_schedule'] == 'wsd'


@pytest.mark.parametrize('method', [
    'low_rank', 'clustering_sensitivity', 'lev_input', 'eracs_regression',
    'peaks_regression', 'random_generate', 'hggs_mgs', 'oed_temporal', 'ogas_round',
])
def test_common_round_adapters_train_and_evaluate(tmp_path, method, monkeypatch):
    from budding_yeast_v2.utils.sampling.continual import generation
    from budding_yeast_v2.utils.sampling.baseline.ogas import OGASConfig
    if method in generation.GENERATORS:
        original_acquire = generation._acquire
        def small_queries(*args, **kwargs):
            kwargs.update(bank_size=12, query_batch_size=2)
            return original_acquire(*args, **kwargs)
        monkeypatch.setattr(generation, '_acquire', small_queries)
    if method == 'ogas_round':
        monkeypatch.setattr(generation, 'OGASConfig', lambda **_: OGASConfig(width=16, updates=1, diffusion_steps=4, sampling_steps=4, exploration=.2))
    source, _ = make_pool(tmp_path / 'pool', count=60)
    cfg = replace(config(), budgets=(4, 12), epochs=(1, 4), warmup=(0, 0), batch_size=4)
    root = prepare_protocol({'mutation': source, 'lhs': source}, tmp_path / 'protocol', cfg)
    output = run_continual(root, 'mutation', method, tmp_path/'runs', diagnostic_only=True,
        continual_config=dict(epochs=4, acquisition_epochs=2, acquisition_rounds=2, workers=1))
    report = json.loads((output/'completion.json').read_text())
    assert report['stage_budgets'] == [4, 8, 12]
    assert report['training_draw_slots'] == 12 and report['unique_training_inputs'] <= 12
    assert report['optimizer_steps'] == 12 and report['final_best_epoch'] in (3, 4)
    for key in ('primary_checkpoint', 'last_checkpoint'):
        assert (output/report[key]).is_file()
    stages = report['stage_records'][:2]
    if method in generation.GENERATORS:
        assert [r['selection']['diagnostics']['feedback_rows'] for r in stages] == [4, 8]
    if method == 'ogas_round':
        events = [json.loads(line) for line in (output/'data/acquisition.jsonl').read_text().splitlines()]
        assert sum(event['guided_queries'] for event in events) >= 1
        assert report['generation_costs']['ddpm_updates'] == 2
    if method == 'oed_temporal':
        events = [json.loads(line) for line in (output/'data/acquisition.jsonl').read_text().splitlines()]
        for event in events:
            expected = 4 if event['accepted_total'] <= 8 else 8
            assert event['observations'] == expected
        assert len(events) >= 4
    if method == 'clustering_sensitivity':
        assert [r['selection']['diagnostics']['representative_slots'] for r in stages] == [1, 1]


def test_duplicate_mass_depends_on_draw_time_probability():
    from budding_yeast_v2.utils.sampling.continual.selectors import training_rows
    rows, weights = training_rows([2, 3, 4, 4], [1, 1, 2, 4])
    np.testing.assert_array_equal(rows, [2, 3, 4])
    np.testing.assert_allclose(weights, [.75, .75, 4.5])


def test_lev_restart_preserves_author_step_across_an_odd_round(tmp_path):
    from types import SimpleNamespace
    from budding_yeast_v2.utils.sampling.contracts import PoolInputs
    from budding_yeast_v2.utils.sampling.continual.selectors import RoundSelector
    from budding_yeast_v2.utils.sampling.baseline.authors import leverage
    rng = np.random.default_rng(11)
    x = rng.normal(size=(25, 6))
    view = PoolInputs(np.arange(25), x[:, :4], x[:, 4:])
    context = SimpleNamespace(pool=view, device='cpu', seed=0)
    order = np.random.default_rng(5).permutation(len(x))
    expected, _ = leverage(((x-x.mean(0))/x.std(0))[order], 9, 5)
    first = RoundSelector('lev_input', 9, 5, tmp_path).choose(context, 3, 0)[0]
    rest = RoundSelector('lev_input', 9, 5, tmp_path).choose(context, 6, 3)[0]
    np.testing.assert_array_equal(first + rest, order[expected])


def test_checkpoint_window_when_global_best_is_early(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from budding_yeast_v2.utils.sampling.continual import runner
    monkeypatch.setattr(runner, 'atomic_checkpoint',
        lambda trainer, path, **_: path.write_text(str(trainer.current_epoch+1)))
    tracker = runner._ContinualMemberTracker(tmp_path/'global_best.ckpt', tmp_path/'last.ckpt', 'val')
    tracker.final_start = 2
    for epoch, loss in enumerate([1., 2., 3., 4.]):
        tracker.on_train_epoch_end(SimpleNamespace(current_epoch=epoch, max_epochs=4,
            callback_metrics={'val': loss}), None)
    assert (tmp_path/'global_best.ckpt').read_text() == '1'
    assert (tmp_path/'model.ckpt').read_text() == '3'
    assert (tmp_path/'last.ckpt').read_text() == '4'


def test_repeated_round_draws_preserve_slots_weights_and_steps(tmp_path, monkeypatch):
    import csv
    from budding_yeast_v2.utils.sampling.baseline import low_rank
    def concentrated(embedding, **kwargs):
        scores = np.zeros(len(embedding))
        scores[0] = 1.
        return scores, {}
    monkeypatch.setattr(low_rank, 'sensitivity_scores', concentrated)
    source, _ = make_pool(tmp_path/'pool', count=32)
    cfg = replace(config(), budgets=(4, 12), epochs=(1, 4), warmup=(0, 0), batch_size=4)
    root = prepare_protocol({'mutation': source, 'lhs': source}, tmp_path/'protocol', cfg)
    output = run_continual(root, 'mutation', 'low_rank', tmp_path/'runs', diagnostic_only=True,
        continual_config=dict(epochs=4, acquisition_epochs=2, acquisition_rounds=2))
    snapshot = json.loads((output/'data/dataset.json').read_text())
    with (output/'acquisitions.csv').open() as handle:
        repeated = [int(slot['source_row']) for slot in csv.DictReader(handle)]
    assert len(repeated) == 8 and len(set(repeated)) == 1
    with (output/'performance.csv').open() as handle:
        row = next(csv.DictReader(handle))
    assert [int(row[k]) for k in ('training_draw_slots', 'unique_training_inputs', 'optimizer_steps')] == [12, 5, 12]
    with np.load(root/'mutation_split.npz') as split:
        candidates = len(split['candidates']) - 4
    weight = dict(zip(snapshot['rows'], snapshot['weights']))[repeated[0]]
    assert weight == pytest.approx(5*8/(12*candidates))


def test_generated_round_resumes_partial_chunk_with_frozen_oed(tmp_path, monkeypatch):
    from budding_yeast_v2.utils.sampling.continual import generation
    from test_hggs_continuous import options
    source, _ = make_pool(tmp_path/'pool', count=40)
    cfg = replace(config(), budgets=(4, 8), epochs=(1, 4), warmup=(0, 0), batch_size=4)
    root = prepare_protocol({'mutation': source, 'lhs': source}, tmp_path/'protocol', cfg)
    run = dict(protocol=root, pool='lhs', method='oed_temporal', output=tmp_path/'runs',
               diagnostic_only=True, lhs_config=options(root, tmp_path, 'lhs')['lhs_config'],
               continual_config=dict(epochs=4, acquisition_epochs=2, acquisition_rounds=2, workers=1))
    acquire = generation._acquire
    def interrupt(target, domain, store, *args, **kwargs):
        assert store.count == 4
        acquire(5, domain, store, *args, **dict(kwargs, bank_size=6, query_batch_size=1))
        raise RuntimeError('interrupted after first committed row')
    with monkeypatch.context() as first:
        first.setattr(generation, '_acquire', interrupt)
        with pytest.raises(RuntimeError, match='after first committed row'):
            run_continual(**run)
    def small_acquire(*args, **kwargs):
        return acquire(*args, **dict(kwargs, bank_size=6, query_batch_size=1))
    monkeypatch.setattr(generation, '_acquire', small_acquire)
    output = run_continual(**run)
    report = json.loads((output/'completion.json').read_text())
    assert report['generation_costs']['finished_inputs'] - report['generation_costs']['failed_inputs'] == 4
    assert report['unique_training_inputs'] == 8 and report['optimizer_steps'] == 8
    events = [json.loads(line) for line in (output/'data/acquisition.jsonl').read_text().splitlines()]
    assert [e['observations'] for e in events if e['valid']] == [4, 4, 6, 6]


def test_round_ogas_uses_published_breeder_dimensions():
    from budding_yeast_v2.utils.sampling.continual.generation import FrozenPolicy
    from budding_yeast_v2.utils.sampling.contracts import PoolInputs
    initial = PoolInputs(np.arange(2), np.array([[1.], [2.]]), np.array([[0.], [1.]]))
    policy = FrozenPolicy('ogas_round', initial, np.ones((2, 1, 4)), 42, 'cpu', None, 16)
    config = policy.controller.config
    assert (config.width, config.updates, config.diffusion_steps, config.batch_size) == (1024, 100, 100, 128)


def test_hggs_rounds_resume_after_boundary_commit(tmp_path, monkeypatch):
    from budding_yeast_v2.utils.sampling.continual import generation
    from budding_yeast_v2.utils.sampling.continual.hggs import RoundGF
    source, _ = make_pool(tmp_path/'pool', count=60)
    cfg = replace(config(), budgets=(4, 14), epochs=(1, 12), warmup=(0, 0), batch_size=4)
    root = prepare_protocol({'mutation': source, 'lhs': source}, tmp_path/'protocol', cfg)
    options = dict(continual_config=dict(epochs=12, acquisition_epochs=10, workers=1),
                   diagnostic_only=True)
    choose = RoundGF.choose
    def interrupted(self, previous, target, predictor):
        choose(self, previous, target, predictor)
        raise RuntimeError('interrupt after GF commit')
    with monkeypatch.context() as first:
        first.setattr(RoundGF, 'choose', interrupted)
        with pytest.raises(RuntimeError, match='interrupt after GF commit'):
            run_continual(root, 'mutation', 'hggs_gf_mgs', tmp_path/'runs', **options)
    acquire = generation._acquire
    def small_queries(*args, **kwargs):
        return acquire(*args, **dict(kwargs, bank_size=12, query_batch_size=1))
    monkeypatch.setattr(generation, '_acquire', small_queries)
    output = run_continual(root, 'mutation', 'hggs_gf_mgs', tmp_path/'runs', **options)
    done = json.loads((output/'completion.json').read_text())
    diagnostic = [s['selection']['diagnostics'] for s in done['stage_records'][:-1]]
    assert [s['phase'] for s in diagnostic] == ['gf_boundary']*2 + ['gf_residual']*3 + ['mgs']*5
    assert done['optimizer_steps'] == 48 and done['unique_training_inputs'] == 14
    assert done['unique_labels_accessed'] == 4 + 10 + 5
    with (output/'acquisitions.csv').open() as handle:
        slots = list(csv.DictReader(handle))
    assert [row['source_kind'] for row in slots] == ['pool']*5 + ['generated']*5
    assert [row['phase'] for row in slots] == [stage['phase'] for stage in diagnostic]
    for row, stage in zip(slots[:5], diagnostic):
        assert int(row['source_row']) == stage['source_ids'][0]
    from budding_yeast_v2.data.dataset_archive import TrajectoryStore
    final = json.loads((output/'data/dataset.json').read_text())
    training = TrajectoryStore(final['source'])
    for row in slots[5:]:
        with np.load(output/row['source']) as block:
            actual = block['params'][int(row['source_row'])]
        np.testing.assert_array_equal(actual, training.read([int(row['training_row'])], ['params'])['params'][0])
    gf = json.loads((output/'data/hggs_round_gf.json').read_text())
    assert len(set(gf['source_rows'])) == 9
    assert gf['source_rows'][4:6] == gf['boundary_order'][:2]


def test_30k_cluster_representatives_use_final_budget(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from budding_yeast_v2.utils.sampling.continual import selectors
    # Scaled 5k -> 30k protocol. One fifth of 120 is 24; new slots/4 would give 25.
    ctx = SimpleNamespace(seed=42, pool=SimpleNamespace(ids=np.arange(200)))
    def fixed_clusters(_ctx, clusters):
        assert clusters == 24
        return np.full(200, 1/200), np.arange(clusters), {}
    monkeypatch.setattr(selectors, 'distribution', fixed_clusters)
    selector = selectors.RoundSelector('clustering_sensitivity', 100, 42, tmp_path, initial_budget=20)
    reps = []
    for used in range(0, 100, 10):
        chosen, factors, details = selector.choose(ctx, 10, used)
        assert len(chosen) == len(factors) == 10
        reps.extend(chosen[:details['representative_slots']])
    assert sorted(reps) == list(range(24))
