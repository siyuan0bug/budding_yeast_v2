"""The batch must distinguish a completed training job from a complete delivery."""
import json

import numpy as np
import pytest

from budding_yeast_v2.scripts.launch import common_rounds_30k as batch


@pytest.mark.parametrize("compact", [True, False])
def test_missing_single_real_plot_fails_completed_run(tmp_path, monkeypatch, compact):
    monkeypatch.setattr(batch, 'SHARED', tmp_path/'protocols')
    protocol = batch.SHARED/'seed_42/protocol.json'
    protocol.parent.mkdir(parents=True)
    reference = tmp_path/'real_reference.npz'
    np.savez(reference, mutant_names=[str(i) for i in range(126)])
    protocol.write_text(json.dumps(dict(fingerprint='test', real_reference=dict(path=str(reference)))))
    run = tmp_path/'fno/mutation/random_continual_rounds/profile/seed_42'
    for rel in (batch.expected_files('random') if compact else batch.legacy_files('random')):
        path = run/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture')
    (run/'config.json').write_text(json.dumps(dict(pool='mutation', method='random', seed=42, protocol='test')))
    (run/('completion.json' if compact else '_state/completion.json')).write_text(json.dumps(dict(
        status='complete', stage_budgets=list(range(5000,30001,2500)), stage_epochs=[10]*10+[100],
        optimizer_steps=47000, adam_step=47000, final_best_epoch=150, training_draw_slots=30000,
        normalization='initial_train_frozen', main_model_resets=0, ensemble_members=1,
        generation_costs=None, artifacts={})))
    (run/'train.log').write_text('[Epoch 200/200] member=0 steps=47000 [ACQUIRE] [CHECKPOINT] [COMPLETE]')
    (run/'performance.csv').write_text('domain\nlhs_test\nmutation_test\nreal_mutants\n')
    if compact:
        with (run/'acquisitions.csv').open('w') as handle:
            handle.write('slot,round,end_epoch,optimizer_steps\n')
            for i in range(25000):
                r = i//2500 + 1
                handle.write(f'{5001+i},{r},{r*10},{r*2350}\n')
    (run/('history.csv' if compact else 'stream/history.csv')).write_text(
        'epoch,optimizer_steps,train_loss,val_loss_synth,test_loss_real,test_loss_synth,test_real_bvrmse,test_real_safe_rel_l2,lr\n'
        + ''.join(f'{e},{235*e},1,1,1,1,1,1,1\n' for e in range(1,201)))
    (run/'eval/per_synth_test_metrics.csv').write_text('id\n'+''.join(f'{i}\n' for i in range(5000)))
    (run/'eval/per_mutant_metrics.csv').write_text('mutant_name\n'+''.join(f'{i}\n' for i in range(126)))
    images = run/'eval/real_mutants'
    images.mkdir()
    for i in range(125):
        (images/f'{i}.png').write_bytes(b'fixture')
    with pytest.raises(ValueError, match='Missing mutant plot'):
        batch.verify_result(run, 'random')
    (images/'125.png').write_bytes(b'fixture')
    batch.verify_result(run, 'random')
    if compact:
        (run/'config.json').write_text(json.dumps(dict(
            pool='mutation', method='random', seed=42, protocol='test',
            continual=dict(candidate_window='disjoint_shard', generation_mode='continuous'),
        )))
        bad_report = json.loads((run/'completion.json').read_text())
        bad_report['unique_labels_accessed'] = 30001
        (run/'completion.json').write_text(json.dumps(bad_report))
        with pytest.raises(ValueError, match='30k ODE/label budget'):
            batch.verify_result(run, 'random')
        bad_report['unique_labels_accessed'] = 30000
        (run/'completion.json').write_text(json.dumps(bad_report))
        batch.verify_result(run, 'random')


def test_verify_result_supports_natural_epoch_step_schedule(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, 'SHARED', tmp_path/'protocols')
    protocol = batch.SHARED/'seed_42/protocol.json'
    protocol.parent.mkdir(parents=True)
    reference = tmp_path/'real_reference.npz'
    np.savez(reference, mutant_names=[str(i) for i in range(126)])
    protocol.write_text(json.dumps(dict(fingerprint='test', real_reference=dict(path=str(reference)))))
    run = tmp_path/'fno/mutation/random_continual_rounds/profile/seed_42'
    for rel in batch.expected_files('random'):
        path = run/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture')
    cfg = dict(
        pool='mutation', method='random', seed=42, protocol='test',
        training=dict(batch_size=128),
        continual=dict(step_mode='natural', candidate_window='disjoint_shard', generation_mode='continuous'),
    )
    (run/'config.json').write_text(json.dumps(cfg))
    stage_budgets = list(range(5000, 30001, 2500))
    stage_epochs = [10]*10 + [100]
    epoch_cum, round_cum, total_steps = batch._expected_step_trajectory(
        cfg, dict(stage_budgets=stage_budgets, stage_epochs=stage_epochs, step_mode='natural')
    )
    assert total_steps == 36250
    assert round_cum[1] == 400 and round_cum[10] == 12750
    (run/'completion.json').write_text(json.dumps(dict(
        status='complete', stage_budgets=stage_budgets, stage_epochs=stage_epochs,
        step_mode='natural', steps_per_epoch=None,
        optimizer_steps=total_steps, adam_step=total_steps, final_best_epoch=150, training_draw_slots=30000,
        unique_labels_accessed=30000, normalization='initial_train_frozen', main_model_resets=0,
        ensemble_members=1, generation_costs=None, artifacts={})))
    (run/'train.log').write_text(f'[Epoch 200/200] member=0 steps={total_steps} [ACQUIRE] [CHECKPOINT] [COMPLETE]')
    (run/'performance.csv').write_text('domain\nlhs_test\nmutation_test\nreal_mutants\n')
    with (run/'acquisitions.csv').open('w') as handle:
        handle.write('slot,round,end_epoch,optimizer_steps\n')
        for i in range(25000):
            r = i//2500 + 1
            handle.write(f'{5001+i},{r},{r*10},{round_cum[r]}\n')
    (run/'history.csv').write_text(
        'epoch,optimizer_steps,train_loss,val_loss_synth,test_loss_real,test_loss_synth,test_real_bvrmse,test_real_safe_rel_l2,lr\n'
        + ''.join(f'{e},{s},1,1,1,1,1,1,1\n' for e, s in epoch_cum))
    (run/'eval/per_synth_test_metrics.csv').write_text('id\n'+''.join(f'{i}\n' for i in range(5000)))
    (run/'eval/per_mutant_metrics.csv').write_text('mutant_name\n'+''.join(f'{i}\n' for i in range(126)))
    images = run/'eval/real_mutants'
    images.mkdir()
    for i in range(126):
        (images/f'{i}.png').write_bytes(b'fixture')
    batch.verify_result(run, 'random')
    # Reject mismatched fixed-step history under natural mode
    (run/'history.csv').write_text(
        'epoch,optimizer_steps,train_loss,val_loss_synth,test_loss_real,test_loss_synth,test_real_bvrmse,test_real_safe_rel_l2,lr\n'
        + ''.join(f'{e},{235*e},1,1,1,1,1,1,1\n' for e in range(1, 201)))
    with pytest.raises(ValueError, match='Incomplete primary epoch history'):
        batch.verify_result(run, 'random')


def test_hggs_full_accounting_and_quota(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    gf = dict(distance_mode='zscore', budgets=[2000, 2600, 3200, 3800, 4400, 5000],
              coarse_source_ids=list(range(10000)), selected_ids=list(range(5000)),
              boundary_ids=list(range(2000)), pilot_optimizer_steps=14100)
    (data / 'hggs_full_gf.json').write_text(json.dumps(gf))
    ledger = data / 'label_access.json'
    ledger.write_text(json.dumps(dict(revealed_ids=gf['coarse_source_ids'])))
    report = dict(generation_mode='continuous', optimizer_steps=47000, steps_per_epoch=235,
                  gf_count=5000, coarse_labels=10000, unique_labels_accessed=35000,
                  unique_training_inputs=30000, gf_optimizer_steps=14100, newly_accepted=25000,
                  mgs_cycles=10, stage_records=[
                      dict(selection=dict(diagnostics=dict(phase='mgs', crossover_count=1500, mutation_count=1000)))
                      for _ in range(10)] + [dict(selection=None)])

    def check(**updates):
        batch._verify_full_hggs(tmp_path, 'hggs_full_z', dict(pool='lhs'), dict(report, **updates))

    check()
    for wrong_count in (30000, 45000):
        with pytest.raises(ValueError, match='query accounting'):
            check(unique_labels_accessed=wrong_count)
    details = report['stage_records'][9]['selection']['diagnostics']
    details.update(crossover_count=900, mutation_count=600)
    with pytest.raises(ValueError, match='A/D quota'):
        check()
    details.update(crossover_count=1500, mutation_count=1000)
    ledger.write_text(json.dumps(dict(revealed_ids=list(range(1, 10001)))))
    with pytest.raises(ValueError, match='query accounting'):
        check()


def test_lhs_queue_matches_protocol_and_routes(tmp_path, monkeypatch, capsys):
    import sys
    from budding_yeast_v2.scripts.launch import run_common_rounds_gpu03 as queue

    monkeypatch.setattr(queue, 'QUEUE_DIR', tmp_path)
    monkeypatch.setattr(queue, 'PROTOCOL_ROOT', tmp_path)
    (tmp_path/'schedule.json').write_text(json.dumps(queue.SCHEDULE))
    for seed in queue.SEEDS:
        path = tmp_path/f'seed_{seed}'/'protocol.json'
        path.parent.mkdir()
        path.write_text(json.dumps(dict(fingerprint=str(seed), config=dict(
            budgets=[5000, 30000], seed=seed, batch_size=128, loss='rel_l2_safe'))))
    monkeypatch.setattr(sys, 'argv', ['queue', '--dry-run'])
    queue.main()
    tasks = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert len(tasks) == len({row['output'] for row in tasks}) == 30
    assert {r['pool'] for r in tasks} == {'lhs'}
    assert {r['method'] for r in tasks if r['acquisition'] == 'pool'} == {
        'random', 'topk', 'power', 'lcmd_ll', 'lev_ll', 'ntk_minvar_ll'}
    assert {r['method'] for r in tasks if r['acquisition'] == 'generated'} == queue.ODE_METHODS == {
        'breed', 'ogas_round', 'random_generate', 'hggs_full_z'}
    for row in tasks:
        assert row['unique_labels'] == (35000 if row['method'] == 'hggs_full_z' else 30000)
        assert row['main_updates'] == 47000
        assert '--lhs-config' in row['command']
    assert queue.SCHEDULE['test_scope'] == 'both'
    assert queue.SCHEDULE['generation_mode'] == 'continuous'
    assert queue.SCHEDULE['candidate_window'] == 'disjoint_shard'


def test_minvar_has_extra_vram_and_no_queue_colocation():
    from budding_yeast_v2.scripts.launch.run_common_rounds_gpu03 import eligible_gpus
    running = [dict(gpu=1, task=dict(method='power')), dict(gpu=0, task=dict(method='ntk_minvar_ll'))]
    free = {0: 30000, 1: 30000, 2: 12000, 3: 30000}
    assert eligible_gpus('ntk_minvar_ll', (0, 1, 2, 3), running, free) == [3]
    assert eligible_gpus('breed', (0, 1, 2), running, free) == [2, 1]


def test_progress_reports_write_normalized_fields_for_each_domain(tmp_path):
    import csv
    from budding_yeast_v2.utils.evaluation.metrics import summarize
    from budding_yeast_v2.utils.sampling.benchmark.reports import write_performance_csv

    y = np.arange(3 * 16 * 4, dtype=np.float32).reshape(3, 16, 4)
    values = {'lhs_test': summarize(y+1, y), 'real_mutants': summarize(y+2, y)}
    path = tmp_path/'performance.csv'
    write_performance_csv(path, [dict(round=0, training_rows=30000, metrics=values,
                                     training_draw_slots=30000, unique_training_inputs=30000, optimizer_steps=47000)])
    batch.verify_performance(path, values)
    with path.open() as f:
        first, second = csv.DictReader(f)
    assert first['optimizer_steps'] == '47000'
    for name in ('NMSE', 'NRMSE', 'NMAE', 'NMaxE', 'valid_channel_r2', 'mean_sample_nrmse',
                 'median_sample_nrmse', 'p90_sample_nrmse', 'p95_sample_nrmse',
                 'worst_10pct_mean_nrmse', 'max_sample_nrmse', 'std_sample_nrmse'):
        assert float(first[name]) == values['lhs_test'][name.lower()]
        assert float(second[name]) == values['real_mutants'][name.lower()]
    values['real_mutants']['nrmse'] = 999
    with pytest.raises(ValueError, match='real_mutants NRMSE'):
        batch.verify_performance(path, values)


def test_missing_legacy_metrics_stay_blank(tmp_path):
    import csv
    from budding_yeast_v2.utils.sampling.benchmark.reports import write_performance_csv

    path = tmp_path/'performance.csv'
    metrics = {'lhs_test': dict(all_variables={'MAE': 1., 'MSE': 2., 'Relative L2': .2, 'Correlation': .5})}
    write_performance_csv(path, [dict(round=0, training_rows=30000, metrics=metrics)])
    with path.open() as f:
        row = next(csv.DictReader(f))
    assert row['NMSE'] == row['NMaxE'] == row['worst_10pct_mean_nrmse'] == ''
    assert 'optimizer_steps' not in row


def test_batch_limits_and_ode_bypass():
    from budding_yeast_v2.scripts.launch import run_common_rounds_gpu03 as q
    pending = [dict(method='breed'), dict(method='random')]
    running = [dict(gpu=i % 4, task=dict(method='hggs_full_z')) for i in range(5)]
    free = dict.fromkeys(q.GPUS, 40000)
    assert q.choose_job(pending, q.GPUS, running[:4], free) == (pending[0], 0)
    assert q.choose_job(pending, q.GPUS, running, free) == (pending[1], 1)
    running.extend(dict(gpu=i % 4, task=pending[1]) for i in range(5, 12))
    assert q.choose_job(pending, q.GPUS, running[:-1], free) == (pending[1], 3)
    assert q.choose_job(pending, q.GPUS, running, free) is None
    assert q.eligible_gpus('power', q.GPUS, running, free) == []
    env = q.make_env(1)
    assert q.GPUS == (0, 1, 2, 3) and q.STAGGER_SECONDS == 25
    assert env['CUDA_VISIBLE_DEVICES'] == '1' and env['SAMPLING_MIN_AVAILABLE_GIB'] == '100'
    assert env['SAMPLING_SCORING_CONCURRENCY'] == '3' and env['SAMPLING_MAX_TOTAL_JOBS'] == '12'
    for key in ('SAMPLING_IO_CONCURRENCY', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert env[key] == '2'


@pytest.mark.parametrize('resource', ['ram', 'disk', 'load', 'missing', 'gpu', 'ok'])
def test_batch_admission(monkeypatch, resource):
    from types import SimpleNamespace
    from budding_yeast_v2.scripts.launch import run_common_rounds_gpu03 as q
    def memory():
        if resource == 'missing':
            raise OSError('memory probe failed')
        return (0, (99 if resource == 'ram' else 100)*2**30)
    monkeypatch.setattr(q, 'memory_status', memory)
    monkeypatch.setattr(q.shutil, 'disk_usage', lambda path: SimpleNamespace(
        free=(19 if resource == 'disk' else 20)*2**30))
    monkeypatch.setattr(q.os, 'getloadavg', lambda: (15 if resource == 'load' else 14, 0, 0))
    monkeypatch.setattr(q.os, 'sched_getaffinity', lambda pid: range(4))
    def gpu():
        if resource == 'gpu':
            raise q.subprocess.TimeoutExpired('probe', 15)
        return {1: 30000}
    monkeypatch.setattr(q, 'gpu_free_mib', gpu)
    task = dict(method='power')
    job, reason = q.admission([task], (1,), [])
    if resource == 'ok':
        assert job == (task, 1) and not reason
    else:
        assert job is None and reason


def test_queue_tracks_child_and_stops_dispatch_on_guard_abort(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from budding_yeast_v2.scripts.launch import run_common_rounds_gpu03 as q
    calls = []
    child = SimpleNamespace(pid=99999999, returncode=-15, wait=lambda timeout: -15)
    guard = SimpleNamespace(aborted=False, reason='test RAM floor')
    @contextmanager
    def track(proc):
        assert proc is child
        calls.append('registered')
        guard.aborted = True
        yield
        calls.append('released')
    guard.track = track
    monkeypatch.setattr(q, 'QUEUE_DIR', tmp_path)
    monkeypatch.setattr(q, 'OUTPUT', tmp_path/'outputs')
    monkeypatch.setattr(q, 'is_completed', lambda *args: False)
    monkeypatch.setattr(q.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(q.time, 'sleep', lambda *args: None)
    monkeypatch.setattr(q, 'host_blockers', lambda: [])
    monkeypatch.setattr(q, 'gpu_free_mib', lambda: {1: 40000})
    monkeypatch.setattr(q.subprocess, 'Popen', lambda *args, **kwargs: child)
    with (tmp_path/'lock').open('a') as lock, pytest.raises(SystemExit) as error:
        q.run_queue(('lhs',), (1,), guard, lock)
    assert error.value.code == 1 and calls == ['registered', 'released']
    status = json.loads((tmp_path/'queue_status.json').read_text())
    assert status['tasks'][0]['status'] == 'interrupted'
    assert status['counts']['pending'] == 29


def test_public_summary_requires_same_three_cohorts_and_scores(tmp_path):
    from budding_yeast_v2.utils.evaluation.metrics import summarize
    from budding_yeast_v2.utils.evaluation.reporting import save_global_metrics

    target = np.arange(3 * 16 * 4, dtype=np.float32).reshape(3, 16, 4)
    domains = ('lhs_test', 'mutation_test', 'real_mutants')
    metrics = {name: dict(summarize(target+i, target), count=126 if i == 3 else 5000)
               for i, name in enumerate(domains, 1)}
    data = save_global_metrics(tmp_path/'eval', metrics, pool_name='lhs', round_index=0, training_rows=30000)
    batch.verify_public_tests(tmp_path, metrics)
    with pytest.raises(ValueError, match='Missing public'):
        batch.verify_public_tests(tmp_path, {k: metrics[k] for k in domains[::2]})
    cross = data['cross_pool_test']
    for wrong in ({'source': 'lhs'}, {'count': 4999}, {'trajectory_metrics': {}}):
        data['cross_pool_test'] = dict(cross, **wrong)
        (tmp_path/'eval/global_metrics_denorm.json').write_text(json.dumps(data))
        with pytest.raises(ValueError, match='mutation_test'):
            batch.verify_public_tests(tmp_path, metrics)


def test_queue_live_limits_and_gpu_contention(tmp_path, monkeypatch):
    from budding_yeast_v2.scripts.launch import run_common_rounds_gpu03 as q
    monkeypatch.setattr(q, 'QUEUE_DIR', tmp_path)
    free = q.DeviceMemory()
    free.update({0: 42000, 1: 45000})
    free.utilization = {0: 20, 1: 99}
    task = dict(method='random')
    running = [dict(gpu=0, task=task)]
    monkeypatch.setattr(q, 'host_blockers', lambda: [])
    monkeypatch.setattr(q, 'gpu_free_mib', lambda: free)
    cfg = tmp_path/'runtime.json'
    for data, expected in [({}, 0), ({'total': 1}, None), ({'per_gpu': {'0': 0}}, 1),
                           ({'per_gpu': {'4': 1}}, None), ({'total': 13}, None),
                           ({'ode': 0}, 0)]:
        cfg.write_text(json.dumps(data))
        job, reason = q.admission([task], (0, 1), running)
        assert job == (None if expected is None else (task, expected))
        assert q.make_env(0)['SAMPLING_MAX_TOTAL_JOBS'] == '12'
    assert q.admission([dict(method='breed')], (0,), running)[0] is None
    cfg.write_text('{')
    assert q.admission([task], (0, 1), running)[0] is None


def test_queue_skips_locked_output_then_validates(tmp_path, monkeypatch):
    import fcntl
    from types import SimpleNamespace
    from budding_yeast_v2.scripts.launch import run_common_rounds_gpu03 as q
    monkeypatch.setattr(q, 'QUEUE_DIR', tmp_path)
    monkeypatch.setattr(q, 'OUTPUT', tmp_path/'outputs')
    monkeypatch.setattr(q, 'SEEDS', (42,))
    monkeypatch.setattr(q, 'METHODS', (('continual', 'random'),))
    monkeypatch.setattr(q.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(q.subprocess, 'Popen', lambda *a, **kw: pytest.fail('duplicate launch'))
    d = q.task_output_dir('lhs', 42, 'continual', 'random')
    d.mkdir(parents=True)
    checked = []
    monkeypatch.setattr(q, 'verify_result', lambda *args: checked.append(args))
    with (d/'.run.lock').open('a') as owner, (tmp_path/'batch.lock').open('a') as lock:
        fcntl.flock(owner, fcntl.LOCK_EX)
        assert q.busy(d)
        def tick(seconds):
            if q.busy(d):
                (d/'completion.json').write_text(json.dumps({'stream_metrics': {
                    k: {'nrmse': 0.5} for k in ('lhs_test', 'real_mutants', 'mutation_test')}}))
                fcntl.flock(owner, fcntl.LOCK_UN)
        monkeypatch.setattr(q.time, 'sleep', tick)
        q.run_queue(('lhs',), (0,), SimpleNamespace(aborted=False), lock)
    assert checked == [(d, 'random')]
    assert 'skipped_done' in (tmp_path/'results.csv').read_text()


def test_queue_observes_attached_task_without_starting_duplicate(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from types import SimpleNamespace
    from budding_yeast_v2.scripts.launch import run_common_rounds_gpu03 as q
    monkeypatch.setattr(q, 'QUEUE_DIR', tmp_path)
    monkeypatch.setattr(q, 'OUTPUT', tmp_path/'outputs')
    monkeypatch.setattr(q, 'SEEDS', (42,))
    monkeypatch.setattr(q, 'METHODS', (('continual', 'random'),))
    monkeypatch.setattr(q.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(q.subprocess, 'Popen', lambda *a, **kw: pytest.fail('duplicate launch'))
    d = q.task_output_dir('lhs', 42, 'continual', 'random')
    d.mkdir(parents=True)
    (d/'train.log').write_text('Loading dataset: test\n[Epoch 010/010] loss\n')
    checked = []
    def finish():
        state = json.loads((tmp_path/'queue_status.json').read_text())
        assert state['counts']['running'] == 1
        assert state['tasks'][0]['phase'] == 'training'
        (d/'completion.json').write_text(json.dumps({'stream_metrics': {
            k: {'nrmse': 0.6} for k in ('lhs_test', 'real_mutants', 'mutation_test')}}))
        return 0
    monkeypatch.setattr(q, 'verify_result', lambda *args: checked.append(args))
    attached = {'lhs_s42_continual_random': dict(attached=True, gpu=0, started='test',
                proc=SimpleNamespace(pid=997711, poll=finish), t0=q.time.monotonic(),
                tracking=ExitStack(), log_fh=ExitStack())}
    with (tmp_path/'lock').open('a') as lock:
        q.run_queue(('lhs',), (0,), SimpleNamespace(aborted=False), lock, attached=attached)
    assert checked == [(d, 'random')]
    assert 'done,0,0.6,0.6,0.6' in (tmp_path/'results.csv').read_text()


def test_ownership_race_does_not_hide_real_errors(tmp_path, monkeypatch):
    from budding_yeast_v2.scripts.launch import run_common_rounds_gpu03 as q
    monkeypatch.setattr(q, 'OUTPUT', tmp_path)
    task = dict(pool='lhs', seed=42, kind='continual', method='random')
    log = tmp_path/'task.log'
    line = f"RuntimeError: Another process owns {q.task_dir(task)}\n"
    log.write_text(line)
    with log.open('a') as stream:
        job = dict(task=task, log_fh=stream, log_offset=stream.tell())
        stream.write("ValueError: different error\n")
    assert not q.ownership_conflict(job)
    with log.open('a') as stream:
        job.update(log_fh=stream, log_offset=stream.tell())
        stream.write(line)
    assert q.ownership_conflict(job)
