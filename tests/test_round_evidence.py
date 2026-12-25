"""CPU-only protocol and corruption fixtures. No training, simulation or real labels."""
import io
import json
from dataclasses import asdict

import numpy as np
import pytest

from budding_yeast_v2.scripts.launch import round_evidence as ev
from budding_yeast_v2.scripts.launch import common_rounds_30k as batch
from budding_yeast_v2.utils.sampling.continual import runner


def test_current_source_and_protocol_required(tmp_path, monkeypatch):
    root = tmp_path/'seed_42'
    root.mkdir()
    config = dict(seed=42, method='random', pool='lhs', workflow='continual_rounds_wsd_v2',
                  resolved=dict(total_optimizer_steps=47000, stage_steps_per_epoch=[235]*11,
                                ensemble_members=1, generation_mode=None),
                  diagnostic_only=False, protocol='fixture', training={'seed': 42}, sources={'a': 'hash'},
                  normalization='initial_train_frozen', lhs_config_sha256='hash',
                  continual=asdict(runner.ContinualConfig(**batch.SCHEDULE)))
    names = [f'{p}_{k}.npz' for p in ('lhs', 'mutation') for k in ('inputs', 'split')]
    protocol = dict(fingerprint='fixture', config=config['training'], artifacts=dict.fromkeys(names, 'hash'),
                    real_reference=dict(path='file', sha256='hash'))
    (root/'protocol.json').write_text(json.dumps(protocol))
    monkeypatch.setattr(runner, 'continual_sources', lambda: {'a': 'hash'})
    monkeypatch.setattr(ev, 'file_sha256', lambda path: 'hash')
    for change in ({}, {'sources': {}}, {'continual': {}}, {'lhs_config_sha256': 'old'}, {'method': 'breed'}):
        (root/'config.json').write_text(json.dumps(dict(config, **change)))
        if change:
            with pytest.raises(ValueError, match='Stale'):
                ev.check_identity(root, 'random', root, batch.SCHEDULE, None)
        else:
            ev.check_identity(root, 'random', root, batch.SCHEDULE, None)


def test_full_pool_shard_and_duplicates():
    order = np.arange(90000)
    rows = [dict(source_kind='pool', source='lhs', source_row=r, training_row=r)
            for i in range(10) for r in range(5000+8500*i, 7500+8500*i)]
    assert len(ev._pool_rows(rows, order)) == 30000
    rows[0], rows[2500] = rows[2500], rows[0]
    with pytest.raises(ValueError, match='shard'):
        ev._pool_rows(rows, order)
    rows[0] = rows[2500] = rows[1]
    with pytest.raises(ValueError, match='shard'):
        ev._pool_rows(rows, order)
    rows[2500] = dict(rows[1], source_row=13500, training_row=13500)
    with pytest.raises(ValueError, match='distinct'):
        ev._pool_rows(rows, order)


@pytest.mark.parametrize('method', ['breed', 'ogas_round'])
def test_quota_checked_by_round_even_if_total_matches(method):
    counts = ev.GUIDED[method].copy()
    report = dict(generation_costs=dict(guided_successes=sum(counts)), stage_records=[])
    for i, n in enumerate(counts):
        info = dict(guided_successes=n, feedback_batches=2350, feedback_draws=300800,
                    feedback_rows=450 if method == 'breed' else 6000, feedback_unique_rows=5000+2500*i,
                    feedback_loss='rel_l2_safe', feedback_source='training_batch_delta_loss' if method == 'breed' else 'training_batch_loss')
        if method == 'ogas_round':
            info.update(ddpm_updates=100, discriminator_updates=100,
                        update_batches=[(k*2350+99)//100 for k in range(1, 101)])
        report['stage_records'].append(dict(selection=dict(diagnostics=info)))
    ev._check_quotas(method, counts, report, 'rel_l2_safe')
    with pytest.raises(ValueError, match='feedback'):
        ev._check_quotas(method, counts, report, 'mse_only')
    counts[1], counts[2] = counts[2], counts[1]
    with pytest.raises(ValueError, match='quotas'):
        ev._check_quotas(method, counts, report, 'rel_l2_safe')


def test_solver_failures_retries_and_mismatched_ids():
    starts = [dict(event='start', proposal_id=i, overrides={'p': i}) for i in (1, 2)]
    records = starts + [dict(row, event='finish', status=status,
                             diagnostics=dict(attempts=[dict(success=False)] + [dict(success=True)]*i))
                        for i, (row, status) in enumerate(zip(starts, ['numerical_failure_or_timeout', 'success']))]
    chunk = dict(valid=1, attempts=2, guided_queries=1, reference_flags=[True, False],
                 guided_successes=1, prior_successes=0, prior_failures=1, guided_failures=0)
    totals = dict(solver_attempts=0)

    def read(events, seen):
        return ev._read_chunk(io.StringIO(''.join(json.dumps(r)+'\n' for r in events)), chunk, seen, totals, True)

    seen = set()
    assert read(records, seen) == [(2, {'p': 2}, False)]
    assert totals['solver_attempts'] == 3
    with pytest.raises(ValueError, match='Repeated'):
        read(records, seen)
    with pytest.raises(ValueError, match='Missing'):
        read(records[:-1], set())
    with pytest.raises(ValueError, match='mismatched'):
        read(records[:-1]+[dict(records[-1], proposal_id=8)], set())
    with pytest.raises(ValueError, match='branch'):
        chunk['guided_failures'] = 1
        read(records, set())


def test_actual_block_metadata_and_input_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, 'effective_signatures', lambda p, y: p)
    meta = dict(generation_proposal_index=2, breed_is_reference=False, breed_parent_row=0)
    np.savez(tmp_path/'block.npz', candidate_metadata_json=[json.dumps(meta)],
             overrides_json=['{"p":2}'], params=['abc'], y_init=[1])
    item = dict(source_kind='generated', source='data/block.npz', source_row=0, training_row=5000)

    def verify(flag=False, signature='xyz'):
        return ev._block(tmp_path, dict(rows=1, path='block.npz'), [(2, {'p': 2}, flag)],
                         iter([item]), 5000, 'breed', {signature})

    assert verify() == 1
    with pytest.raises(ValueError, match='branch'):
        verify(True)
    with pytest.raises(ValueError, match='Repeated'):
        verify(signature='abc')


def test_all_ten_rounds_reconcile_storage_and_queries(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from budding_yeast_v2.utils.sampling.continual.artifacts import write_acquisitions
    from budding_yeast_v2.utils.sampling.generation.async_queries import query_costs

    # Synthetic scalar inputs replace 141 parameters. Keep the real sizes, writers and quotas.
    monkeypatch.setattr(ev, 'effective_signatures', lambda p, y: p)
    data = tmp_path/'data'
    (data/'chunks').mkdir(parents=True)
    initial = list(range(5000))
    order = np.arange(90000)
    np.savez(tmp_path/'lhs_split.npz', initial=initial, candidates=order, random_order=order)
    np.savez(tmp_path/'lhs_inputs.npz', params=order, y_init=order)
    (data/'initial_dataset.json').write_text(json.dumps(dict(rows=initial, source_sha256='pool')))
    (data/'label_access.json').write_text(json.dumps(dict(pool_sha256='pool', revealed_ids=initial,
          unique_labels_accessed=5000, events=[dict(new_unique_labels=5000)])))
    stages, blocks, artifacts = [], [], {}
    with (data/'ode_attempts.jsonl').open('w') as log, (data/'acquisition.jsonl').open('w') as chunks:
        for i, quota in enumerate(ev.GUIDED['breed']):
            previous = 5000 + 2500*i
            info = dict(guided_successes=quota, feedback_batches=2350, feedback_draws=300800,
                        feedback_rows=450, feedback_unique_rows=previous, feedback_loss='rel_l2_safe', feedback_source='training_batch_delta_loss')
            stages.append(dict(stage=i, training_rows=previous, end_epoch=(i+1)*10, optimizer_steps_total=(i+1)*2350,
                               selection=dict(added=2500, unique_training_rows=previous+2500, diagnostics=info)))
            for start in range(0, 2500, 128):
                n = min(128, 2500-start)
                ids = range(previous+start, previous+start+n)
                flags = [j >= previous+quota for j in ids]
                keys = [dict(proposal_id=j, overrides={'x': j}) for j in ids]
                for key in keys:
                    print(json.dumps(dict(key, event='start')), file=log)
                for key in keys:
                    print(json.dumps(dict(key, event='finish', status='success',
                                          diagnostics=dict(attempts=[dict(success=True)]))), file=log)
                print(json.dumps(dict(attempts=n, valid=n, accepted_total=previous+start+n,
                                      reference_flags=flags, guided_queries=flags.count(False),
                                      guided_successes=flags.count(False), prior_successes=flags.count(True),
                                      guided_failures=0, prior_failures=0)), file=chunks)
                name = f'chunks/block_{len(blocks):06d}.npz'
                meta = [json.dumps(dict(generation_proposal_index=j, breed_is_reference=flag, breed_parent_row=0))
                        for j, flag in zip(ids, flags, strict=True)]
                np.savez(data/name, params=list(ids), y_init=list(ids), candidate_metadata_json=meta,
                         overrides_json=[json.dumps(key['overrides']) for key in keys])
                artifacts['data/'+name] = ev.file_sha256(data/name)
                blocks.append(dict(path=name, rows=n, sha256=artifacts['data/'+name]))
    stages.append(dict(stage=10, training_rows=30000, optimizer_steps_total=47000, selection=None))
    manifest = data/'training_source_10.json'
    manifest.write_text(json.dumps(dict(rows=30000, provenance=dict(
        initial_rows=initial, initial_source_sha256='pool', generated_chunks=blocks))))
    (data/'dataset.json').write_text(json.dumps(dict(rows=list(range(30000)), source_sha256=ev.file_sha256(manifest))))
    write_acquisitions(tmp_path/'acquisitions.csv', list(range(30000)), [1]*30000, stages, 'lhs',
                       SimpleNamespace(initial_rows=initial, chunks=blocks))
    costs = dict(query_costs(data/'ode_attempts.jsonl'), guided_successes=14875)
    report = dict(artifacts=artifacts, stage_records=stages, generation_costs=costs, unique_labels_accessed=30000,
                  unique_training_inputs=30000, accepted=30000, newly_accepted=25000, optimizer_steps=47000,
                  sources_unchanged=True, retrain_final=False)
    protocol = dict(pools=dict(lhs=dict(sha256='pool')), config=dict(loss='rel_l2_safe'))
    ev.check_evidence(tmp_path, 'breed', tmp_path, protocol, report)
    with pytest.raises(ValueError, match='budget'):
        ev.check_evidence(tmp_path, 'breed', tmp_path, protocol, dict(report, unique_labels_accessed=29999))
    costs['failed_inputs'] = 1
    with pytest.raises(ValueError, match='costs'):
        ev.check_evidence(tmp_path, 'breed', tmp_path, protocol, report)
