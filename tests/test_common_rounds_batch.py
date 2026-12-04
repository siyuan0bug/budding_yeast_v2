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
