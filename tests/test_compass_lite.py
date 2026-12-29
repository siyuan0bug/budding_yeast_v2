"""R56: no real solver, no test data, no GPU."""
from collections import Counter
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from budding_yeast_v2.data.systems.budding.specification import BuddingSystem
from budding_yeast_v2.utils.sampling.ours.compass_lite import draw, GEN, validate
from budding_yeast_v2.utils.sampling.benchmark.protocol import prepare_protocol
from budding_yeast_v2.utils.sampling.continual import generation, run_continual, ContinualConfig
from test_sampling_benchmark import config, make_pool


def test_template_permutation_and_fallback():
    groups = [(90., 2, True)]*20 + [(90., 2, False)]*10 + [(150., 3, True)]*20
    edges = [(0,)]*30 + [(0, 1, 2)]*20
    kwargs = dict(groups=groups, edges=edges, prior=Counter({0:50,1:20,2:20}),
                  history=Counter({1:5}), count=30, seed=42)
    template = np.random.default_rng(42).choice(50, 30, replace=False)
    for perm in (False, True):
        idx, info = draw(**kwargs, scores=np.arange(50), permute=perm)
        assert len(set(idx)) == 30
        assert (info['changed_ranks'] > 0) == perm
        for a, b in zip(idx, template):
            assert groups[a] == groups[b]
            if not groups[b][-1]:
                assert a == b
    a, _ = draw(**kwargs, scores=np.ones(50), permute=False)
    b, _ = draw(**kwargs, scores=np.ones(50), permute=True)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('method', GEN)
def test_lite_generate_resume_and_reserve(tmp_path, monkeypatch, method):
    torch.set_num_threads(1)
    monkeypatch.setenv('SAMPLING_RESOURCE_DIR', str(tmp_path / 'locks'))
    monkeypatch.setenv('SAMPLING_IO_ADMISSION', 'warn')
    monkeypatch.setenv('SAMPLING_MEMORY_PRESSURE_POLICY', 'available')
    monkeypatch.setattr(generation, 'SIM_CHUNK_SIZE', 2)
    calls = []
    def fake(self, name, overrides, **kwargs):
        y = self.prepare_initial_conditions(overrides)[1]
        calls.append(name)
        trajectory = None if len(calls) == 1 else np.repeat(y[:, None], 500, axis=1)
        return None, trajectory, 'Inviable: G1 Arrest', 'Pattern_C: Exponential-Arrest (==0)'
    monkeypatch.setattr(BuddingSystem, 'simulate_mutant', fake)
    monkeypatch.setattr(generation, 'bounded_ordered_map', lambda executor, fn, items, **kw: map(fn, items))
    original = generation._commit
    def interrupt(directory, domain, store, policy):
        original(directory, domain, store, policy)
        if len(calls) == 2:
            raise InterruptedError('simulated crash')
    monkeypatch.setattr(generation, '_commit', interrupt)
    source, _ = make_pool(tmp_path/'pool', count=60)
    cfg = replace(config(), budgets=(4,8), epochs=(1,4), warmup=(0,0))
    root = prepare_protocol({'mutation':source,'lhs':source}, tmp_path/'protocol', cfg)
    schedule = dict(epochs=4, acquisition_epochs=2, acquisition_rounds=2, workers=1,
                    candidate_window='disjoint_shard', generation_mode='continuous')
    def run():
        return run_continual(root,'mutation',method,tmp_path/'runs',diagnostic_only=True,continual_config=schedule)
    with pytest.raises(InterruptedError, match='simulated crash'):
        run()
    monkeypatch.setattr(generation, '_commit', original)
    result = json.loads((run()/'completion.json').read_text())
    assert result['unique_training_inputs'] == result['unique_labels_accessed'] == 8
    assert result['generation_costs']['failed_inputs'] == 1
    assert len(set(calls)) == len(calls) == 5
    records = [s['selection']['diagnostics'] for s in result['stage_records'][:2]]
    assert [r['reserve_used'] for r in records] == [1,0]
    assert all(r['permuted'] == GEN[method] for r in records)
    assert all(r['feedback_source'] == 'current_labeled_loss' for r in records)
    expected = {'compass_r58_generate': 'itv', 'compass_r59_generate_tv_only': 'tv'}
    if method in expected:
        assert all(r['score_variant'] == expected[method] and r['tv_space'] == 'normalized'
                   and not r['interaction_permuted'] for r in records)
    else:
        assert all('score_variant' not in r for r in records)
    with pytest.raises(ValueError):
        validate(method, 'lhs', ContinualConfig(**schedule))


def test_weighted_draw_matches_scalar_gain_with_shared_edges():
    edges = [(0,1,2), (0,3,4), (0,1,2), (2,3,4), (1,2,3)]
    prior = Counter({0:8,1:9,2:7,3:3,4:4})
    history = Counter({0:3,2:2})
    scores = [1., 4., 3., 4., 2.]
    q = [.2, 1.6, 1., 1.6, .6]
    for seed in range(10):
        actual, _ = draw([(90.,3,True)] * 5, edges, np.array(scores), prior, history, 4, seed, False)
        rng = np.random.default_rng(seed)
        rng.choice(5,4,replace=False)
        mass, selected = Counter(), []
        for _ in range(4):
            gain = np.array([0. if i in selected else sum(
                prior[e] * np.log1p(q[i] / (1+history[e]+mass[e])) for e in row)
                for i,row in enumerate(edges)])
            index = rng.choice(5,p=gain/gain.sum())
            selected.append(index)
            for e in edges[index]:
                mass[e] += q[index]
        np.testing.assert_array_equal(actual, selected)
