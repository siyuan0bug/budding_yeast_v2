"""No training or ODE calls. Exercise true GF, author strata, and MGS transactions."""
from contextlib import nullcontext
from dataclasses import dataclass, replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from budding_yeast_v2.data.dataset_archive import TrajectoryStore, atomic_json
from budding_yeast_v2.data.normalization import NormalizationStats
from budding_yeast_v2.utils.sampling.baseline.hggs_full import (
    GeneticMGS, boundary_scores, gf_plan, residual_norms,
)
from budding_yeast_v2.utils.sampling.continual import CONTINUAL_METHODS, continual_schedule
from budding_yeast_v2.utils.sampling.continual import generation as gen, hggs_full as full
from budding_yeast_v2.utils.sampling.query import LabelOracle
from test_sampling_benchmark import make_pool, config


def test_full_schedule_is_separate():
    assert {'hggs_full_z', 'hggs_full', 'hggs_gf_mgs', 'hggs_mgs'} <= set(CONTINUAL_METHODS)
    coarse, gf = gf_plan(5000)
    assert coarse == 10000 and gf == (2000, 2600, 3200, 3800, 4400, 5000)
    _, budgets, epochs = continual_schedule(gf[-1], 30000, 200, 100, 10)
    assert budgets == tuple(range(5000, 30001, 2500))
    assert epochs == (10,) * 10 + (100,)
    assert coarse + budgets[-1] - budgets[0] == 35000


def test_boundary_matches_author_sum_and_uses_full_response():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(20, 3))
    y = rng.normal(size=(20, 4, 9))
    scores = boundary_scores(x, y, SimpleNamespace(targets=torch.as_tensor), 7)
    expected = []
    for i in range(len(x)):
        d = np.linalg.norm(x[i] - x, axis=1)
        expected.append(sum(np.linalg.norm(y[i] - y[j]) / d[j] for j in np.argsort(d)[1:6]))
    np.testing.assert_allclose(scores, expected, rtol=1.e-12)


@pytest.mark.parametrize('mode', ['raw', 'zscore'])
def test_gf_reveals_entire_coarse_set_and_recovers(tmp_path, monkeypatch, mode):
    monkeypatch.setenv('SAMPLING_RESOURCE_DIR', str(tmp_path / 'locks'))
    (tmp_path / '_state').mkdir()
    path, data = make_pool(tmp_path / 'pool', count=48)
    source = TrajectoryStore(path)
    cfg = replace(config(), budgets=(10, 40))
    initial = np.arange(10)
    reference = NormalizationStats.fit(data['params'][initial], data['data'][initial])
    def cohorts():
        return SimpleNamespace(initial_rows=initial, pool_anchor_rows=np.arange(10, 44),
                               source=source, forbidden=set(), validation=[])
    oracle = LabelOracle(source, np.arange(44), tmp_path / 'labels.json', track='B')
    oracle.reveal(initial)

    class Dummy(torch.nn.Module):
        device = torch.device('cpu')

        def forward(self, x, p):
            return torch.zeros_like(x[:, :, 0])

    def pilot(cfg, idx, training, validation, output, seed, **kwargs):
        model = Dummy()
        callback, = kwargs['after_epoch_callbacks']
        provider = callback.provider
        assert callback.budgets == (4, 5, 6, 7, 8, 10)
        assert len(oracle.revealed) == 20
        records = []
        for stage, count in enumerate(callback.budgets):
            if stage:
                previous = set(provider.rows)
                provider.acquire(count, model, reference)
                assert previous < set(provider.rows)
            assert len(provider.training(count).inputs.ids) == count
            records.append(dict(optimizer_steps_total=stage + 1))
        atomic_json(callback.directory / 'stages.json', dict(
            complete=True, provider=provider.state(), records=records))
        return model, None, []

    monkeypatch.setattr(full, 'fit_round', pilot)
    first = cohorts()
    result = full.prepare_gf(tmp_path, cfg, first, data, oracle, reference, 'cpu', 1, 40, distance_mode=mode)
    assert result['distance_mode'] == mode
    with pytest.raises(ValueError, match='ledger changed'):
        full.prepare_gf(tmp_path, cfg, cohorts(), data, oracle, reference, 'cpu', 1, 40,
                        distance_mode='raw' if mode == 'zscore' else 'zscore')
    assert sum(key.startswith('f32:') for key in first.forbidden) == 20
    assert len(first.forbidden) == 40 and len(first.initial_rows) == 10
    assert set(result['coarse_source_ids']) == oracle.revealed
    assert set(initial) <= oracle.revealed and max(oracle.revealed) < 44
    monkeypatch.setattr(full, 'fit_round', lambda *a, **kw: pytest.fail('repeated pilot'))
    restored = cohorts()
    full.prepare_gf(tmp_path, cfg, restored, data, oracle, reference, 'cpu', 1, 40, distance_mode=mode)
    np.testing.assert_array_equal(first.initial_rows, restored.initial_rows)


def test_author_gmm_and_rank_fallback_and_parent_boxes():
    g = GeneticMGS(6)
    x = np.arange(90).reshape(30, 3)
    g.refresh(x, np.repeat([1., 10., 100.], 10))
    assert g.stratification == 'gmm'
    np.testing.assert_array_equal(g.high, np.arange(20, 30))
    np.testing.assert_array_equal(g.middle, np.arange(10, 20))
    for stage in ('A', 'D'):
        points, parents = g.draw(100, stage)
        assert (parents[:, 0] != parents[:, 1]).all()
        assert set(parents[:, 0]) <= set(g.high)
        assert set(parents[:, 1]) <= set(g.high if stage == 'A' else g.middle)
        assert (points >= x[parents].min(1)).all() and (points <= x[parents].max(1)).all()
    g.refresh(x, np.zeros(30))
    assert g.stratification == 'rank_10_80_10'
    assert (len(g.high), len(g.middle)) == (3, 24)


@dataclass
class Candidate:
    metadata: dict
    overrides: tuple = ()


class Domain:
    next_index = 0

    def encode(self, raw, rng):
        return raw

    def make_candidates(self, u, **kwargs):
        ids = list(range(self.next_index, self.next_index + len(u)))
        self.next_index += len(u)
        return [Candidate(dict(generation_proposal_index=i)) for i in ids], ids, u

    def consume(self, sig):
        pass


def test_mgs_failed_calls_refill_same_stage_and_preserve_checkpoint(tmp_path, monkeypatch):
    (tmp_path / '_state').mkdir()
    domain = Domain()
    policy = full.FullMGSPolicy(42, domain)
    view = SimpleNamespace(ids=np.arange(30), params=np.arange(90).reshape(30, 3))
    predictor = SimpleNamespace(normalization=SimpleNamespace(targets=torch.as_tensor),
                                batches=lambda _: [(0, torch.zeros(30, 1, 1))])
    truth = np.arange(30).reshape(30, 1, 1)
    np.testing.assert_array_equal(residual_norms(predictor, view, lambda s: truth[s]), 2 * np.arange(30))
    policy.refresh(view, truth, predictor, 2530)
    store = SimpleNamespace(count=30)
    store.append = lambda results: setattr(store, 'count', store.count + len(results))
    failures = set()

    def queries(executor, fn, chosen, **kwargs):
        for row in chosen:
            stage = row.metadata['hggs_stage']
            status = 'success' if stage in failures else 'failed'
            failures.add(stage)
            yield SimpleNamespace(candidate=row, status=status, diagnostics={})

    monkeypatch.setattr(gen, 'bounded_ordered_map', queries)
    for key in ('resource_slot', 'log_stage'):
        monkeypatch.setattr(gen, key, lambda *a, **kw: nullcontext())
    monkeypatch.setattr(gen, 'log_event', lambda *a, **kw: None)

    def stop(*args):
        raise InterruptedError

    monkeypatch.setattr(gen, '_commit', stop)
    with pytest.raises(InterruptedError):
        gen._acquire_continuous(2530, domain, store, policy, None, tmp_path, sim_chunk_size=128)
    recovered = full.FullMGSPolicy(0, domain)
    recovered.load_state_dict(policy.state_dict())
    monkeypatch.setattr(gen, '_commit', lambda *args: None)
    gen._acquire_continuous(2530, domain, store, recovered, None, tmp_path, sim_chunk_size=111)
    assert store.count == 2530 and recovered.accepted == {'A': 1500, 'D': 1000}
    assert recovered.proposals_this_round == 2502 and recovered.controller.cycles == 1
    assert json.loads((tmp_path / '_state/acquisition.jsonl').read_text().splitlines()[-1])[
        'accepted_by_stage'] == recovered.accepted


def test_full_z_scales_neighbor_search_and_denominator_without_mutation():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(38, 4)) * [1.e5, 0., .001, 4.]
    original = x.copy()
    y = rng.normal(size=(38, 2, 8))
    norm = SimpleNamespace(targets=torch.as_tensor)
    z = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1.)
    expected = boundary_scores(z, y, norm, 6)
    actual = boundary_scores(x, y, norm, 4, distance_mode='zscore')
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(x, original)
    assert not np.allclose(actual, boundary_scores(x, y, norm, 4))


@pytest.mark.parametrize('pool', ['mutation', 'lhs'])
def test_source_only_keeps_other_holdouts_forbidden(tmp_path, pool):
    from budding_yeast_v2.utils.sampling.benchmark.protocol import prepare_protocol
    from budding_yeast_v2.utils.sampling.generation.cohorts import FrozenCohorts
    from budding_yeast_v2.utils.sampling.continual import ContinualConfig
    pools = {n: make_pool(tmp_path / n, offset=i)[0] for i, n in enumerate(['lhs', 'mutation'])}
    cfg = config()
    root = prepare_protocol(pools, tmp_path / 'protocol', cfg)
    both = FrozenCohorts(root, pool, cfg, diagnostic_only=True,
                         test_scope=ContinualConfig().validate().test_scope)
    source = FrozenCohorts(root, pool, cfg, diagnostic_only=True, test_scope='source')
    assert len(both.validation) == 1
    np.testing.assert_array_equal(both.validation[0][0].ids, source.validation[0][0].ids)
    np.testing.assert_array_equal(both.monitoring['synth'][0].ids, source.monitoring['synth'][0].ids)
    assert [t[0] for t in source.tests] == [pool]
    assert len(both.tests) == 2 and both.forbidden == source.forbidden
    assert len(source.validation) == 1
