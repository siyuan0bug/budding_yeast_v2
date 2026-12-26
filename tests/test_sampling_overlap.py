"""No solvers or training. Verify the overlap guards against full input comparisons."""
import numpy as np
import pytest

from budding_yeast_v2.data.systems.budding.parameters import PARAM_KEYS, _defaults
from budding_yeast_v2.data.systems.budding.real_mutants import (
    REAL_MUTANTS, effective_inputs, inputs_close, proposal_visible_key, visible_signatures,
)
from budding_yeast_v2.scripts.maintenance.audit_sampling_overlap import Protected, effective, visible
from budding_yeast_v2.utils.sampling.benchmark.protocol import _input_groups, effective_signatures
from budding_yeast_v2.utils.sampling.continual.continuous_domain import ContinuousBuddingDomain


def test_projection_matches_exhaustive_comparison():
    rng = np.random.default_rng(27)
    y = rng.normal(size=(31, 180))
    y[0, :] = 0
    x = np.vstack((y, y + .99 * (1e-8 + 1e-5 * abs(y)), y + 1.01 * (1e-8 + 1e-5 * abs(y))))
    x[0, 0] = 1e-8
    x[1, 0] = np.nextafter(x[1, 0], 0)
    solver = effective(y)
    solver[1, -1] = 1
    expected = []
    for i, (a, raw) in enumerate(zip(effective(x), visible(x))):
        for j, (b, other) in enumerate(zip(solver, visible(y))):
            flags = (inputs_close(a, b), np.array_equal(a, b), np.array_equal(raw, other), inputs_close(x[i], y[j]))
            if any(flags):
                expected.append((i, j, *flags))
    assert sorted(Protected(y, solver).matches(x)) == expected


def test_float32_key_keeps_init_aliases_and_actual_ics():
    assert visible_signatures([1., -0.], [1.]) == visible_signatures([1.+1e-12, 0.], [1.])
    assert visible_signatures([1., 0.], [1.]) != visible_signatures([1., 0.], [1.01])
    with pytest.raises(ValueError, match='Nonfinite'):
        visible_signatures([1e300], [0.])
    for _, overrides in REAL_MUTANTS.values():
        vector = effective_inputs(overrides, _defaults)
        p = [overrides.get(k, _defaults[k]) for k in PARAM_KEYS]
        assert proposal_visible_key(overrides, _defaults, vector) == visible_signatures(p, vector[-41:-2])[0]


def test_new_splits_group_visible_and_solver_matches_transitively():
    p = np.tile([_defaults[k] for k in PARAM_KEYS], (4, 1))
    y = np.zeros((4, 39))
    p[1:, PARAM_KEYS.index('C0')] += 1e-12
    p[2:, PARAM_KEYS.index('init_CDH1')] = 0.
    p[3, PARAM_KEYS.index('C0')] += 1e-6  # near only
    assert len(set(effective_signatures(p, y))) == 3
    groups = _input_groups({'a': dict(params=p[:1], y_init=y[:1]), 'b': dict(params=p[1:], y_init=y[1:])})
    assert sorted(map(len, groups.values())) == [1, 3]
    assert [('b', 2)] in groups.values()


def test_generated_float32_guard_held_local_seen_resume_and_real(tmp_path):
    p = np.tile([_defaults[k] for k in PARAM_KEYS], (2, 1))
    p[:, PARAM_KEYS.index('C0')] = [1., 2.]
    def domain():
        return ContinuousBuddingDomain('mutation', 42, tmp_path, initial_params=p)
    d = domain()
    rows, sigs, _ = d.make_candidates([[.5], [.5 + 1e-12]])
    assert len(rows) == 1 and d.counts['duplicate_proposal'] == 1
    assert not d.make_candidates([[.5 + 2e-12]], extra_seen=sigs)[0]
    key = rows[0].metadata['model_input_key']
    d.forbidden.add(key)
    assert not d.make_candidates([[.5 + 2e-12]])[0]
    assert d.counts['holdout_collision'] == 1
    d.forbidden.clear()
    d.consume(sigs[0])
    restored = domain()
    restored.load_state(d.state())
    assert not restored.make_candidates([[.5 + 3e-12]])[0]
    assert restored.make_candidates([[.5 + 1e-6]])[0]
    override = dict(REAL_MUTANTS['104'][1], is_mutant_104=False)
    candidate = np.array([override.get(k, _defaults[k]) for k in PARAM_KEYS])
    d.decode = lambda _: candidate[None]
    assert not d.make_candidates([[.2]])[0]
    assert d.counts['real_collision'] == 1


def test_offline_and_prior_proposals_check_visible_identity(tmp_path):
    from budding_yeast_v2.data.systems.budding.offline_pool import Proposals
    from budding_yeast_v2.utils.sampling.generation.domain import FrozenBuddingDomain
    offline = Proposals('lhs', 42, 1, tmp_path, None)
    override = REAL_MUTANTS['104'][1]
    values = np.array([override.get(k, _defaults[k]) for k in PARAM_KEYS])
    offline.get_design = lambda _: (0, 0, values)
    assert offline.propose(0) == (None, 'real_collision')
    bank = FrozenBuddingDomain('mutation', 42, tmp_path)
    candidates, signatures, view = bank.bank(3)
    keys = visible_signatures(view.params, view.initial)
    assert keys == [c.metadata['model_input_key'] for c in candidates]
    bank.consume(signatures[0])
    assert keys[0] in bank.seen
    guarded = FrozenBuddingDomain('mutation', 42, tmp_path, forbidden=[keys[0]])
    _, _, new = guarded.bank(1)
    assert guarded.counts['holdout_collision'] >= 1
    assert keys[0] not in visible_signatures(new.params, new.initial)


def test_lhs51_role_inheritance_and_conflict():
    from budding_yeast_v2.scripts.launch.prepare_lhs51 import split_for
    old = dict(candidates=[0,1], validation=[2], test=[3])
    keys = [(i,i+10) for i in range(4)]
    split, counts = split_for(42,old,keys,[(2,22),(4,13),(0,10),(9,19)],1,1)
    assert split['validation'].tolist()==[0] and split['test'].tolist()==[1]
    assert counts == dict(candidates=1, validation=1, test=1)
    with pytest.raises(ValueError, match='conflict'):
        split_for(42,old,keys,[(2,13)],1,1)


def test_lhs51_latent_domain(tmp_path):
    from budding_yeast_v2.scripts.launch.prepare_lhs51 import POOL
    if not (POOL/'lhs_specification.json').exists():
        pytest.skip('Requires frozen LHS-51 configuration')
    d = ContinuousBuddingDomain('lhs',42,tmp_path,initial_params=np.zeros((2,141)),
                               lhs_config=POOL/'lhs_specification.json')
    assert d.latent_dim == 49
    for u in [d.sample_prior_u(256), np.random.default_rng(1).random((256,49))]:
        x = d.decode(u)
        np.testing.assert_allclose(d.decode(d.encode(x)), x, atol=1e-10)
        for name, value in d.lhs_spec['fixed_wt'].items():
            assert (x[:,PARAM_KEYS.index(name)] == value).all()
        for a,b in [('init_CDH1T','init_CDH1'),('BUB2_active','init_BUB2')]:
            np.testing.assert_array_equal(x[:,PARAM_KEYS.index(a)]==0,x[:,PARAM_KEYS.index(b)]==0)
    assert len(d.sample_prior_candidates(32)[0])==32
