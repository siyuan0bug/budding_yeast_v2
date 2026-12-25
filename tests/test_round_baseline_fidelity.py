"""Synthetic tests only. No optimizer steps, solver calls or dataset access."""
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from budding_yeast_v2.models.baselines.fno import FNO
from budding_yeast_v2.utils.training.losses import MSEOnlyLoss
from budding_yeast_v2.utils.evaluation.checkpoints import Predictor
from budding_yeast_v2.utils.sampling.baseline import ntk_minvar as ntk
from budding_yeast_v2.utils.sampling.contracts import PoolInputs, SamplingContext, QueriedTraining
from budding_yeast_v2.utils.sampling.continual import generation as gen
from budding_yeast_v2.utils.sampling.registry import select


@dataclass
class Proposal:
    metadata: dict
    overrides: tuple = ()


class Domain:
    latent_dim = 1

    def __init__(self):
        self.index = 0

    def sample_prior_candidates(self, n, **kwargs):
        ids = list(range(self.index, self.index + n))
        self.index += n
        return [Proposal(dict(generation_proposal_index=i)) for i in ids], ids, np.full((n, 1), .5)

    def make_candidates(self, batch, **kwargs):
        proposals, ids, _ = self.sample_prior_candidates(len(batch))
        return proposals, ids, batch

    def encode(self, params, **kwargs):
        return params

    def consume(self, signature):
        pass


def mixed_policy(method, cycle, budget, monkeypatch):
    if method == 'ogas_round':
        monkeypatch.setattr(gen, 'ConditionalOGAS', lambda *args: SimpleNamespace(
            config=gen.OGASConfig(), sample_targets=lambda n, *a, **kw: (np.zeros((n, 1)), {}),
            state_dict=lambda: {}, load_state_dict=lambda state: None))
    inputs = SimpleNamespace(params=np.zeros((2, 1)), ids=[0, 1])
    policy = gen.ContinuousPolicy(method, inputs, np.zeros((2, 1, 2)), 42, 'cpu', Domain())
    if policy.breed:
        policy.controller.observe(inputs.params, [1., 2.])
    policy.controller.cycles = cycle
    policy.prepared_target = 2 + budget
    return policy


@pytest.mark.parametrize('method,quotas', [
    ('ogas_round', [0, 583, 1166] + [1750] * 7),
    ('breed', [0, 875] + [1750] * 8),
])
def test_author_quotas(method, quotas, monkeypatch):
    for cycle, quota in enumerate(quotas, 1):
        p = mixed_policy(method, cycle, 2500, monkeypatch)
        for size in [128] * 19 + [68]:
            _, _, details = p.propose_chunk(size)
            p.reference_flags.extend(details['reference_flags'])
        assert p.reference_flags.count(False) == quota


@pytest.mark.parametrize('method', ['ogas_round', 'breed'])
def test_refill_and_resume(method, tmp_path, monkeypatch):
    (tmp_path / '_state').mkdir()
    policy = mixed_policy(method, 2, 20, monkeypatch)
    key = 'breed_is_reference' if policy.breed else 'ogas_is_reference'
    failed = set()
    store = SimpleNamespace(count=2)
    store.append = lambda rows: setattr(store, 'count', store.count + len(rows))

    def simulate_batch(executor, fn, candidates, **kwargs):
        for row in candidates:
            source = row.metadata[key]
            status = 'success' if source in failed else 'failed'
            failed.add(source)
            yield SimpleNamespace(candidate=row, status=status, diagnostics={})

    monkeypatch.setattr(gen, 'bounded_ordered_map', simulate_batch)
    for name in ['resource_slot', 'log_stage']:
        monkeypatch.setattr(gen, name, lambda *a, **kw: nullcontext())
    monkeypatch.setattr(gen, 'log_event', lambda *a, **kw: None)

    def interrupt(*args):
        raise InterruptedError

    monkeypatch.setattr(gen, '_commit', interrupt)
    with pytest.raises(InterruptedError):
        gen._acquire_continuous(22, policy.domain, store, policy, None, tmp_path, sim_chunk_size=9)
    restored = mixed_policy(method, 2, 20, monkeypatch)
    restored.load_state_dict(policy.state_dict())
    restored.domain = policy.domain
    monkeypatch.setattr(gen, '_commit', lambda *args: None)
    gen._acquire_continuous(22, restored.domain, store, restored, None, tmp_path, sim_chunk_size=3)
    assert store.count == 22 and restored.proposals_this_round == 22
    assert restored.reference_flags.count(False) == (7 if policy.breed else 4)
    assert len((tmp_path / '_state/ode_attempts.jsonl').read_text().splitlines()) == 44


def test_fno_minvar_matches_explicit_jacobian_and_direct_conditioning():
    torch.manual_seed(101)
    model = FNO(num_vars=2, param_dim=3, width=4, modes=2, n_blocks=1).eval()
    x = torch.randn(12, 2, 2, 5)
    x[:, :, 1] = torch.arange(5)
    params = torch.randn(12, 3)
    _, h = model(x, params, return_features=True)
    h = h.detach().double()
    head = model.project[-1]
    w, b = head.weight.detach().double(), head.bias.detach().double()
    jac = torch.autograd.functional.jacobian(
        lambda weight, bias: torch.nn.functional.conv1d(h, weight, bias), (w, b), vectorize=True)
    features = torch.cat([j.flatten(1) for j in jac], dim=1)
    k = features @ features.T
    torch.testing.assert_close(ntk._kernel(h, h, 'cpu', model.num_vars, block=19), k)
    chosen = [0, 1, 2]
    for j, gain in ntk._minvar_steps(*ntk._posterior(h[:3], h[3:], 'cpu', model.num_vars), 6):
        p = k - k[:, chosen] @ torch.linalg.solve(
            k[chosen][:, chosen] + torch.eye(len(chosen)), k[chosen])
        reduction = p.square().sum(0) / (1 + p.diagonal())
        reduction[chosen] = -torch.inf
        assert j + 3 == reduction.argmax().item()
        assert gain == pytest.approx(reduction.max().item(), abs=1.e-10)
        chosen.append(j + 3)

    norm = SimpleNamespace(encode=lambda p, ic, t: (x[ic[:, 0].copy()], torch.tensor(p)))
    predictor = Predictor([model], norm, 5, 'cpu', batch_size=2)
    def view(ids):
        return PoolInputs(ids + 100, params[ids].numpy(), ids[:, None])
    context = SamplingContext(view(np.arange(3, 12)), QueriedTraining(view(np.arange(3)), None),
                              predictor, 1, 'cpu')
    np.testing.assert_array_equal(select('ntk_minvar_ll', context, 6).ids, np.array(chosen[3:]) + 100)


def test_persistent_solver_failure_is_bounded_and_charged(tmp_path, monkeypatch):
    (tmp_path / '_state').mkdir()
    policy = mixed_policy('breed', 2, 10, monkeypatch)
    store = SimpleNamespace(count=2)

    def fail(executor, fn, candidates, **kwargs):
        return [SimpleNamespace(candidate=c, status='failed', diagnostics={'attempts': [{}, {}]})
                for c in candidates]

    monkeypatch.setattr(gen, 'bounded_ordered_map', fail)
    for name in ['resource_slot', 'log_stage']:
        monkeypatch.setattr(gen, name, lambda *a, **kw: nullcontext())
    monkeypatch.setattr(gen, 'log_event', lambda *a, **kw: None)
    monkeypatch.setattr(gen, '_commit', lambda *a: None)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='query cap'):
            gen._acquire_continuous(12, policy.domain, store, policy, None, tmp_path,
                                    sim_chunk_size=7, max_attempts_mult=2)
    costs = gen.query_costs(tmp_path / '_state/ode_attempts.jsonl')
    assert costs['failed_inputs'] == 20 and costs['solver_attempts'] == 40
    assert store.count == 2 and len(policy.reference_flags) == 2


def test_minvar_first_pick_depends_on_trace_scale():
    # With unit regularization the old output average would pick pool index 2.
    h = torch.tensor([[0., 0.], [0., 2.], [1., 1.], [2., 1.]], dtype=torch.float64)
    h = h[:, :, None].expand(-1, -1, 500)
    cov, cross = ntk._posterior(h[:1], h[1:], 'cpu', channels=39)
    j, gain = next(ntk._minvar_steps(cov, cross, 1))
    assert j == 1
    assert gain == pytest.approx(165748.50003845, rel=1e-10)


def test_breed_shifted_parent_distribution_and_boundary_recovery():
    x = np.array([[.3, .2], [.6, .7], [.5, .8], [.95, .4]])
    c = gen.BreedController(x, seed=12)
    c.observe(x, [.10, .11, .12, .13])
    np.testing.assert_allclose(c.parent_probabilities(), np.array([0, 1, 2, 3]) / 6)
    c.signals.fill(1)
    np.testing.assert_array_equal(c.parent_probabilities(), np.full(4, .25))

    class ControlledNormal:
        def __init__(self):
            self.calls = []

        def normal(self, parent, std):
            self.calls.append(std)
            return np.array([1., .35]) if len(self.calls) == 1 else np.array([.98, .45])

    rng = c.rng
    c.rng = ControlledNormal()
    child, (parent, diag) = c._child(3)
    np.testing.assert_allclose(c.rng.calls, np.sqrt([[.1, .1], [.03, .1]]))
    assert parent == 3 and c.oob_retries == 1
    np.testing.assert_array_equal(child, [.98, .45])
    c.rng = rng
    c.record_children([diag, None])
    np.testing.assert_allclose(c.variances[-2:], [[.03, .1], [.1, .1]])
    restored = gen.BreedController(x)
    restored.load_state_dict(c.state_dict())
    np.testing.assert_array_equal(c.sample_targets(40)[0], restored.sample_targets(40)[0])


def test_breed_high_dimensional_no_clipping_or_parent_duplicates():
    rng = np.random.default_rng(6)
    x = rng.uniform(size=(32, 141))
    c = gen.BreedController(x)
    c.observe(x, np.arange(len(x)))
    children, lineage = c.sample_targets(64)
    assert len(np.unique(children, axis=0)) == 64
    assert np.all((children > 0.) & (children < 1.))
    assert c.parent_attempts == c.parent_fallbacks + 64 and c.parent_fallbacks > 0
    for child, (row, _) in zip(children, lineage, strict=True):
        assert row != 0 and not np.array_equal(child, x[row])


def test_ogas_batch_collection_fifo_resume_and_no_rescoring(tmp_path, monkeypatch):
    from budding_yeast_v2.utils.sampling.continual.ogas_feedback import FeedbackDataset, OnlineOGASFeedback

    # Tiny author-style FIFO to force eviction within the first round.
    cfg = gen.OGASConfig(width=8, capacity=3, signal_window=2, updates=2, melissa_mlp=True, discriminator_dropout=0.)
    monkeypatch.setattr(gen, 'OGASConfig', lambda **kw: cfg)
    inputs = SimpleNamespace(params=np.array([[.1], [.4], [.8]]), ids=np.arange(3))
    domain = Domain()
    domain.sample_prior_u = lambda count, rng: np.full((count, 1), .25)
    p = gen.ContinuousPolicy('ogas_round', inputs, np.ones((3, 1, 2)), 42, 'cpu', domain)
    p.reference_flags = [True, False, True]
    trainer = SimpleNamespace(criterion=MSEOnlyLoss(), hparams=SimpleNamespace(loss_type='mse_only'))
    dataset = FeedbackDataset(None, draws=5)
    dataset.row_weights = None
    dataset.training = SimpleNamespace(inputs=inputs)
    dataset._p = torch.tensor(inputs.params)
    dataset._x = dataset._y = torch.ones(3, 1, 2)
    path = tmp_path / 'feedback.npz'
    history = OnlineOGASFeedback(p.controller, path, 3, 5, 2, 5, loss_name='mse_only')
    history.bind(p, inputs)
    for i, (indices, errors) in enumerate([([0, 4, 2], [1., 2., 3.]), ([3, 1], [2., 4.])]):
        batch = torch.utils.data.default_collate(dataset.__getitems__(indices))
        assert batch['feedback_row'].tolist() == [index % 3 for index in indices]
        history.on_train_batch_start(None, trainer, batch, i)
        pred = batch['y'] + torch.tensor(errors)[:, None, None]
        result = trainer.criterion(pred, batch['y'])
        assert result == pytest.approx(np.square(errors).mean())
        history.on_train_batch_end(None, trainer, None, batch, i)
        # Validation must not append a record.
        trainer.criterion(pred + 10, batch['y'])
    digest = history.save()
    wrong = OnlineOGASFeedback(p.controller, path, 3, 5, 2, 5, loss_name='rel_l2_safe')
    with pytest.raises(ValueError, match='loss mismatch'):
        wrong.restore(digest)
    original = p.controller.state_dict()
    p = gen.ContinuousPolicy('ogas_round', inputs, np.ones((3, 1, 2)), 42, 'cpu', domain)
    p.reference_flags = [True, False, True]
    recovered = OnlineOGASFeedback(p.controller, path, 3, 5, 2, 5, loss_name='mse_only')
    recovered.bind(p, inputs)
    with pytest.raises(ValueError, match='Changed'):
        recovered.restore('bad_digest')
    recovered.restore(digest)
    calls = []
    monkeypatch.setattr(p.controller, 'train_cycle', lambda ref: calls.append(len(ref)))
    p.refresh(inputs, None, None, 5, feedback=recovered)
    p.refresh(inputs, None, None, 5, feedback=recovered)
    assert not calls and p.controller.cycles == 1 and recovered.update_batches == [1, 2]
    for key, value in p.controller.generator.state_dict().items():
        torch.testing.assert_close(value, original['generator'][key], atol=0, rtol=0)
    frozen = OnlineOGASFeedback(p.controller, path, 3, 5, 2, 5, loss_name='mse_only')
    frozen.bind(p, inputs)
    frozen.restore(digest)
    assert frozen.prepared and frozen.update_batches == [1, 2]
    np.testing.assert_allclose(p.controller.inputs[:, 0], [.8, .1, .4])
    np.testing.assert_array_equal(p.controller.is_reference, [True, True, False])
    mean1, std1 = .3 * np.mean([1., 4., 9.]), .7 + .3 * np.std([1., 4., 9.])
    mean2, std2 = .7 * mean1 + 3., .7 * std1 + 1.8
    expected = [(9 - mean1) / std1, (4 - mean2) / std2, (16 - mean2) / std2]
    np.testing.assert_allclose(p.controller.signals, expected, rtol=1e-6)
    restored = gen.ContinuousPolicy('ogas_round', inputs, np.ones((3, 1, 2)), 1, 'cpu', domain)
    restored.load_state_dict(p.state_dict())
    restored.refresh(inputs, None, None, 5, feedback=recovered)
    np.testing.assert_array_equal(restored.controller.signals, p.controller.signals)
    np.testing.assert_array_equal(restored.encoded_rows, p.encoded_rows)
    assert restored.controller.signal_mean == pytest.approx(mean2)


@pytest.mark.parametrize('loss_name', ['rel_l2_safe', 'mse_only', 'rel_l2', 'hybrid_mse_rel'])
def test_feedback_real_fno_forward_unchanged_and_checkpoint(tmp_path, monkeypatch, loss_name):
    from budding_yeast_v2.models.yeast_lit_module import YeastLitModule
    from budding_yeast_v2.utils.sampling.continual.ogas_feedback import OGASFeedback

    torch.manual_seed(31)
    model = YeastLitModule(model_name='fno', loss_type=loss_name, width=8, n_blocks=1,
                           modes=3, seq_len=12)
    monkeypatch.setattr(model, 'log', lambda *a, **kw: None)
    batch = dict(feedback_row=torch.tensor([1, 0]), x=torch.randn(2, 39, 2, 12),
                 p=torch.randn(2, 141), y=torch.randn(2, 39, 12))
    batch["x"][:, :, 1] = torch.linspace(0, 1, 12)
    ctl = SimpleNamespace(config=gen.OGASConfig(), signal_mean=0., signal_scale=1., signal_bounds=[])
    feedback = OGASFeedback(ctl, tmp_path / 'stage.npz', 2, 3, 1, 2, loss_name=loss_name)
    with torch.no_grad():
        baseline = model.training_step(batch, 0)
        pred = model.forward_ic_time(batch['x'], batch['p'])
        feedback.on_train_batch_start(None, model, batch, 0)
        observed = model.training_step(batch, 0)
        feedback.on_train_batch_end(None, model, observed, batch, 0)
    assert baseline.item() == observed.item()
    per_sample = model.criterion.per_sample(pred, batch['y'])
    torch.testing.assert_close(per_sample.mean(), baseline)
    assert feedback.mean == pytest.approx(.3 * float(baseline))
    digest = feedback.save()
    recovered = OGASFeedback(ctl, tmp_path / 'stage.npz', 2, 3, 1, 2, loss_name=loss_name)
    recovered.restore(digest)
    assert recovered.tail == feedback.tail
    assert not model.criterion._forward_pre_hooks


def test_author_normalized_feedback_and_breed_delta():
    from budding_yeast_v2.utils.sampling.continual.ogas_feedback import feedback_nrmse, breed_delta
    y = torch.tensor([1., 2., 4., 0.])[:, None, None]
    errors = feedback_nrmse(y + 1, y)
    torch.testing.assert_close(errors, torch.tensor([1., .5, .25, 1e6]))
    a = errors[:3].numpy()
    expected = np.maximum(a - a.mean(), 0) / a.std()
    np.testing.assert_allclose(breed_delta(errors[:3]), expected, rtol=1e-6)
    assert not breed_delta(torch.ones(1)).any()


def test_breed_feedback_repeats_window_and_cross_stage_resume(tmp_path):
    from budding_yeast_v2.utils.sampling.continual.ogas_feedback import BreedFeedback
    from budding_yeast_v2.utils.sampling.baseline.breed import BreedConfig

    x = np.arange(3)[:, None] / 3
    ctl = gen.BreedController(x, config=BreedConfig(capacity=2))
    feedback = BreedFeedback(ctl, tmp_path/'stage.npz', 3, 4, 2, 6, loss_name='mse_only')
    module = SimpleNamespace(criterion=MSEOnlyLoss(), hparams=SimpleNamespace(loss_type='mse_only'))
    for step, ids in enumerate(([0, 0, 1], [2, 0, 2])):
        batch = dict(feedback_row=torch.tensor(ids))
        feedback.on_train_batch_start(None, module, batch, step)
        truth = torch.ones(3, 1, 1)
        pred = truth + torch.tensor([1., 2., 3.])[:, None, None]
        out = module.criterion(pred, truth)
        feedback.on_train_batch_end(None, module, out, batch, step)
        assert module.criterion(pred, truth) == out
    digest = feedback.save()
    restored = BreedFeedback(ctl, feedback.path, 3, 4, 2, 6, loss_name='mse_only')
    restored.restore(digest)
    restored.apply(ctl, x, [True]*3, 4)
    np.testing.assert_array_equal(ctl.delta_counts, [3, 1, 2])
    np.testing.assert_array_equal(ctl.row_ids, [0, 2])
    delta = (9 - np.mean([1., 4., 9.])) / np.std([1., 4., 9.])
    np.testing.assert_allclose(ctl.signals, [0., delta/2], rtol=1e-6)
    ctl.record_children([None])
    x = np.vstack((x, [[.8]]))
    second = gen.BreedController(x, config=BreedConfig(capacity=2))
    second.load_state_dict(ctl.state_dict())
    stage = BreedFeedback(second, feedback.path, 4, 5, 1, 3, loss_name='mse_only')
    stage.observe([3, 2, 1], [1., 2., 3.])
    stage.apply(second, x, [True]*4, 5)
    np.testing.assert_array_equal(second.row_ids, [2, 1])
    np.testing.assert_allclose(second.signals, [delta/3, (delta+np.sqrt(1.5))/2], rtol=1e-6)
    with pytest.raises(ValueError, match='stage mismatch'):
        stage.restore(digest)
    feedback.path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed Breed'):
        restored.restore(digest)


def test_breed_no_predictor_or_double_merge_on_restart(tmp_path):
    from budding_yeast_v2.utils.sampling.continual.ogas_feedback import BreedFeedback
    data = SimpleNamespace(params=np.array([[.2], [.4]]), ids=[0, 1])
    args = ('breed', data, np.ones((2, 1, 3)), 42, 'cpu', Domain())
    p = gen.ContinuousPolicy(*args)
    batch = BreedFeedback(p.controller, tmp_path/'breed.npz', 2, 3, 1, 2, loss_name='mse_only')
    with pytest.raises(ValueError, match='Incomplete'):
        batch.save()
    batch.observe([1, 0], [1., 1.])
    p.refresh(data, None, None, 3, feedback=batch)
    restored = gen.ContinuousPolicy(*args)
    restored.load_state_dict(p.state_dict())
    restored.refresh(data, None, None, 3, feedback=batch)
    np.testing.assert_array_equal(restored.controller.delta_counts, [1, 1])
    np.testing.assert_array_equal(restored.controller.parent_probabilities(), [.5, .5])
    assert restored.controller.cycles == 1


def test_ogas_online_full_schedule_and_unit_coordinates(tmp_path, monkeypatch):
    from budding_yeast_v2.utils.sampling.continual.ogas_feedback import OnlineOGASFeedback
    from budding_yeast_v2.utils.sampling.baseline.ogas import MelissaDenoiser

    x = np.array([[.1, .2], [.4, .2], [.8, .2]])
    cfg = gen.OGASConfig(width=8, updates=100, melissa_mlp=True, discriminator_dropout=0.)
    ctl = gen.ConditionalOGAS(x, 10, cfg)
    assert isinstance(ctl.generator, MelissaDenoiser)
    assert ctl.discriminator.dropout.p == 0 and cfg.condition_dropout == .1
    np.testing.assert_allclose(ctl.normalize(x), x)
    np.testing.assert_array_equal(ctl.bound_low, np.zeros(2))
    np.testing.assert_array_equal(ctl.bound_high, np.ones(2))
    stage = OnlineOGASFeedback(ctl, tmp_path/'stage.npz', 3, 5, 2350, 300800, loss_name='mse_only')
    stage.bind(SimpleNamespace(encoded_rows=x, reference_flags=[True, False, True], prepared_target=None), None)
    calls = []
    monkeypatch.setattr(ctl, 'online_step', lambda: calls.append((stage.batches, len(ctl.inputs))))
    for i in range(2350):
        stage.observe((np.arange(128)+i) % 3, np.ones(128))
    assert calls == [(b, min(128*b, 6000)) for b in [(2350*k+99)//100 for k in range(1, 101)]]
    assert ctl.cycles == 0
    stage.apply(ctl, x, None, 5)
    assert ctl.cycles == 1


@pytest.mark.parametrize('method', ['breed', 'ogas_round'])
@pytest.mark.parametrize('loss_name', ['rel_l2_safe', 'mse_only', 'rel_l2', 'hybrid_mse_rel'])
def test_live_feedback_tracks_main_criterion(tmp_path, method, loss_name):
    from budding_yeast_v2.utils.sampling.continual.ogas_feedback import BreedFeedback, OnlineOGASFeedback
    from budding_yeast_v2.models.yeast_lit_module import YeastLitModule
    model = YeastLitModule(model_name='fno', loss_type=loss_name, width=8, n_blocks=1, modes=3, seq_len=12)
    if loss_name == 'rel_l2':
        model.criterion.eps = .37  # Follow the live object, including configured hyperparameters.
    cls = BreedFeedback if method == 'breed' else OnlineOGASFeedback
    ctl = SimpleNamespace(config=gen.OGASConfig(), signal_mean=0., signal_scale=1., signal_bounds=[])
    cb = cls(ctl, tmp_path/'stage.npz', 3, 5, 1, 3, loss_name=loss_name)
    seen = []
    cb.observe = lambda ids, scores: seen.append(scores)
    batch = dict(feedback_row=torch.arange(3))
    y = torch.tensor([[3., 0.], [3., 0.], [0., 0.]])[:, :, None].expand(-1, -1, 12)
    pred = (y + torch.tensor([[.6, 0.], [0., .4], [0., .01]])[:, :, None]).requires_grad_()
    cb.on_train_batch_start(None, model, batch, 0)
    actual = model.criterion(pred, y)
    assert not cb.pending.requires_grad
    cb.on_train_batch_end(None, model, actual, batch, 0)
    torch.testing.assert_close(torch.from_numpy(seen[0]), model.criterion.per_sample(pred, y))
    torch.testing.assert_close(actual, torch.from_numpy(seen[0]).mean())
    assert bool(seen[0][0] < seen[0][1]) == (loss_name in ('rel_l2_safe', 'rel_l2', 'hybrid_mse_rel'))
    assert not model.criterion._forward_pre_hooks


def test_unsupported_feedback_does_not_fall_back(tmp_path):
    from budding_yeast_v2.utils.sampling.continual.ogas_feedback import BreedFeedback
    cb = BreedFeedback(None, tmp_path/'stage.npz', 2, 3, 1, 2, loss_name='custom')
    model = SimpleNamespace(criterion=torch.nn.L1Loss(), hparams=SimpleNamespace(loss_type='custom'))
    with pytest.raises(TypeError, match='per_sample'):
        cb.on_train_batch_start(None, model, {}, 0)
    assert not model.criterion._forward_pre_hooks
