"""Paper equations, exact regression derivatives and executable CPU workflows."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch

from budding_yeast_v2.utils.sampling.baseline.regression import criterion_head_gradients,relative_head_gradients
from budding_yeast_v2.utils.sampling.baseline.low_rank import sensitivity_scores
from budding_yeast_v2.utils.sampling.baseline.peaks import PEAKSStream
from budding_yeast_v2.utils.sampling.baseline.eracs import gradient_cv,gradient_snr,weighted_omp
from budding_yeast_v2.utils.sampling.baseline.hggs import gradient_degree,MultigridGenetic,HGGSConfig
from budding_yeast_v2.utils.sampling.benchmark.protocol import prepare_protocol
from budding_yeast_v2.utils.sampling.benchmark.runner import run_experiment
from budding_yeast_v2.utils.sampling.dynamic.runner import run_dynamic
from budding_yeast_v2.utils.sampling.generation.runner import run_generation
from test_sampling_benchmark import make_pool,config


@pytest.fixture(autouse=True)
def isolated_cpu_resource_slots(tmp_path,monkeypatch):
    monkeypatch.setenv('SAMPLING_RESOURCE_DIR',str(tmp_path/'locks'))
    monkeypatch.setenv('SAMPLING_IO_ADMISSION','warn')
    monkeypatch.setenv('SAMPLING_MEMORY_PRESSURE_POLICY','available')


def test_exact_output_head_derivative_matches_actual_uncapped_relative_loss():
    from budding_yeast_v2.utils.training.losses import RelativeL2Loss
    torch.manual_seed(42)
    hidden=torch.randn(3,4,7,dtype=torch.float64)
    weight=torch.randn(2,4,dtype=torch.float64,requires_grad=True)
    bias=torch.randn(2,dtype=torch.float64,requires_grad=True)
    prediction=torch.einsum('ch,bht->bct',weight,hidden)+bias[None,:,None]
    target=torch.randn(3,2,7,dtype=torch.float64);target[0]=0
    actual=[]
    for i in range(3):
        loss=RelativeL2Loss(eps=.03)(prediction[i:i+1],target[i:i+1])
        a,b=torch.autograd.grad(loss,(weight,bias),retain_graph=True)
        actual.append(torch.cat((a.flatten(),b)))
    expected=relative_head_gradients(prediction,target,hidden,eps=.03)
    torch.testing.assert_close(expected,torch.stack(actual),rtol=1e-6,atol=1e-8)
    # Kernel influence equals actual first-order change of reference loss.
    g=expected.detach().numpy();score=g[1]@g[2]
    eta=1e-7
    before=RelativeL2Loss(eps=.03)(prediction[1:2],target[1:2]).item()
    with torch.no_grad():
        dw=g[2,:8].reshape(2,4);db=g[2,8:]
        after_pred=torch.einsum('ch,bht->bct',weight-eta*torch.tensor(dw),hidden[1:2])+ (bias-eta*torch.tensor(db))[None,:,None]
        after=RelativeL2Loss(eps=.03)(after_pred,target[1:2]).item()
    assert (before-after)/eta==pytest.approx(score,rel=1e-5)


def test_criterion_head_gradients_and_baselines_adapt_to_any_training_loss():
    from budding_yeast_v2.utils.training.losses import (
        HybridMSERelLoss, MSEOnlyLoss, RelativeL2Loss, SafeRelativeL2Loss,
    )
    from budding_yeast_v2.utils.sampling.baseline.clustering_sensitivity import select as select_cs
    from budding_yeast_v2.utils.sampling.contracts import PoolInputs, QueriedTraining, SamplingContext
    from budding_yeast_v2.utils.sampling.generation.policies import GenerationPolicy
    from budding_yeast_v2.utils.sampling.baseline.ogas import OGASConfig

    torch.manual_seed(7)
    hidden=torch.randn(3,4,7,dtype=torch.float64)
    weight=torch.randn(2,4,dtype=torch.float64,requires_grad=True)
    bias=torch.randn(2,dtype=torch.float64,requires_grad=True)
    prediction=torch.einsum('ch,bht->bct',weight,hidden)+bias[None,:,None]
    target=torch.randn(3,2,7,dtype=torch.float64)
    for criterion in (SafeRelativeL2Loss(seq_len=7), RelativeL2Loss(eps=.05), MSEOnlyLoss(), HybridMSERelLoss()):
        actual=[]
        for i in range(3):
            loss=criterion(prediction[i:i+1],target[i:i+1])
            a,b=torch.autograd.grad(loss,(weight,bias),retain_graph=True)
            actual.append(torch.cat((a.flatten(),b)))
        got=criterion_head_gradients(prediction,target,hidden,criterion=criterion)
        torch.testing.assert_close(got,torch.stack(actual),rtol=1e-5,atol=1e-6)

    # clustering_sensitivity & OGAS observe() follow active training criterion automatically.
    params=np.arange(24.,dtype=np.float32).reshape(6,4)
    init=np.ones((6,2),dtype=np.float32)
    traj=np.arange(84.,dtype=np.float32).reshape(6,2,7)
    pool=PoolInputs(np.arange(6),params,init)
    for criterion,expected_name in ((SafeRelativeL2Loss(seq_len=7),'SafeRelativeL2Loss'),(MSEOnlyLoss(),'MSEOnlyLoss')):
        pred_tensor=torch.from_numpy(traj)+1.5
        member=SimpleNamespace(criterion=criterion)
        predictor=SimpleNamespace(
            members=[member],
            features=lambda view, dimension, latent: params[view.ids] if latent else None,
            normalization=SimpleNamespace(targets=lambda y:torch.as_tensor(y,dtype=torch.float32)),
            batches=lambda view:[(0,pred_tensor[view.ids])],
        )
        ctx=SamplingContext(pool,QueriedTraining(pool,traj),predictor,seed=42,device='cpu',
                            label_reader=lambda ids:dict(data=traj[ids]))
        res=select_cs(ctx,4,'clustering_sensitivity')
        assert res.diagnostics['center_loss_metric']==expected_name

        from budding_yeast_v2.utils.sampling.generation.online import batch_difficulty
        from budding_yeast_v2.utils.sampling.baseline.ogas import ConditionalOGAS
        expected_diff=criterion.per_sample(pred_tensor,torch.from_numpy(traj)).numpy()
        got_diff=batch_difficulty(pred_tensor,torch.from_numpy(traj),'criterion',criterion=criterion)
        np.testing.assert_allclose(got_diff,expected_diff,rtol=1e-6,atol=1e-6)
        ogas_ctrl=ConditionalOGAS(np.column_stack((params,init)),42,
                                  OGASConfig(width=8,diffusion_steps=4,sampling_steps=2,updates=1,batch_size=4))
        ogas_ctrl.observe(np.column_stack((params,init)),got_diff,is_reference=np.ones(6,dtype=bool))
        assert np.allclose(ogas_ctrl.signal_mean,expected_diff.mean(),rtol=1e-5)

        # residual_topk and HGGS MGS refresh() also follow active training criterion.
        from budding_yeast_v2.utils.sampling.baseline.offline import select as select_offline
        rt_res=select_offline(ctx,3,'residual_topk')
        assert expected_name in rt_res.diagnostics['score']
        np.testing.assert_array_equal(rt_res.ids,np.argsort(-expected_diff,kind='stable')[:3])

        hggs_policy=GenerationPolicy('hggs_projected',pool,traj,seed=42,hggs=HGGSConfig(mixture=False))
        hggs_policy.refresh(pool,traj,predictor)
        np.testing.assert_array_equal(hggs_policy.controller.high,np.argsort(expected_diff,kind='stable')[-2:])


def test_low_rank_interpolates_only_queried_landmark_losses(monkeypatch):
    from sklearn.kernel_ridge import KernelRidge
    from budding_yeast_v2.utils.sampling.baseline import low_rank
    x = np.random.default_rng(17).normal(size=(35, 6))
    labels = np.linspace(.1, 3., len(x))
    queries = []
    def read_losses(context, positions):
        queries.extend(positions)
        return labels[positions], 'SafeRelativeL2Loss'
    monkeypatch.setattr(low_rank, 'queried_losses', read_losses)
    context = SimpleNamespace(seed=42, pool=SimpleNamespace(ids=np.arange(len(x))))
    scores, details = sensitivity_scores(x, context=context)
    assert len(set(queries)) == len(queries) == 7
    model = KernelRidge(kernel='rbf', alpha=details['ridge'], gamma=1/details['rbf_scale'])
    expected = model.fit(x[queries], labels[queries]).predict(x)
    np.testing.assert_allclose(scores, np.maximum(expected, 0.), atol=1e-10)


def test_low_rank_restores_orthogonal_residual_when_dim_exceeds_rank(monkeypatch):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.utils.extmath import randomized_svd
    from budding_yeast_v2.utils.sampling.baseline import low_rank
    x = np.random.default_rng(23).normal(size=(60, 64))
    labels = np.linspace(0.05, 2.0, len(x))
    # Force some landmark losses to 0 so pure KRR can go <= 0 on outliers.
    labels[:10] = 0.0
    queries = []
    def read_losses(context, positions):
        queries.extend(positions)
        return labels[positions], 'SafeRelativeL2Loss'
    monkeypatch.setattr(low_rank, 'queried_losses', read_losses)
    context = SimpleNamespace(seed=42, pool=SimpleNamespace(ids=np.arange(len(x))))
    scores, details = sensitivity_scores(x, context=context)
    assert details['lambda_'] > 0.0 and details['orthogonal_residual_ratio'] == pytest.approx(0.5)
    assert (scores > 0.0).all()
    model = KernelRidge(kernel='rbf', alpha=details['ridge'], gamma=1/details['rbf_scale'])
    krr_pos = np.maximum(model.fit(x[queries], labels[queries]).predict(x), 0.0)
    _, singular, right_t = randomized_svd(x, n_components=32, random_state=42)
    active = singular > singular[0] * np.finfo(singular.dtype).eps * max(x.shape)
    basis = right_t[active].astype(np.float64)
    resid = x - (x @ basis.T) @ basis
    resid_sq = np.einsum('ij,ij->i', resid, resid)
    np.testing.assert_allclose(scores, krr_pos + details['lambda_'] * resid_sq, rtol=1e-9, atol=1e-10)


def test_clustering_sensitivity_calibrates_holder_and_floors_zero_center_loss():
    from budding_yeast_v2.utils.sampling.baseline.clustering_sensitivity import distribution
    rng = np.random.default_rng(19)
    x = rng.normal(size=(40, 12)).astype(np.float32)
    truth = np.ones((40, 2, 4), dtype=np.float32)
    preds = truth.copy()
    preds[10:] += 0.5  # first 10 rows have 0 loss, rest have positive loss
    def make_ctx(feat):
        return SimpleNamespace(
            seed=42, device='cpu', sketch_dim=12,
            pool=SimpleNamespace(ids=np.arange(len(feat)), params=feat, initial=feat),
            predictor=SimpleNamespace(
                features=lambda pool, dim, latent: feat,
                batches=lambda v: [(0, torch.from_numpy(preds[v.ids]))],
                normalization=SimpleNamespace(targets=lambda y: torch.as_tensor(y, dtype=torch.float32)),
                members=[],
            ),
            label_reader=lambda ids: {'data': truth[ids]},
        )
    p1, _, d1 = distribution(make_ctx(x), clusters=8)
    p2, _, d2 = distribution(make_ctx(x * 64.0), clusters=8)
    # Scaling embeddings by 64x (exact IEEE-754 power of 2) rescales holder by 1/4096 and preserves probabilities.
    assert d2['holder'] == pytest.approx(d1['holder'] / (64.0 ** 2), rel=1e-5)
    np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-7)
    assert d1['loss_floor'] > 0.0 and (p1 > 0.0).all()


def test_peaks_global_hidden_mean_and_switching_training_criterion():
    from budding_yeast_v2.utils.sampling.baseline.peaks import mean_hidden, candidate_scores
    from budding_yeast_v2.utils.training.losses import SafeRelativeL2Loss, MSEOnlyLoss
    inputs = SimpleNamespace(ids=np.arange(3))
    hidden = torch.tensor([[[1., 0.]], [[3., 2.]], [[2., 1.]]])
    targets = torch.tensor([[[1., 2.]], [[0., 4.]], [[2., 2.]]])
    predicted = targets + 1
    def batches(view, latent=False):
        values = hidden if latent else predicted
        for i in range(0, len(view.ids), 2):
            yield i, values[view.ids[i:i+2]]
    member = SimpleNamespace(criterion=None)
    predictor = SimpleNamespace(members=[member], batches=batches, device='cpu',
                                normalization=SimpleNamespace(targets=torch.as_tensor))
    anchor = mean_hidden(predictor, inputs)
    np.testing.assert_allclose(anchor, [2., 1.])
    reader = lambda ids: {'data': targets[ids]}
    for criterion in (MSEOnlyLoss(), SafeRelativeL2Loss(seq_len=2)):
        member.criterion = criterion
        scores = list(candidate_scores(predictor, inputs, reader, anchor))
        expected = criterion.per_sample(predicted, targets) * torch.tensor([2., 8., 5.])
        np.testing.assert_allclose(scores, expected)
    member.criterion = None
    with pytest.raises(ValueError, match='active training criterion'):
        list(candidate_scores(predictor, inputs, reader, anchor))


def test_peaks_uses_single_forward_pass_matching_two_pass():
    import functools
    from budding_yeast_v2.data.normalization import NormalizationStats
    from budding_yeast_v2.models.yeast_lit_module import YeastLitModule
    from budding_yeast_v2.utils.evaluation.checkpoints import Predictor
    from budding_yeast_v2.utils.sampling.baseline.peaks import mean_hidden, candidate_scores
    from budding_yeast_v2.utils.sampling.contracts import PoolInputs

    rng = np.random.default_rng(7)
    model = YeastLitModule(model_name='fno', num_vars=4, param_dim=3, width=8, modes=2, n_blocks=1,
                           loss_type='rel_l2_safe', seq_len=8)
    model.eval()
    params = rng.normal(size=(10, 3)).astype(np.float32)
    init = rng.uniform(0.1, 1.0, size=(10, 4)).astype(np.float32)
    truth = rng.uniform(0.1, 1.0, size=(10, 4, 8)).astype(np.float32)
    norm = NormalizationStats.fit(params, truth)
    view = PoolInputs(np.arange(10), params, init)
    predictor = Predictor([model], norm, 8, device='cpu', batch_size=4)
    anchor = mean_hidden(predictor, view)
    calls = [0]
    orig = model.model.forward
    @functools.wraps(orig)
    def wrapped(*args, **kwargs):
        calls[0] += 1
        return orig(*args, **kwargs)
    model.model.forward = wrapped
    reader = lambda ids: {'data': truth[ids]}
    one_pass = list(candidate_scores(predictor, view, reader, anchor))
    assert calls[0] == 3
    two_pass_pred = SimpleNamespace(members=predictor.members, batches=predictor.batches,
                                    device=predictor.device, normalization=predictor.normalization)
    calls[0] = 0
    two_pass = list(candidate_scores(two_pass_pred, view, reader, anchor))
    assert calls[0] == 6
    np.testing.assert_allclose(one_pass, two_pass, atol=0.0, rtol=0.0)


def test_clustering_sensitivity_torch_kmeans_repairs_empty_clusters():
    from budding_yeast_v2.utils.sampling.baseline.clustering_sensitivity import _kmeans_torch, distribution

    rng = np.random.default_rng(11)
    x_dup = np.vstack([np.zeros((10, 6), dtype=np.float32), rng.normal(size=(30, 6)).astype(np.float32)])
    labels, centers = _kmeans_torch(x_dup, 35, seed=42, device='cpu', n_init=2, max_iter=30)
    assert centers.shape == (35, 6)
    ctx = SimpleNamespace(
        seed=42, device='cpu', sketch_dim=6,
        pool=SimpleNamespace(ids=np.arange(len(x_dup)), params=x_dup, initial=x_dup),
        predictor=SimpleNamespace(
            features=lambda pool, dim, latent: x_dup,
            batches=lambda v: [(0, torch.zeros((len(v.ids), 2, 4)))],
            normalization=SimpleNamespace(targets=lambda y: torch.as_tensor(y, dtype=torch.float32)),
            members=[],
        ),
        label_reader=lambda ids: {'data': np.ones((len(ids), 2, 4), dtype=np.float32)},
    )
    probs, reps, _ = distribution(ctx, clusters=35)
    assert len(reps) == 35 and len(set(reps)) == 35 and np.isclose(probs.sum(), 1.0)


def test_peaks_percentile_cache_refresh_and_signed_kernel_reference():
    from scipy.stats import percentileofscore
    stream=PEAKSStream(25,refresh=2,cache_capacity=3);stream.set_reference([1.,0.],0)
    history=[]
    for score in (2.,2.,-1.,5.,0.):
        history=(history+[score])[-3:]
        accepted,report=stream.decide(score)
        assert report['percentile']==pytest.approx(percentileofscore(history,score))
        assert accepted==(report['percentile']>=75)
    other=PEAKSStream();other.load_state_dict(deepcopy(stream.state_dict()))
    assert other.decide(3.)==stream.decide(3.)
    stream.set_reference([0.,2.],2);assert not stream.cache and stream.reference_step==2


def test_eracs_spectral_covariance_and_weighted_omp_gradient_objective():
    g=np.array([[1.,0.],[3.,0.],[0.,2.],[0.,4.],[2.,2.],[1.,1.]])
    covariance=np.cov(g,rowvar=False)
    assert gradient_snr(g)==pytest.approx(np.linalg.norm(g.mean(0))/np.sqrt(np.linalg.eigvalsh(covariance)[-1]))
    expected_cv=float(np.mean(np.std(g,axis=0,ddof=0)/(np.mean(np.abs(g),axis=0)+1e-8)))
    assert gradient_cv(g)==pytest.approx(expected_cv)
    # Official ERACS / CORDS positive=True OMP picks argmax(means @ residual) without norm division or abs().
    # Here target = mean = [1.5, 0.25]; atom 0 has dot 1.5*10 + 0.25*1 = 15.25 (wins unnormalized),
    # atom 1 has higher cosine similarity with target ([0.15, 0.025]), atom 2 has huge negative dot (-50).
    asym=np.array([[10.,1.],[0.15,0.025],[-30.,-0.025],[25.85,0.]])
    idx_one,_,_=weighted_omp(asym,1,group_size=1,seed=0)
    assert int(idx_one[0])==3
    indices,weights,report=weighted_omp(g,4,group_size=2,seed=42)
    assert len(indices)==len(set(indices))==4 and (weights>=0).all()
    actual=np.linalg.norm((g[indices]*weights[:,None]).mean(0)-g.mean(0))
    assert actual==pytest.approx(report['gradient_residual']) and actual<1e-3
    zero_indices,zero_weights,zero=weighted_omp(np.zeros((6,2)),4,group_size=2)
    assert len(zero_indices)==4 and not zero_weights.any() and zero['zero_gradient_estimator']


def test_hggs_gf_equation_and_multigrid_boxes_restore_rng():
    x=np.arange(6.)[:,None];y=x*x
    # Official dataloader.py (default): ||dy||_2 / ||dx||_2; paper Eq.4 option: ||dy||_2^2 / ||dx||_2^2.
    all_l2=gradient_degree(x,y,neighbors=5)
    all_sq=gradient_degree(x,y,neighbors=5,metric='squared_ratio')
    for i in range(6):
        ids=np.setdiff1d(np.arange(6),i)
        assert all_l2[i]==pytest.approx(np.mean(np.abs(y[ids]-y[i])/np.abs(x[ids]-x[i])))
        assert all_sq[i]==pytest.approx(np.mean(((y[ids]-y[i])**2/(x[ids]-x[i])**2)))
    sampler=MultigridGenetic(42,HGGSConfig(mixture=False));sampler.refresh(np.c_[x,y],np.arange(6.))
    state=deepcopy(sampler.state_dict());targets,report=sampler.propose(8)
    for target,(a,b) in zip(targets,report['parent_indices']):
        assert np.all(target>=np.minimum(sampler.inputs[a],sampler.inputs[b]))
        assert np.all(target<=np.maximum(sampler.inputs[a],sampler.inputs[b]))
    other=MultigridGenetic(2,HGGSConfig(mixture=False));other.load_state_dict(state)
    np.testing.assert_array_equal(targets,other.propose(8)[0])
    assert report['crossover_count']==report['mutation_count']==4


def protocol(tmp_path,initial=4,target=8):
    pool,_=make_pool(tmp_path/'pool',count=32)
    cfg=replace(config(),budgets=(initial,target),epochs=(1,2),warmup=(0,0),validation_metric='normalized_loss',loss='rel_l2')
    root=prepare_protocol({'mutation':pool,'lhs':pool},tmp_path/'protocol',cfg)
    return root


def test_low_rank_full_weighted_pilot_selection_training_eval_and_cache(tmp_path):
    root=protocol(tmp_path)
    output=run_experiment(root,'mutation','low_rank',tmp_path/'runs',diagnostic_only=True)
    state=json.loads((output/'_state/state.json').read_text())
    assert state['completion']['status']=='complete' and state['completion']['unique_labels_accessed']>=state['completion']['unique_training_inputs']
    assert state['completion']['pilot_training_inputs']==4
    assert state['completion']['historical_training_inputs']>=state['completion']['unique_training_inputs']
    selection=json.loads((output/'_state/one_shot.json').read_text())
    assert len(selection['diagnostics']['landmark_ids']) >= 1 and selection['diagnostics']['lambda_']==0 and selection['diagnostics']['draw_slots']==8
    assert (output/'eval/global_metrics_denorm.json').exists()
    assert not list(output.rglob('*.npz'))
    assert run_experiment(root,'mutation','low_rank',tmp_path/'runs',diagnostic_only=True)==output


@pytest.mark.parametrize('method',['peaks_regression','eracs_regression','random_stream','random_dynamic'])
@pytest.mark.parametrize('pool',['mutation','lhs'])
def test_dynamic_complete_chain_and_resume_after_eval_interruption(tmp_path,method,pool):
    root=protocol(tmp_path);options=dict(epochs=3,warmup=0,bootstrap_epochs=1,acquisition_epochs=2,steps_per_epoch=2,
        delta=2,stream_batch=4,reference_rows=2,sketch_dim=4,check_every=1,snr_threshold=1e9,omp_group_size=2,
        retrain_final=True)
    from budding_yeast_v2.utils.sampling.generation.cohorts import FrozenCohorts
    with patch.object(FrozenCohorts,'evaluate',side_effect=RuntimeError('injected evaluation interruption')):
        with pytest.raises(RuntimeError,match='injected evaluation'):
            run_dynamic(root,pool,method,tmp_path/'runs',dynamic_config=options,diagnostic_only=True)
    output=run_dynamic(root,pool,method,tmp_path/'runs',dynamic_config=options,diagnostic_only=True)
    report=json.loads((output/'_state/completion.json').read_text())
    assert report['resident_training_inputs']==8 and report['optimizer_steps']==6
    assert report['training_draws']==24 and report['unique_labels_accessed']>=8
    assert report['retrain_final'] is True and report['retrain_epochs']==2 and report['retrain_metrics'] is not None
    assert (output/'retrain/eval/global_metrics_denorm.json').exists()
    assert report['best_checkpoint_exposure'] is not None and report['events']
    if method in ('peaks_regression','random_stream'):
        assert report['events'][0]['step']>=options['bootstrap_epochs']*options['steps_per_epoch']
    definition=json.loads((root/'protocol.json').read_text())
    with np.load(root/'mutation_split.npz') as z:holdout=set(np.r_[z['validation'],z['test']])
    access=json.loads((output/'_state/label_access.json').read_text())
    assert not holdout&set(access['revealed_ids'])
    assert (output/'eval/per_synth_test_metrics.csv').exists() and not list(output.rglob('*.npz'))
    assert run_dynamic(root,pool,method,tmp_path/'runs',dynamic_config=options,diagnostic_only=True)==output


def test_hggs_actual_gf_pilot_mgs_canonical_ode_and_resume(tmp_path):
    from budding_yeast_v2.utils.sampling.generation.cohorts import FrozenCohorts
    pool,_=make_pool(tmp_path/'pool',count=32)
    cfg=replace(config(),budgets=(4,5,6),epochs=(1,1,1),warmup=(0,0,0),
                validation_metric='normalized_loss',loss='rel_l2')
    root=prepare_protocol({'mutation':pool,'lhs':pool},tmp_path/'protocol',cfg)
    options=dict(coarse_multiplier=2,neighbors=2,output_sketch=4,mixture=False)
    original=FrozenCohorts.evaluate
    def interrupted(cohorts,predictor,directory,round_index,*args,**kwargs):
        if round_index==1:raise RuntimeError('injected HGGS round-one evaluation interruption')
        return original(cohorts,predictor,directory,round_index,*args,**kwargs)
    with patch.object(FrozenCohorts,'evaluate',interrupted):
        with pytest.raises(RuntimeError,match='HGGS round-one'):
            run_generation(root,'mutation','hggs_projected',tmp_path/'runs',workers=1,bank_size=4,
                query_batch_size=1,hggs_config=options,diagnostic_only=True)
    output=run_generation(root,'mutation','hggs_projected',tmp_path/'runs',workers=1,bank_size=4,
        query_batch_size=1,hggs_config=options,diagnostic_only=True)
    report=json.loads((output/'_state/completion.json').read_text())
    assert report['accepted']==6 and report['newly_accepted']==2
    assert report['hggs_gf']['coarse_labels']==8 and report['hggs_gf']['pilot_training'] is not None
    gf=json.loads((output/'_state/hggs_gf.json').read_text())
    assert len(gf['boundary_ids'])==len(gf['global_residual_ids'])==2
    with np.load(root/'mutation_split.npz') as z:holdout=set(np.r_[z['validation'],z['test']])
    assert not holdout&set(gf['coarse_source_ids'])
    assert (output/'eval/per_synth_test_metrics.csv').exists()
    assert run_generation(root,'mutation','hggs_projected',tmp_path/'runs',workers=1,bank_size=4,
        query_batch_size=1,hggs_config=options,diagnostic_only=True)==output


@pytest.mark.parametrize('method',['eracs_regression','peaks_regression'])
def test_dynamic_periodic_training_resume_restores_resident_rng_and_matching_best(tmp_path,method):
    import pytorch_lightning as pl
    from budding_yeast_v2.utils.training import runner as training_runner
    root=protocol(tmp_path);options=dict(epochs=8,warmup=0,bootstrap_epochs=1,acquisition_epochs=2,steps_per_epoch=1,
        delta=2,stream_batch=4,reference_rows=2,sketch_dim=4,check_every=1,snr_threshold=1e9,omp_group_size=2)
    original=training_runner.make_trainer
    class Interrupt(pl.Callback):
        def on_train_epoch_start(self,trainer,pl_module):
            if trainer.current_epoch==6:
                # A future best must not survive rollback to periodic epoch5.
                model=list((tmp_path/'runs').rglob('stream/model.ckpt'))[0]
                model.write_bytes(b'uncommitted future checkpoint')
                raise RuntimeError('injected training interruption')
    def factory(**kwargs):
        kwargs['callbacks'].append(Interrupt());return original(**kwargs)
    with patch.object(training_runner,'make_trainer',side_effect=factory):
        with pytest.raises(RuntimeError,match='injected training'):
            run_dynamic(root,'mutation',method,tmp_path/'runs',dynamic_config=options,diagnostic_only=True)
    output=run_dynamic(root,'mutation',method,tmp_path/'runs',dynamic_config=options,diagnostic_only=True)
    report=json.loads((output/'_state/completion.json').read_text())
    assert report['optimizer_steps']==8 and report['training_draws']==32
    assert report['resident_training_inputs']==8 and report['best_checkpoint_exposure'] is not None
    assert (output/'stream/model.ckpt').stat().st_size>1000
