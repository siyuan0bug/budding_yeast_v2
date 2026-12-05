"""Regressions for failures observed in the full seed42 extension queue."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from budding_yeast_v2.utils.sampling.baseline.authors import leverage
from budding_yeast_v2.utils.sampling.baseline import physics_pre as pre
from budding_yeast_v2.utils.sampling.contracts import PoolInputs
from budding_yeast_v2.utils.sampling.generation.policies import GenerationPolicy
from budding_yeast_v2.utils.sampling.baseline.hggs import HGGSConfig


def test_hggs_refresh_count_survives_multiple_rounds_and_legacy_checkpoint():
    rng=np.random.default_rng(42)
    inputs=PoolInputs(np.arange(8),rng.normal(size=(8,3)),rng.normal(size=(8,2)))
    truth=rng.normal(size=(8,2,10)).astype(np.float32)
    predictor=SimpleNamespace(normalization=SimpleNamespace(targets=torch.as_tensor),
        batches=lambda _:iter([(0,torch.zeros(4,2,10)),(4,torch.zeros(4,2,10))]))
    policy=GenerationPolicy('hggs_projected',inputs,truth,hggs=HGGSConfig(mixture=False))
    policy.refresh(inputs,truth,predictor,target=10)
    assert policy.refreshed_target==10 and policy.controller.cycles==1
    policy.refresh(inputs,truth,predictor,target=10)
    assert policy.controller.cycles==1
    policy.refresh(inputs,truth,predictor,target=12)
    assert policy.refreshed_target==12 and policy.controller.cycles==2
    restored=GenerationPolicy('hggs_projected',inputs,truth,hggs=HGGSConfig(mixture=False))
    restored.load_state_dict(deepcopy(policy.state_dict()))
    restored.refresh(inputs,truth,predictor,target=14)
    assert restored.refreshed_target==14 and restored.controller.cycles==3
    state=deepcopy(restored.state_dict());state['refreshed_target']=torch.zeros(4,2,10)
    with pytest.warns(RuntimeWarning,match='legacy HGGS'):
        restored.load_state_dict(state)
    assert restored.refreshed_target is None
    restored.refresh(inputs,truth,predictor,target=16)
    assert restored.refreshed_target==16


def test_leverage_rank_deficient_blocks_match_direct_ridge_formula():
    x=np.random.default_rng(42).normal(size=(19,28));x[:,4:]*=300
    x[:,0]=0;x[:,1]=1;x[:,2]=x[:,3]
    selected,details=leverage(x,7,42,block_size=19,step_size=2)
    seed=int(np.random.SeedSequence([42,0]).generate_state(1)[0])
    expected=np.random.default_rng(seed).choice(len(x),2,replace=False).tolist()
    while len(expected)<7:
        covariance=x[expected].T@x[expected]/len(expected)+1e-5*np.eye(x.shape[1])
        lower=np.linalg.cholesky(covariance)
        scores=np.square(np.linalg.solve(lower,x.T)).sum(0)
        remaining=np.setdiff1d(np.arange(len(x)),expected)
        expected.extend(remaining[np.argsort(-scores[remaining],kind='stable')[:min(2,7-len(expected))]])
    np.testing.assert_array_equal(selected,expected)
    assert details['linear_algebra_dtype']=='float64'


@pytest.mark.parametrize('budget',[1,7,18,19])
def test_leverage_unique_exact_budget_including_partial_and_singleton_blocks(budget):
    x=np.ones((19,32))
    ids,_=leverage(x,budget,42,block_size=6,step_size=2)
    assert len(ids)==len(set(ids))==budget and (ids<len(x)).all()
    np.testing.assert_array_equal(ids,leverage(x,budget,42,block_size=6,step_size=2)[0])


def test_pre_adaptive_padding_keeps_jumps_excluded_and_records_ids(monkeypatch):
    monkeypatch.setattr(pre,'rhs',lambda y,p,t:torch.zeros_like(y))
    y=np.zeros((1,39,100));y[:,0]=np.arange(100)/100
    # Jump flags every 10 time steps: ±4 plus the stencil covers the horizon.
    y[:,36]=np.arange(100)//10
    scores,details=pre.residual_scores(y,np.ones((1,141)),sample_ids=[96195],return_diagnostics=True)
    expected=.99/210/39
    assert scores[0]==pytest.approx(expected)
    assert details['adaptive_event_padding'][0]['sample_id']==96195
    assert details['adaptive_event_padding'][0]['window']<4
    assert details['minimum_continuous_stencils']>0


def test_pre_distinguishes_no_stencil_and_nonfinite_continuous_rhs(monkeypatch):
    y=np.zeros((1,39,40));y[:,36]=np.arange(40)
    with pytest.raises(ValueError,match='event-free.*sample_ids=\\[17\\]'):
        pre.residual_scores(y,np.ones((1,141)),sample_ids=[17])
    y[:]=0
    monkeypatch.setattr(pre,'rhs',lambda y,p,t:torch.full_like(y,float('inf')))
    with pytest.raises(FloatingPointError,match='nonfinite ODE.*sample_ids=\\[18\\]'):
        pre.residual_scores(y,np.ones((1,141)),sample_ids=[18])


def test_pre_masked_nonfinite_event_is_not_nan_times_zero(monkeypatch):
    y=np.zeros((1,39,100));y[:,0,:50]=2;y[:,0,50:]=1
    def event_rhs(state,p,t):
        result=torch.zeros_like(state);result[:,49,:]=float('nan');return result
    monkeypatch.setattr(pre,'rhs',event_rhs)
    score,details=pre.residual_scores(y,np.ones((1,141)),return_diagnostics=True)
    assert score[0]==0 and details['masked_nonfinite_points']==1


def test_lev_ll_is_norm_scale_invariant_and_independent():
    import sys
    from budding_yeast_v2.utils.sampling.contracts import PoolInputs, QueriedTraining, SamplingContext
    from budding_yeast_v2.utils.sampling.registry import select as registry_select
    rng = np.random.default_rng(7)
    base = rng.normal(size=(24, 16)).astype(np.float32)
    # Inflate half the rows by 500x: unit-normalized lev_ll must be strictly invariant.
    scaled = base.copy()
    scaled[:12] *= 500.0
    pool = PoolInputs(np.arange(24), np.zeros((24, 3), dtype=np.float32), np.zeros((24, 2), dtype=np.float32))
    train = QueriedTraining(pool, np.zeros((24, 2, 4), dtype=np.float32))
    ctx_a = SamplingContext(pool, train, SimpleNamespace(features=lambda p, d, latent: base if latent else None), seed=42, device='cpu', sketch_dim=16)
    ctx_b = SamplingContext(pool, train, SimpleNamespace(features=lambda p, d, latent: scaled if latent else None), seed=42, device='cpu', sketch_dim=16)
    res_a = registry_select('lev_ll', ctx_a, 8)
    res_b = registry_select('lev_ll', ctx_b, 8)
    np.testing.assert_array_equal(res_a.ids, res_b.ids)
    assert res_a.diagnostics['row_l2_normalized'] is True
    assert res_a.diagnostics['regularization'] == pytest.approx(1e-5)
    assert res_a.diagnostics['source']['runtime_reference_dependency'] is False
    assert 'Lev' not in sys.modules


def test_pre_channel_scale_modulation_balances_stiff_species(monkeypatch):
    from budding_yeast_v2.utils.sampling.contracts import PoolInputs, QueriedTraining, SamplingContext
    monkeypatch.setattr(pre, 'rhs', lambda y, p, t: torch.zeros_like(y))
    # Channel 26 has 100x larger derivative slope than channel 1 on both train & candidates.
    t = np.linspace(0.0, 1.0, 40)
    y_train = np.zeros((4, 39, 40), dtype=np.float32)
    y_train[:, 1] = 0.1 * t[None, :]
    y_train[:, 26] = 10.0 * t[None, :]
    y_cand = np.zeros((2, 39, 40), dtype=np.float32)
    # Candidate 0 has 3x anomaly on gentle channel 1; Candidate 1 has 1.2x anomaly on stiff channel 26.
    y_cand[0, 1] = 0.3 * t; y_cand[0, 26] = 10.0 * t
    y_cand[1, 1] = 0.1 * t; y_cand[1, 26] = 12.0 * t
    train_inputs = PoolInputs(np.arange(4), np.ones((4, 141), dtype=np.float32), y_train[:, :, 0])
    cand_inputs = PoolInputs(np.arange(10, 12), np.ones((2, 141), dtype=np.float32), y_cand[:, :, 0])
    def batches(view, *, physical=False):
        data = y_train if view is train_inputs else y_cand
        yield 0, torch.from_numpy(data)
    ctx = SamplingContext(cand_inputs, QueriedTraining(train_inputs, y_train),
                          SimpleNamespace(batches=batches), seed=42, device='cpu')
    res = pre.select(ctx, 1, 'physics_pre_topk')
    # After per-channel modulation, candidate 0 (3x+1x=4) beats candidate 1 (1x+1.2x=2.2).
    assert res.ids.tolist() == [10]
    assert len(res.diagnostics['channel_scale']) == 39
    with pytest.raises(ValueError, match='39D'):
        pre.residual_scores(y_cand, np.ones((2, 141)), channel_scale=np.ones(5))


@pytest.mark.parametrize('opposed,triggered',[(False,False),(True,True)])
def test_eracs_default_threshold_executes_both_real_snr_branches(tmp_path,monkeypatch,opposed,triggered):
    from budding_yeast_v2.utils.sampling.dynamic.callback import DynamicConfig,DynamicSelection
    monkeypatch.setenv('SAMPLING_RESOURCE_DIR',str(tmp_path/'locks'))
    monkeypatch.setenv('SAMPLING_IO_ADMISSION','warn')
    monkeypatch.setenv('SAMPLING_MEMORY_PRESSURE_POLICY','available')
    inputs=PoolInputs(np.arange(10,14),np.ones((4,3)),np.ones((4,2)))
    snapshots=[]
    oracle=SimpleNamespace(store=SimpleNamespace(snapshot=lambda *args,**kwargs:snapshots.append(kwargs)))
    config=DynamicConfig(epochs=3,warmup=0,bootstrap_epochs=0,acquisition_epochs=1,check_every=1,
                         omp_group_size=1,eracs_trigger_mode='paper_snr')
    callback=DynamicSelection(inputs,oracle,[10],2,'eracs_regression',config,42,tmp_path,'cpu',8)
    class Resident:
        rows=[10,11];weights=np.ones(2)
        def set_rows(self,rows,weights):self.rows=list(rows);self.weights=weights
    callback.dataset=Resident()
    full=np.array([[1.,0.],[-1.,0.],[0.,1.],[.5,1.]])
    def gradients(model,rows):
        assert set(rows)<=set(inputs.ids)
        if len(rows)==4:return full
        return full[:2] if opposed else np.array([[1.,0.],[1.01,0.]])
    callback.gradients=gradients
    callback.on_train_epoch_start(SimpleNamespace(current_epoch=1),None)
    event=callback.events[-1];summary=callback.selection_summary()
    assert event['trigger'] is triggered and event['threshold']==.1
    assert summary['actual_reselections']==int(triggered)
    assert summary['omp_mechanism_exercised'] is triggered
    assert len(snapshots)==int(triggered)
    assert len(set(callback.dataset.rows))==2 and np.isfinite(callback.dataset.weights).all()


def test_eracs_official_cv_warmup_threshold_and_consecutive_trigger(tmp_path,monkeypatch):
    from budding_yeast_v2.utils.sampling.dynamic.callback import DynamicConfig,DynamicSelection
    monkeypatch.setenv('SAMPLING_RESOURCE_DIR',str(tmp_path/'locks'))
    monkeypatch.setenv('SAMPLING_IO_ADMISSION','warn')
    monkeypatch.setenv('SAMPLING_MEMORY_PRESSURE_POLICY','available')
    inputs=PoolInputs(np.arange(10,14),np.ones((4,3)),np.ones((4,2)))
    snapshots=[]
    oracle=SimpleNamespace(store=SimpleNamespace(snapshot=lambda *args,**kwargs:snapshots.append(kwargs)))
    config=DynamicConfig(epochs=10,warmup=0,bootstrap_epochs=0,acquisition_epochs=5,omp_group_size=1,
                         eracs_trigger_mode='official_cv',eracs_check_every=1,
                         eracs_initial_select_epoch=2,eracs_cv_warmup_end=3,eracs_cv_consecutive=2)
    assert DynamicConfig(epochs=300).eracs_schedule()==(20,120)
    assert DynamicConfig(epochs=200).eracs_schedule()==(13,80)
    callback=DynamicSelection(inputs,oracle,[10],2,'eracs_regression',config,42,tmp_path,'cpu',8)
    class Resident:
        rows=[10,11];weights=np.ones(2)
        def set_rows(self,rows,weights):self.rows=list(rows);self.weights=weights
    callback.dataset=Resident()
    full=np.array([[1.,0.],[-1.,0.],[0.,1.],[.5,1.]])
    low_cv=np.array([[1.,1.],[1.01,1.01]])
    high_cv=np.array([[1.,0.],[-1.,0.]])
    by_epoch={2:low_cv,3:low_cv,4:high_cv,5:low_cv,6:high_cv,7:high_cv}
    current_ep=[0]
    def gradients(model,rows):
        if len(rows)==4:return full
        return by_epoch[current_ep[0]]
    callback.gradients=gradients
    for ep in range(1,8):
        current_ep[0]=ep
        callback.on_train_epoch_start(SimpleNamespace(current_epoch=ep),None)
    # Epoch 1 skipped (<2); Epoch 2 initial OMP; Epoch 3 locks threshold;
    # Epoch 4 high (count=1); Epoch 5 low resets (count=0); Epoch 6 high (count=1); Epoch 7 high (count=2 -> triggers OMP).
    by_ev={e['epoch']:e for e in callback.events}
    assert 1 not in by_ev
    assert by_ev[2]['reason']=='initial_omp' and by_ev[2]['trigger'] is True
    assert by_ev[3]['trigger'] is False and by_ev[3]['threshold'] is not None
    assert by_ev[4]['trigger'] is False and by_ev[4]['cv_count']==1
    assert by_ev[5]['trigger'] is False and by_ev[5]['cv_count']==0
    assert by_ev[6]['trigger'] is False and by_ev[6]['cv_count']==1
    assert by_ev[7]['reason']=='cv_exceeded' and by_ev[7]['trigger'] is True and by_ev[7]['cv_count']==0
    assert callback.selection_summary()['actual_reselections']==2 and len(snapshots)==2
