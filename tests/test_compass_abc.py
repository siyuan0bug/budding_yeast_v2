from types import SimpleNamespace as NS
import numpy as np
import pytest
from budding_yeast_v2.utils.sampling.ours.compass_abc.proposal import (
    feedback, guided_candidates, units, labeled_feedback, budding_prior)
from budding_yeast_v2.utils.sampling.ours.compass_abc.scoring import score

a, b = [('a','m')], [('b','m')]


def test_order_and_credit():
    assert set(feedback([a,b,a+b],[2,2,99]).values()) == {.5}
    w = feedback([a,b],[3,1])
    assert w[units(a)[0]] == .625 and w[units(b)[0]] == .375
    assert len(units(a+[('a','n')])) == 1
    with pytest.raises(ValueError):
        feedback([a],[np.nan])


def test_active_loss():
    import torch
    train = NS(inputs=NS(ids=[5,2]),trajectories=torch.zeros(2,1,1))
    criterion = NS(per_sample=lambda p,y:(p-y).flatten())
    predictor = NS(members=[NS(criterion=criterion)], normalization=NS(targets=lambda y:y),
                   batches=lambda _: [(0,torch.ones(1,1,1)),(1,torch.zeros(1,1,1))])
    assert labeled_feedback(predictor,train,{5:a,2:b}) == feedback([a,b],[1,0])
    criterion.per_sample = lambda p,y:1-(p-y).flatten()
    assert labeled_feedback(predictor,train,{5:a,2:b}) == feedback([a,b],[0,1])


def test_neutral_and_guards():
    def draw(i):
        return (NS(sample_id=i,is_real=i==3,metadata=dict(pairs=a)),None),None
    prior = budding_prior(NS(kind='mutation',propose=draw),2)
    rows,audit = guided_candidates(prior,{},3,np.random.default_rng(42),
        lambda x:x.sample_id!=4,lambda x:x.sample_id//2,10)
    assert [r.sample_id for r,_ in rows]==[2,5,6]
    assert audit['excluded']==2 and audit['rejected']==0
    with pytest.raises(RuntimeError):
        guided_candidates(prior,{},2,np.random.default_rng(42),lambda _:True,lambda _:1,10)


def test_scores():
    panel = np.array([10,8,7,1])[None,:,None,None]
    peer = np.array([9,5,8,3])[None,:,None,None]
    assert score('A',panel,[2]).item()==2
    assert score('B',panel,[1],peer=peer).item()==3
    assert score('C',panel,[1],previous=panel+5).item()==0
    triple = np.array([10,8,7,9,4])[None,:,None,None]
    assert score('A',triple,[1]).item()==0
    for kind in ['B','C']:
        with pytest.raises(ValueError):
            score(kind,panel,[1])
    with pytest.raises(ValueError):
        score('B',panel,[1],peer=triple)


def test_inference_only_panel(monkeypatch):
    from budding_yeast_v2.utils.sampling.ours.compass_abc import references as ref
    from budding_yeast_v2.data.systems.budding import real_mutants
    monkeypatch.setattr(real_mutants, 'REAL_MUTANTS', None)
    monkeypatch.setattr(ref, 'touch_set', lambda family, mode: {family})
    monkeypatch.setattr(ref, 'PARAM_KEYS', ['mdt', 'a', 'b'])
    monkeypatch.setattr(ref, '_defaults', {'mdt': 90, 'a': 0, 'b': 0})
    def state(row, defaults):
        return np.r_[row.get('a', 0), row.get('b', 0), np.zeros(41)]
    monkeypatch.setattr(ref, 'effective_inputs', state)
    args = (a+b, {'a': 1, 'b': 2}, [90, 1, 2], np.zeros(39))
    panel, reason = ref.build_panel(*args)
    assert reason == 'ok'
    np.testing.assert_array_equal(panel.params, [[90,0,0],[90,1,0],[90,0,2],[90,1,2]])
    assert not panel.params.flags.writeable and not panel.initial.flags.writeable
    assert ref.build_panel(*args[:2], [90, 3, 2], args[3])[1] == 'mismatch'
    for pos, expected in [(-3, 'initial'), (-2, 'controls'), (-1, 'controls')]:
        def incompatible(row, defaults):
            value = state(row, defaults)
            if 'a' in row and 'b' not in row:
                value[pos] = 1
            return value
        monkeypatch.setattr(ref, 'effective_inputs', incompatible)
        assert ref.build_panel(*args) == (None, expected)
