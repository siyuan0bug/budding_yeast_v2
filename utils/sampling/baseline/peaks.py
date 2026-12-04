"""PEAKS regression adaptation using active trajectory loss and a global hidden prototype."""
from bisect import insort,bisect_left,bisect_right
import numpy as np
import torch

from .regression import resolve_criterion


def mean_hidden(predictor, inputs):
    """Accumulate all reference embeddings without materializing the feature bank."""
    total = None
    for _, hidden in predictor.batches(inputs, latent=True):
        batch_sum = hidden.flatten(1).sum(0, dtype=torch.float64)
        if total is None:
            total = batch_sum
        else:
            total += batch_sum
    if total is None:
        raise ValueError('PEAKS requires at least one reference trajectory')
    return (total / len(inputs.ids)).numpy()


def candidate_scores(predictor, view, label_reader, anchor):
    criterion = resolve_criterion(predictor)
    if criterion is None:
        raise ValueError('PEAKS requires the active training criterion to implement per_sample')
    anchor_t = torch.as_tensor(anchor, dtype=torch.float64)
    if callable(getattr(predictor, 'batches_with_latent', None)):
        batch_iter = predictor.batches_with_latent(view)
    else:
        def _paired():
            for (start, hidden), (offset, prediction) in zip(
                predictor.batches(view, latent=True), predictor.batches(view), strict=True
            ):
                if start != offset or len(hidden) != len(prediction):
                    raise ValueError('Misaligned PEAKS features and predictions')
                yield start, prediction, hidden
        batch_iter = _paired()
    for start, prediction, hidden in batch_iter:
        ids = view.ids[start:start + len(hidden)]
        prediction = prediction.to(predictor.device)
        target = predictor.normalization.targets(label_reader(ids)['data']).to(prediction.device)
        with torch.no_grad():
            losses = criterion.per_sample(prediction, target)
        if losses.shape != (len(ids),):
            raise ValueError('PEAKS requires one training loss per trajectory')
        similarity = hidden.flatten(1).double() @ anchor_t
        yield from (losses.detach().cpu() * similarity).tolist()


class PEAKSStream:
    def __init__(self,selection_percent=10.,refresh=500,cache_capacity=20000):
        if not 0<selection_percent<=100 or min(refresh,cache_capacity)<1:raise ValueError('Invalid PEAKS stream settings')
        self.percent=float(selection_percent);self.refresh=int(refresh);self.capacity=int(cache_capacity)
        self.cache=[];self.history=[];self.anchor=None;self.decisions=0;self.accepted=0;self.refreshes=0

    def set_reference(self,prototype,step):
        g=np.asarray(prototype,dtype=np.float64)
        if g.ndim!=1 or not len(g) or not np.isfinite(g).all():raise ValueError('Invalid PEAKS reference prototype')
        self.anchor=g.copy();self.cache=[];self.history=[];self.refreshes+=1;self.reference_step=int(step)

    def decide(self,score):
        if self.anchor is None:raise RuntimeError('PEAKS reference has not been refreshed')
        score=float(score)
        if not np.isfinite(score):raise FloatingPointError('Nonfinite PEAKS influence')
        if len(self.history)==self.capacity:
            oldest=self.history.pop(0);self.cache.pop(bisect_left(self.cache,oldest))
        self.history.append(score);insort(self.cache,score)
        # scipy.stats.percentileofscore(kind='rank'), with current score included.
        left,right=bisect_left(self.cache,score),bisect_right(self.cache,score)
        percentile=50.*(left+right+1)/len(self.cache)
        accept=percentile>=100.-self.percent
        self.decisions+=1;self.accepted+=int(accept)
        return accept,dict(score=score,percentile=percentile)

    def state_dict(self):return dict(self.__dict__, scoring='loss_hidden_prototype_v1')
    def load_state_dict(self,state):
        self.__dict__.update({k:v for k,v in state.items() if k != 'scoring'})
        if state.get('scoring') != 'loss_hidden_prototype_v1':
            self.anchor=None
            self.cache=[]
            self.history=[]
