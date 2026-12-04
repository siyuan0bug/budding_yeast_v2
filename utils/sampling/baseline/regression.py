"""Exact per-example FNO output-head gradients and criterion loss helpers for trajectory regression.

No classification pseudo-labels, physical basis queries or held-out data. The
head derivative is verified against autograd and automatically adapts to the
active training criterion; optional sketches are explicit.
"""
import numpy as np
import torch

from ..contracts import PoolInputs
from .geometry import gaussian_projection
from budding_yeast_v2.utils.experiments.logging import log_event
from budding_yeast_v2.utils.training.losses import RelativeL2Loss, SafeRelativeL2Loss


def resolve_criterion(predictor_or_model):
    model = predictor_or_model.members[0] if getattr(predictor_or_model, 'members', None) else predictor_or_model
    criterion = getattr(model, 'criterion', None)
    if criterion is not None and callable(getattr(criterion, 'per_sample', None)):
        return criterion
    return None


def criterion_per_sample(predictor_or_model, prediction, target):
    """Per-sample loss matching the active training criterion (MSE fallback for bare backbones)."""
    criterion = resolve_criterion(predictor_or_model)
    if criterion is not None:
        return criterion.per_sample(prediction, target), type(criterion).__name__
    return (prediction - target).square().flatten(1).mean(1), 'MSE'


def queried_losses(context, positions):
    """Evaluate only the selected training-side representatives in predictor batches."""
    if context.label_reader is None:
        raise PermissionError('Representative losses require training-side labels')
    pool = context.pool
    view = PoolInputs(pool.ids[positions], pool.params[positions], pool.initial[positions])
    losses = []
    for start, predictions in context.predictor.batches(view):
        rows = view.ids[start:start + len(predictions)]
        targets = context.predictor.normalization.targets(context.label_reader(rows)['data'])
        values, metric = criterion_per_sample(context.predictor, predictions, targets)
        losses.append(values.detach().cpu().numpy())
    return np.concatenate(losses), metric


def relative_head_gradients(prediction, target, hidden, eps=.01):
    if prediction.shape!=target.shape or prediction.shape[::2]!=(hidden.shape[0],hidden.shape[2]):
        raise ValueError('Misaligned regression head tensors')
    error=prediction.double()-target.double()
    denominator=torch.hypot(torch.linalg.vector_norm(target.double(),dim=-1),target.new_tensor(eps).double())
    length=torch.linalg.vector_norm(error,dim=-1)
    derivative=torch.where(length[...,None]>0,
        error/(length.clamp_min(1e-300)*denominator)[...,None],0.)/prediction.shape[1]
    weight=torch.einsum('bct,bht->bch',derivative,hidden.double())
    bias=derivative.sum(-1)
    gradients=torch.cat((weight.flatten(1),bias),1)
    if not torch.isfinite(gradients).all():raise FloatingPointError('Nonfinite regression head gradient')
    return gradients


def criterion_head_gradients(prediction, target, hidden, criterion=None, eps=.01):
    """Exact per-example output-head gradients for any per-sample training criterion."""
    if prediction.shape!=target.shape or prediction.shape[::2]!=(hidden.shape[0],hidden.shape[2]):
        raise ValueError('Misaligned regression head tensors')
    if criterion is None or isinstance(criterion,(RelativeL2Loss,SafeRelativeL2Loss)):
        effective_eps=float(criterion.eps) if criterion is not None else float(eps)
        return relative_head_gradients(prediction,target,hidden,eps=effective_eps)
    if not callable(getattr(criterion,'per_sample',None)):
        raise ValueError(f'{type(criterion).__name__} must implement per_sample(pred, target) for gradient selection')
    with torch.enable_grad():
        pred_req=prediction.detach().double().requires_grad_(True)
        loss_vec=criterion.per_sample(pred_req,target.detach().double())
        derivative=torch.autograd.grad(loss_vec.sum(),pred_req)[0].double()
    weight=torch.einsum('bct,bht->bch',derivative,hidden.double())
    bias=derivative.sum(-1)
    gradients=torch.cat((weight.flatten(1),bias),1)
    if not torch.isfinite(gradients).all():raise FloatingPointError('Nonfinite regression head gradient')
    return gradients


def gradient_bank(predictor, inputs, label_reader, *, dimension=128, eps=None, criterion=None):
    if label_reader is None:raise PermissionError('Regression gradient selection requires authorized training-side truth')
    model=predictor.members[0];backbone=getattr(model,'model',model)
    if not hasattr(backbone,'project') or not isinstance(backbone.project[-1],torch.nn.Conv1d):
        raise ValueError('The current regression gradient adapter requires the FNO linear output head')
    active_criterion=criterion if criterion is not None else resolve_criterion(model)
    effective_eps=.01 if eps is None else float(eps)
    output=None;projection=None;training=model.training;model.eval()
    try:
        for start in range(0,len(inputs.ids),predictor.batch_size):
            stop=min(start+predictor.batch_size,len(inputs.ids));rows=inputs.ids[start:stop]
            truth=label_reader(rows)['data']
            x,p=predictor.normalization.encode(inputs.params[start:stop],inputs.initial[start:stop],predictor.steps)
            with torch.no_grad():
                prediction,hidden=backbone(x.to(predictor.device),p.to(predictor.device),return_features=True)
                target=predictor.normalization.targets(truth).to(prediction.device)
                full=criterion_head_gradients(prediction,target,hidden,
                    criterion=active_criterion,eps=effective_eps).cpu().float()
            if output is None:
                width=min(dimension,full.shape[1]) if dimension else full.shape[1]
                output=np.empty((len(inputs.ids),width),np.float64)
                if width<full.shape[1]:projection=gaussian_projection(full.shape[1],width,predictor.sketch_seed)
            output[start:stop]=(full if projection is None else full@projection).numpy()
            if len(inputs.ids)>=1024 and (start==0 or stop==len(inputs.ids) or stop//8192!=start//8192):
                log_event('PROGRESS','regression gradient features',completed=stop,total=len(inputs.ids),dimension=output.shape[1])
    finally:model.train(training)
    if output is None:raise ValueError('Empty gradient candidate bank')
    return output


def subset(inputs,indices):
    indices=np.asarray(indices,dtype=np.int64)
    return PoolInputs(inputs.ids[indices],inputs.params[indices],inputs.initial[indices])
