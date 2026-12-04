"""Landmark-loss sampling adapted from Cohen-Addad et al. section 4.2."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.utils.extmath import randomized_svd

from ..contracts import SamplingResult
from .regression import queried_losses


def sensitivity_scores(embedding, *, context):
    # Estimate row leverage in the leading feature subspace.
    rank = min(32, *embedding.shape)
    left, singular, _ = randomized_svd(embedding, n_components=rank, random_state=context.seed)
    active = singular > singular[0] * np.finfo(singular.dtype).eps * max(embedding.shape)
    leverage = np.square(left[:, active].astype(np.float64)).sum(axis=1)
    count = max(1, round(.2 * len(embedding)))
    rng = np.random.default_rng(np.random.SeedSequence(context.seed).spawn(1)[0])
    positive = np.flatnonzero(leverage > 0)
    take = min(count, len(positive))
    landmarks = (rng.choice(positive, take, replace=False, p=leverage[positive]/leverage.sum())
                 if take else np.empty(0, dtype=int))
    if take < count:
        landmarks = np.r_[landmarks, rng.choice(np.flatnonzero(leverage == 0), count-take, replace=False)]
    losses, metric = queried_losses(context, landmarks)
    centers = embedding[landmarks]
    # Use a data-scaled RBF and ridge, with one dense landmark Gram matrix.
    scale = max(2 * centers.var(axis=0, dtype=np.float64).sum(), 1e-12)

    def kernel(rows):
        matrix = cdist(rows, centers, metric='sqeuclidean')
        matrix /= -scale
        return np.exp(matrix, out=matrix)

    gram = np.asfortranarray(kernel(centers))
    gram.flat[::count+1] += 1e-3
    coefficients = cho_solve(cho_factor(gram, lower=True, overwrite_a=True), losses)
    scores = np.empty(len(embedding))
    for start in range(0, len(scores), 256):
        scores[start:start+256] = kernel(embedding[start:start+256]) @ coefficients
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite RBF landmark loss estimate')
    return np.maximum(scores, 0), dict(
        source='Cohen-Addad2026 section 4.2', representation='projected FNO last hidden layer',
        landmark_ids=context.pool.ids[landmarks].tolist(), landmark_loss=metric,
        leverage_rank=rank, ridge=.001, rbf_scale=float(scale), gamma=0., lambda_=0.,
        basis_queries_to_ode=0)


def select(context,budget,name='low_rank'):
    embedding = context.predictor.features(context.pool, context.sketch_dim, latent=True)
    scores, diagnostics = sensitivity_scores(embedding, context=context)
    probability=scores/scores.sum() if scores.sum()>0 else np.full(len(scores),1/len(scores))
    draws=np.random.default_rng(context.seed).choice(len(scores),budget,replace=True,p=probability)
    indices,multiplicity=np.unique(draws,return_counts=True)
    weights=len(indices)*multiplicity/(budget*len(scores)*probability[indices])
    diagnostics.update(task_adaptation=True,draw_slots=int(budget),draw_ids=context.pool.ids[draws].tolist(),
        unique_draw_inputs=len(indices),multiplicity=multiplicity.tolist(),replacement=True,
        weights='native inverse-probability weights for universe mean; duplicate aggregation',
        no_original_relative_loss_preservation_claim=True)
    return SamplingResult(context.pool.ids[indices],weights,probability[indices],diagnostics)
