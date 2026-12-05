"""Landmark-loss sampling adapted from Cohen-Addad et al. section 4.2."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.utils.extmath import randomized_svd
import torch

from ..contracts import SamplingResult
from .regression import queried_losses


def _rbf_krr_scores(embedding, centers, losses, scale, ridge, device):
    """Exact float64 RBF kernel ridge regression accelerated on GPU (or BLAS GEMM on CPU)."""
    count = len(centers)
    use_cuda = str(device).startswith('cuda') and torch.cuda.is_available()
    if use_cuda:
        dev = torch.device(device)
        try:
            c_g = torch.as_tensor(np.ascontiguousarray(centers, dtype=np.float64), device=dev)
            c_norm2 = (c_g * c_g).sum(dim=1)
            gram = torch.empty((count, count), device=dev, dtype=torch.float64)
            torch.mm(c_g, c_g.T, out=gram)
            gram.mul_(-2.0)
            gram.add_(c_norm2[:, None])
            gram.add_(c_norm2[None, :])
            gram.clamp_min_(0.0)
            gram.div_(-scale).exp_()
            gram.diagonal().add_(ridge)
            chol = torch.linalg.cholesky(gram)
            del gram
            rhs = torch.as_tensor(np.asarray(losses, dtype=np.float64), device=dev)[:, None]
            coefficients = torch.cholesky_solve(rhs, chol).squeeze(1)
            del chol, rhs
            scores = np.empty(len(embedding), dtype=np.float64)
            chunk = 2048
            for start in range(0, len(embedding), chunk):
                stop = min(start + chunk, len(embedding))
                xb = torch.as_tensor(np.ascontiguousarray(embedding[start:stop], dtype=np.float64), device=dev)
                xb_norm2 = (xb * xb).sum(dim=1)
                k = torch.mm(xb, c_g.T)
                k.mul_(-2.0)
                k.add_(xb_norm2[:, None])
                k.add_(c_norm2[None, :])
                k.clamp_min_(0.0)
                k.div_(-scale).exp_()
                scores[start:stop] = (k @ coefficients).cpu().numpy()
                del xb, xb_norm2, k
            del c_g, c_norm2, coefficients
            torch.cuda.empty_cache()
            return scores
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    # Exact float64 BLAS GEMM fallback on CPU (much faster than single-threaded scipy.cdist).
    c64 = np.ascontiguousarray(centers, dtype=np.float64)
    c_norm2 = np.einsum('ij,ij->i', c64, c64)
    gram = np.asfortranarray(c64 @ c64.T)
    gram *= -2.0
    gram += c_norm2[:, None]
    gram += c_norm2[None, :]
    np.maximum(gram, 0.0, out=gram)
    gram /= -scale
    np.exp(gram, out=gram)
    gram.flat[::count + 1] += ridge
    coefficients = cho_solve(cho_factor(gram, lower=True, overwrite_a=True), np.asarray(losses, dtype=np.float64))
    del gram
    scores = np.empty(len(embedding), dtype=np.float64)
    chunk = 1024
    for start in range(0, len(embedding), chunk):
        stop = min(start + chunk, len(embedding))
        xb = np.ascontiguousarray(embedding[start:stop], dtype=np.float64)
        xb_norm2 = np.einsum('ij,ij->i', xb, xb)
        k = xb @ c64.T
        k *= -2.0
        k += xb_norm2[:, None]
        k += c_norm2[None, :]
        np.maximum(k, 0.0, out=k)
        k /= -scale
        np.exp(k, out=k)
        scores[start:stop] = k @ coefficients
    return scores


def sensitivity_scores(embedding, *, context, landmark_count=None):
    # Estimate row leverage in the leading feature subspace.
    rank = min(32, *embedding.shape)
    left, singular, right_t = randomized_svd(embedding, n_components=rank, random_state=context.seed)
    active = singular > singular[0] * np.finfo(singular.dtype).eps * max(embedding.shape)
    leverage = np.square(left[:, active].astype(np.float64)).sum(axis=1)
    if landmark_count is None:
        count = max(1, round(.2 * len(embedding)))
    else:
        count = min(len(embedding), max(1, int(landmark_count)))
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
    ridge = 1e-3
    device = getattr(context, 'device', 'cpu')
    scores = _rbf_krr_scores(embedding, centers, losses, scale, ridge, device)
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite RBF landmark loss estimate')
    krr_pos = np.maximum(scores, 0.0)
    # Cohen-Addad2026 Algorithm 1 & section 4.2.1: keep orthogonal residual
    # penalty lambda * ||x - Proj_V(x)||_2^2 outside the rank-r SVD subspace.
    x64 = np.asarray(embedding, dtype=np.float64)
    basis = right_t[active].astype(np.float64)
    residual = x64 - (x64 @ basis.T) @ basis
    resid_sq = np.einsum('ij,ij->i', residual, residual)
    x_scale = float(np.mean(np.einsum('ij,ij->i', x64, x64))) if len(x64) else 0.0
    pos_resid = resid_sq[resid_sq > 1e-12 * max(x_scale, 1.0)]
    pos_krr = krr_pos[krr_pos > 0.0]
    lambda_ratio = 0.5
    if len(pos_resid) and len(pos_krr):
        lambda_ = float(lambda_ratio * np.median(pos_krr) / np.median(pos_resid))
    elif len(pos_resid) and np.any(losses > 0.0):
        lambda_ = float(lambda_ratio * np.median(losses[losses > 0.0]) / np.median(pos_resid))
    else:
        lambda_ = 0.0
    combined = krr_pos + lambda_ * resid_sq
    return combined, dict(
        source='Cohen-Addad2026 section 4.2.1 (KRR + orthogonal subspace residual)',
        representation='projected FNO last hidden layer',
        landmark_ids=context.pool.ids[landmarks].tolist(), landmark_positions=landmarks.tolist(),
        landmark_loss=metric, leverage_rank=rank, ridge=ridge, rbf_scale=float(scale),
        gamma=0., lambda_=lambda_, orthogonal_residual_ratio=lambda_ratio if lambda_ > 0.0 else 0.0,
        orthogonal_residual_median=float(np.median(resid_sq)) if len(resid_sq) else 0.0,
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
