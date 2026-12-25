"""HGGS author-code variant for vector trajectories, independent of legacy HGGS.

Reference: hengrao02/HGGS OnlineSamplingTools/dataloader.py, Online_Sampling/
Ada_Gradient_init.py and Sampling_Algorithm/genetic_T3.py. No runtime author imports.
"""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.mixture import GaussianMixture
import torch


HGGS_DISTANCE = {'hggs_full_z': 'zscore', 'hggs_full': 'raw'}


def gf_budgets(coarse_count):
    """Retain 20% boundary, then 30% residuals in five additions."""
    boundary = coarse_count // 5
    retained = coarse_count // 2
    if retained - boundary < 5:
        raise ValueError('HGGS full needs five nonempty residual additions')
    return tuple(boundary + (retained - boundary) * i // 5 for i in range(6))


def gf_plan(initial_count):
    """Retain half the coarse bank to match the common main-model start."""
    coarse = 2 * int(initial_count)
    return coarse, gf_budgets(coarse)


def boundary_scores(params, truth, normalization, batch_size, *, distance_mode="raw"):
    """Sum five ||dy|| / ||dx|| terms. Use every channel/time, no sketch."""
    x = np.asarray(params, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(truth) or len(x) < 6:
        raise ValueError('Invalid HGGS coarse bank')
    if distance_mode == 'zscore':
        # Only the training-side GF coarse bank. Both neighbor search and
        # the gradient denominator use this metric. Leave physical inputs intact.
        scale = x.std(axis=0)
        x = (x - x.mean(axis=0)) / np.where(scale > 0, scale, 1.)
    elif distance_mode != 'raw':
        raise ValueError('Unknown HGGS distance mode')
    tree = cKDTree(x)
    scores = np.empty(len(x))
    for start in range(0, len(x), batch_size):
        rows = slice(start, start + batch_size)
        distance, neighbors = tree.query(x[rows], k=6)
        if np.any(distance[:, 1] <= 0):
            raise ValueError('Identical parameter rows in HGGS coarse bank')
        y = normalization.targets(truth[rows]).double().flatten(1)
        score = np.zeros(len(y))
        for k in range(1, 6):
            other = normalization.targets(truth[neighbors[:, k]]).double().flatten(1)
            score += torch.linalg.vector_norm(y - other, dim=1).numpy() / distance[:, k]
        scores[rows] = score
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite HGGS boundary score')
    return scores


def residual_norms(predictor, view, read_targets):
    """Author gradient proxy ||2*(prediction-target)|| in normalized output space."""
    scores = np.full(len(view.ids), np.nan)
    for start, prediction in predictor.batches(view):
        section = slice(start, start + len(prediction))
        target = predictor.normalization.targets(read_targets(section))
        diff = prediction.detach().cpu() - target
        scores[section] = 2 * torch.linalg.vector_norm(diff.flatten(1), dim=1).numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError('Invalid HGGS residuals')
    return scores


class GeneticMGS:
    """Gene_T3_Thread stages A (large-large) and D (large-middle)."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.cycles = 0
        self.inputs = self.high = self.middle = self.stratification = None

    def refresh(self, params, residuals):
        self.inputs = np.asarray(params, dtype=np.float64)
        scores = np.asarray(residuals, dtype=np.float64)
        if (scores.shape != (len(self.inputs),) or len(scores) < 3 or
                not np.isfinite(scores).all() or (scores < 0).any()):
            raise ValueError('Invalid HGGS stratification data')
        total = scores.sum()
        # The author normalizes before fitting sklearn's default three-component GMM.
        # At large N it may collapse. Preserve the published 10%/80%/10% fallback.
        if total > 0 and len(np.unique(scores)) >= 3:
            weights = (scores / total)[:, None]
            gmm = GaussianMixture(n_components=3, random_state=int(self.rng.integers(2**31)))
            labels = gmm.fit(weights).predict(weights)
            _, mid, high = np.argsort(gmm.means_[:, 0])
            self.high = np.flatnonzero(labels == high)
            self.middle = np.flatnonzero(labels == mid)
        else:
            self.high = self.middle = np.empty(0, dtype=int)
        self.stratification = 'gmm'
        if len(self.high) < 2 or not len(self.middle):
            order = np.argsort(scores, kind='stable')
            cut = len(order) // 10
            upper = len(order) - max(2, cut)
            self.high, self.middle = order[upper:], order[cut:upper]
            self.stratification = 'rank_10_80_10'
        self.cycles += 1

    def draw(self, count, stage):
        if stage not in ('A', 'D') or not self.cycles:
            raise ValueError('HGGS requires residual strata and stage A or D')
        if stage == 'A':
            pairs = np.stack([self.rng.choice(self.high, 2, replace=False) for _ in range(count)])
        else:
            pairs = np.column_stack((self.rng.choice(self.high, count), self.rng.choice(self.middle, count)))
        a, b = self.inputs[pairs[:, 0]], self.inputs[pairs[:, 1]]
        return self.rng.uniform(np.minimum(a, b), np.maximum(a, b)), pairs

    def state_dict(self):
        return dict(cycles=self.cycles, rng=self.rng.bit_generator.state, inputs=self.inputs,
                    high=self.high, middle=self.middle, stratification=self.stratification)

    def load_state_dict(self, state):
        for name in ('cycles', 'inputs', 'high', 'middle', 'stratification'):
            setattr(self, name, state[name])
        self.rng.bit_generator.state = state['rng']
