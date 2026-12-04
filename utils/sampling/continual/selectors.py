"""Selection at a frozen model boundary. Return one source ID and loss factor per slot."""
from itertools import chain, islice
import os

import numpy as np

from ..baseline.authors import leverage_steps
from ..baseline.clustering_sensitivity import distribution
from ..baseline.eracs import weighted_omp
from ..baseline.peaks import PEAKSStream, mean_hidden, candidate_scores
from ..baseline.regression import gradient_bank
from ..contracts import PoolInputs
from ..registry import select


WEIGHTED = {'low_rank', 'clustering_sensitivity', 'eracs_regression'}
FIXED_UNIVERSE = {'low_rank', 'clustering_sensitivity', 'lev_input'}


def training_rows(slots, factors):
    """Uniform draws over unique rows estimate the mean weighted slot loss."""
    rows, inverse = np.unique(slots, return_inverse=True)
    weights = np.bincount(inverse, weights=factors) * len(rows) / len(slots)
    return rows, weights


def subset(view, positions):
    return PoolInputs(view.ids[positions], view.params[positions], view.initial[positions])


def gradients(ctx, view):
    return gradient_bank(ctx.predictor, view, ctx.label_reader, dimension=ctx.sketch_dim)


class RoundSelector:
    def __init__(self, method, total_new, seed, directory, *, initial_budget=0):
        self.method = method
        self.total_new = total_new
        self.final_budget = initial_budget + total_new
        self.seed = seed
        self.directory = directory
        self.lev = None

    def choose(self, ctx, count, used):
        rng = np.random.default_rng(ctx.seed)
        if self.method == 'lev_input':
            if self.lev is None:
                x = np.column_stack((ctx.pool.params, ctx.pool.initial))
                scale = x.std(0)
                scale[scale < 1e-8] = 1.
                order = np.random.default_rng(self.seed).permutation(len(x))
                steps = leverage_steps(((x-x.mean(0))/scale)[order], self.total_new,
                                       self.seed, ctx.device)
                self.lev = (ctx.pool.ids[order[i]] for i in chain.from_iterable(steps))
                # Reconstruct the same selector position after a stage-boundary restart.
                for _ in range(used):
                    next(self.lev)
            return list(islice(self.lev, count)), np.ones(count), {}
        if self.method == 'clustering_sensitivity':
            return self.cluster(ctx, count, used, rng)
        if self.method == 'peaks_regression':
            stream = PEAKSStream()
            stream.set_reference(mean_hidden(ctx.predictor, ctx.train.inputs), used)
            rows = []
            batch = ctx.predictor.batch_size
            order = np.random.default_rng(ctx.seed + 1).permutation(len(ctx.pool.ids))
            for start in range(0, len(order), batch):
                view = subset(ctx.pool, order[start:start+batch])
                for row, score in zip(view.ids, candidate_scores(ctx.predictor, view, ctx.label_reader, stream.anchor), strict=True):
                    if stream.decide(score)[0]:
                        rows.append(int(row))
                    if len(rows) == count:
                        return rows, np.ones(count), {'scanned': stream.decisions, 'reference_count': len(ctx.train.inputs.ids),
                            'criterion': type(ctx.predictor.members[0].criterion).__name__, 'scoring': 'loss_hidden_prototype_v1'}
            raise ValueError('PEAKS exhausted the candidate stream before filling the round')
        if self.method == 'eracs_regression':
            indices, weights, details = weighted_omp(gradients(ctx, ctx.pool), count, seed=ctx.seed)
            return ctx.pool.ids[indices], weights, details
        result = select(self.method, ctx, count)
        if self.method == 'low_rank':
            draws = result.diagnostics['draw_ids']
            probability = dict(zip(result.ids, result.probabilities))
            factors = [1 / (len(ctx.pool.ids) * probability[row]) for row in draws]
            return draws, factors, result.diagnostics
        return result.ids, np.ones(count), result.diagnostics

    def cluster(self, ctx, count, used, rng):
        # Appendix C.1 reserves one fifth of the final budget for representatives.
        n_centers = min(self.total_new, max(1, round(self.final_budget / 5)))
        path = self.directory / 'cluster_distribution.npz'
        if not path.exists():
            if used:
                raise ValueError('Missing initial clustering distribution on resume')
            p, centers, _ = distribution(ctx, n_centers)
            if len(centers) != n_centers:
                raise ValueError('Fewer distinct cluster representatives than budgeted')
            centers = rng.permutation(centers)
            p[centers] = 0.
            eligible = np.ones(len(p), dtype=bool)
            eligible[centers] = False
            if p.sum() == 0:
                p = eligible.astype(float)
            if not p.sum():
                raise ValueError('No stochastic sampling domain after reserving representatives')
            tmp = path.with_suffix('.next.npz')
            np.savez(tmp, probabilities=p/p.sum(), centers=centers, ids=ctx.pool.ids)
            os.replace(tmp, path)
        with np.load(path) as data:
            if not np.array_equal(data['ids'], ctx.pool.ids):
                raise ValueError('Clustering universe changed')
            p, centers = data['probabilities'], data['centers']
        before, after = [n*n_centers//self.total_new for n in (used, used+count)]
        reps = centers[before:after]
        # Separate stream from center ordering, including on a retry of round one.
        draws = np.random.default_rng(ctx.seed+1).choice(len(p), count-len(reps), replace=True, p=p)
        factors = np.r_[np.ones(len(reps)), 1/((len(p)-n_centers)*p[draws])]
        return ctx.pool.ids[np.r_[reps, draws]], factors, {'representative_slots': len(reps)}
