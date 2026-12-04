"""Pool-backed GF rounds, before switching to fresh MGS simulations."""
import json

import numpy as np

from budding_yeast_v2.data.dataset_archive import atomic_json
from ..baseline.geometry import gaussian_projection
from ..baseline.hggs import HGGSConfig, gradient_degree
from ..baseline.regression import resolve_criterion
from ..benchmark.protocol import child_seed
from ..benchmark.runner import input_view
from ..generation.hggs_initial import boundary_scores


class RoundGF:
    def __init__(self, directory, cfg, cohorts, inputs, oracle, budgets, *, surrogate_gf=False, shards=None):
        if not surrogate_gf and len(budgets) != 11:
            raise ValueError('Round HGGS requires ten acquisition rounds (2 boundary, 3 residual, 5 MGS)')
        if surrogate_gf and len(budgets) < 3:
            raise ValueError('Surrogate-GF HGGS requires at least 2 acquisition rounds (50% GF + 50% MGS)')
        self.budgets = budgets
        self.inputs = inputs
        self.oracle = oracle
        self.cfg = cfg
        self.surrogate_gf = bool(surrogate_gf)
        self.shards = [np.asarray(s, dtype=int) for s in shards] if shards is not None else None
        self.gf_rounds = max(1, (len(budgets) - 1) // 2) if self.surrogate_gf else 5
        self.gf_end_budget = budgets[self.gf_rounds]
        self.path = directory / '_state/hggs_round_gf.json'
        self.rows = cohorts.initial_rows.tolist()
        self.boundary_order = []
        if self.path.exists():
            state = json.loads(self.path.read_text())
            self.rows = state['source_rows']
            self.boundary_order = state.get('boundary_order', [])
        if self.surrogate_gf:
            self.coarse = None
        else:
            quota = budgets[5] - budgets[0]
            remaining = cohorts.pool_anchor_rows
            if len(remaining) < quota:
                raise ValueError('Insufficient eligible GF candidates')
            rng = np.random.default_rng(child_seed(cfg.seed, 'hggs_gf'))
            self.coarse = rng.choice(remaining, min(2 * quota, len(remaining)), replace=False)

    def choose(self, previous, target, predictor):
        stage = self.budgets.index(previous)
        if self.surrogate_gf:
            return self._choose_surrogate_boundary(stage, previous, target, predictor)
        phase = 'gf_boundary' if stage < 2 else 'gf_residual'
        if len(self.rows) == previous:
            count = target - previous
            if stage < 2:
                if not self.boundary_order:
                    truth = self.oracle.scoring_reader(self.coarse)['data']
                    scores = boundary_scores(input_view(self.inputs, self.coarse), truth,
                        predictor.normalization, HGGSConfig(), self.cfg.seed, predictor.batch_size)
                    self.boundary_order = self.coarse[np.argsort(-scores, kind='stable')].tolist()
                offset = previous - self.budgets[0]
                chosen = self.boundary_order[offset:offset+count]
            else:
                candidates = np.setdiff1d(self.coarse, self.rows)
                criterion = resolve_criterion(predictor)
                scores = []
                for start, prediction in predictor.batches(input_view(self.inputs, candidates)):
                    ids = candidates[start:start+len(prediction)]
                    truth = predictor.normalization.targets(self.oracle.scoring_reader(ids)['data'])
                    loss = criterion.per_sample(prediction, truth.to(prediction.device))
                    scores.extend(loss.detach().cpu().tolist())
                if not np.isfinite(scores).all():
                    raise FloatingPointError('Nonfinite GF residual loss')
                chosen = candidates[np.argsort(-np.asarray(scores), kind='stable')[:count]].tolist()
            self.rows.extend(chosen)
            atomic_json(self.path, dict(source_rows=self.rows, boundary_order=self.boundary_order))
        if len(self.rows) != target:
            raise ValueError('Committed GF rows disagree with the round boundary')
        return dict(phase=phase, source_ids=self.rows[previous:target], feedback_rows=previous)

    def _choose_surrogate_boundary(self, stage, previous, target, predictor):
        """Zero-unseen-label GF boundary filtering using current FNO predicted trajectories."""
        if self.shards is None or stage >= len(self.shards):
            raise ValueError('Surrogate-GF requires per-round candidate shards')
        candidates = self.shards[stage]
        if len(self.rows) == previous:
            count = target - previous
            if len(candidates) < count:
                raise ValueError('Surrogate-GF shard smaller than round quota')
            view = input_view(self.inputs, candidates)
            settings = HGGSConfig()
            seed = child_seed(self.cfg.seed, 'hggs_surrogate_gf', stage)
            output = None
            projection = None
            for start, prediction in predictor.batches(view):
                flat = prediction.detach().cpu().flatten(1).double()
                if output is None:
                    projection = gaussian_projection(flat.shape[1], min(settings.output_sketch, flat.shape[1]), seed)
                    output = np.empty((len(candidates), projection.shape[1]), dtype=np.float64)
                output[start:start + len(flat)] = (flat @ projection.double()).numpy()
            physical = np.column_stack((view.params, view.initial))
            scale = physical.std(0)
            scale[scale < 1e-8] = 1.0
            scores = gradient_degree(
                (physical - physical.mean(0)) / scale,
                output,
                settings.neighbors,
                metric=settings.gradient_metric,
            )
            chosen = candidates[np.argsort(-scores, kind='stable')[:count]].tolist()
            # Reveal ONLY the chosen training rows (zero unseen candidate labels accessed).
            self.oracle.reveal(chosen)
            self.rows.extend(chosen)
            atomic_json(self.path, dict(source_rows=self.rows, surrogate_gf=True))
        if len(self.rows) != target:
            raise ValueError('Committed Surrogate-GF rows disagree with the round boundary')
        return dict(
            phase='gf_surrogate_boundary',
            source_ids=self.rows[previous:target],
            feedback_rows=previous,
            available_candidates=int(len(candidates)),
            zero_unseen_labels=True,
        )
