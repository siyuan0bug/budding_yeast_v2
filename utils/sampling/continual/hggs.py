"""Pool-backed GF rounds, before switching to fresh MGS simulations."""
import json

import numpy as np

from budding_yeast_v2.data.dataset_archive import atomic_json
from ..baseline.hggs import HGGSConfig
from ..baseline.regression import resolve_criterion
from ..benchmark.protocol import child_seed
from ..benchmark.runner import input_view
from ..generation.hggs_initial import boundary_scores


class RoundGF:
    def __init__(self, directory, cfg, cohorts, inputs, oracle, budgets):
        if len(budgets) != 11:
            raise ValueError('Round HGGS requires ten acquisition rounds (2 boundary, 3 residual, 5 MGS)')
        self.budgets = budgets
        self.inputs = inputs
        self.oracle = oracle
        self.cfg = cfg
        self.path = directory / '_state/hggs_round_gf.json'
        self.rows = cohorts.initial_rows.tolist()
        self.boundary_order = []
        if self.path.exists():
            state = json.loads(self.path.read_text())
            self.rows = state['source_rows']
            self.boundary_order = state['boundary_order']
        quota = budgets[5] - budgets[0]
        remaining = cohorts.pool_anchor_rows
        if len(remaining) < quota:
            raise ValueError('Insufficient eligible GF candidates')
        rng = np.random.default_rng(child_seed(cfg.seed, 'hggs_gf'))
        self.coarse = rng.choice(remaining, min(2 * quota, len(remaining)), replace=False)

    def choose(self, previous, target, predictor):
        stage = self.budgets.index(previous)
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
