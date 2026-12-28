"""Loss-guided thinning of fresh canonical proposals at a frozen round boundary."""
from collections import Counter

import numpy as np

from ...evaluation.metrics import channel_reference_scales
from ..contracts import PoolInputs, QueriedTraining
from ..ours.compass_abc.proposal import labeled_feedback, units
from ..ours.compass_lite import GEN, R58, describe, select


class LitePolicy:
    ogas = breed = oed = compass = False

    def __init__(self, name, seed, domain, initial, size):
        if name not in GEN or domain.kind != 'mutation':
            raise ValueError('Lite generation requires the mutation prior')
        self.name, self.seed, self.domain = name, seed, domain
        self.initial, self.size = initial, size
        self.observed = self.prepared_target = self.proposals_this_round = 0
        self.plan, self.details = [], {}

    def _bank(self, weights, rng):
        source = self.domain.prior_domain
        ceiling = max([.5, *weights.values()])
        plan, params, initial, metadata = [], [], [], []
        local, prior = set(), Counter()
        limit = 100 * self.size
        while len(plan) < self.size:
            n = min(self.size - len(plan), limit)
            if not n:
                raise RuntimeError('Insufficient accepted proposals for COMPASS-Lite')
            source.seen = self.domain.seen | local
            items, signatures, view = source.bank(n)
            limit -= n
            self.domain.counts['prior_proposals'] += n
            for c, sig, p, y in zip(items, signatures, view.params, view.initial, strict=True):
                local.update((sig, c.metadata['model_input_key']))
                prior.update(describe(p, c.metadata)[1])
                row = units(c.metadata['pairs'])
                credit = sum(weights.get(u, .5) for u in row) / len(row)
                if rng.random() * ceiling >= credit:
                    continue
                plan.append((c, sig))
                params.append(p)
                initial.append(y)
                metadata.append(dict(c.metadata, _effective_overrides=c.overrides))
        view = PoolInputs(np.arange(self.size), params, initial, tuple(metadata))
        return plan, view, prior

    def refresh(self, inputs, truth, predictor, target):
        n = len(inputs.ids)
        if not self.initial <= n < target <= n + self.size:
            raise ValueError('Invalid Lite generation budgets')
        recipes = {i: m['pairs'] for i, m in zip(inputs.ids, inputs.metadata, strict=True)}
        weights = labeled_feedback(predictor, QueriedTraining(inputs, truth), recipes)
        rng = np.random.default_rng([self.seed, target])
        before = self.domain.counts['prior_proposals']
        plan, view, prior = self._bank(weights, rng)
        scales = channel_reference_scales(truth[:self.initial]).numpy()
        idx, info = select(view, inputs, predictor, scales, prior, target - n,
                           int(rng.integers(2**32)), GEN[self.name],
                           variant='itv' if self.name == R58 else None)
        reserve = rng.permutation(np.setdiff1d(view.ids, idx))
        self.plan = [plan[i] for i in np.concatenate((idx, reserve))]
        self.details = dict(info, legal_proposals=self.domain.counts['prior_proposals'] - before,
                            feedback_source='current_labeled_loss')
        self.observed, self.prepared_target = n, target
        self.proposals_this_round = 0
        # Keep policy checkpoint paths distinct, including all-failed chunks.
        self.domain.next_index += 1

    def propose_chunk(self, count):
        start = self.proposals_this_round
        if not 0 < count <= len(self.plan) - start:
            raise RuntimeError('Frozen Lite reserve exhausted')
        stop = start + count
        candidates, sigs = zip(*self.plan[start:stop])
        self.proposals_this_round = stop
        self.domain.next_index += count
        return list(candidates), list(sigs), dict(method=self.name, cursor=stop)

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if k != 'domain'}

    def load_state_dict(self, state):
        for key in ('name', 'seed', 'size', 'initial'):
            if state[key] != getattr(self, key):
                raise ValueError('Changed COMPASS-Lite recovery configuration')
        if not 0 <= state['proposals_this_round'] <= len(state['plan']) == self.size:
            raise ValueError('Invalid frozen Lite plan')
        for key in ('plan', 'observed', 'prepared_target', 'proposals_this_round', 'details'):
            setattr(self, key, state[key])
