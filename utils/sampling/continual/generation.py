"""Round-controlled query synthesis with frozen feedback and recoverable ODE chunks."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os

import numpy as np
import torch

from budding_yeast_v2.data.dataset_archive import TrajectoryStore, file_sha256
from budding_yeast_v2.utils.experiments.resources import resource_slot
from ..baseline.ogas import ConditionalOGAS, OGASConfig
from ..baseline.regression import criterion_per_sample
from ..benchmark.protocol import child_seed, effective_signatures
from ..contracts import QueriedTraining
from ..generation.async_queries import query_costs
from ..generation.domain import FrozenBuddingDomain, feature_inputs, project_legal_targets
from ..generation.policies import GenerationPolicy
from ..generation.runner import _acquire, _view, worker_lifecycle
from ..generation.storage import GeneratedTrainingStore

GENERATORS = {'hggs_gf_mgs', 'hggs_mgs', 'ogas_round', 'oed_temporal', 'random_generate'}


class FrozenPolicy(GenerationPolicy):
    def __init__(self, name, initial, truth, seed, device, domain, bank_size):
        base = {'hggs_gf_mgs': 'hggs_projected', 'hggs_mgs': 'hggs_projected', 'ogas_round': 'random_generate'}.get(name, name)
        super().__init__(base, initial, truth, seed, device=device)
        self.domain = domain
        self.bank_size = bank_size
        self.reference_flags = [True] * len(initial.ids)
        self.ogas = name == 'ogas_round'
        if self.ogas:
            # Published OGAS breeder configuration: model_dim and nn_updates.
            config = OGASConfig(width=1024, updates=100)
            self.controller = ConditionalOGAS(feature_inputs(initial), seed, config, device)
        self.proposals_this_round = 0
        self.observed = len(initial.ids)
        self.prepared_target = None

    def refresh(self, inputs, truth, predictor, target=None):
        if self.prepared_target == target:
            return
        if self.name == 'oed_temporal' and len(inputs.ids) > self.observed:
            from .selectors import subset
            new = slice(self.observed, None)
            super().observe(subset(inputs, new), truth[new])
        elif self.ogas:
            signal = []
            for start, prediction in predictor.batches(inputs):
                y = predictor.normalization.targets(truth[start:start+len(prediction)])
                value, _ = criterion_per_sample(predictor, prediction, y.to(prediction.device))
                signal.extend(value.detach().cpu().tolist())
            # Bound the retained buffer without privileging the last source rows.
            order = self.rng.permutation(len(signal))
            self.controller.observe(feature_inputs(inputs)[order], np.asarray(signal)[order],
                                    is_reference=np.asarray(self.reference_flags, dtype=bool)[order])
            _, _, reference = self.domain.bank(self.bank_size)
            self.controller.train_cycle(feature_inputs(reference))
        else:
            super().refresh(inputs, truth, predictor, target)
        self.proposals_this_round = 0
        self.prepared_target = target
        self.observed = len(inputs.ids)

    def select(self, bank, count):
        if not self.ogas:
            return super().select(bank, count)
        x = feature_inputs(bank)
        fraction = min(3, self.controller.cycles-1) / 3 * (1-self.controller.config.exploration)
        # Cumulative floors give the requested ratio across solver microbatches.
        offset = self.proposals_this_round
        self.proposals_this_round += count
        guided = int(np.floor((offset+count)*fraction + 1e-10)) - int(np.floor(offset*fraction + 1e-10))
        indices = np.array([], dtype=int)
        if guided:
            targets, _ = self.controller.sample_targets(guided, x, exploration=False)
            indices = project_legal_targets(targets, x, self.controller.mean, self.controller.scale)
        available = np.setdiff1d(np.arange(len(x)), indices)
        ids = np.r_[indices, self.rng.choice(available, count-guided, replace=False)]
        flags = np.arange(count) >= guided
        order = self.rng.permutation(count)
        return ids[order], dict(reference_flags=flags[order].tolist(), guided_queries=guided,
                                target_fraction=fraction)

    def state_dict(self):
        return dict(super().state_dict(), observed=self.observed, prepared_target=self.prepared_target,
                    reference_flags=self.reference_flags, proposals_this_round=self.proposals_this_round)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.observed = state['observed']
        self.prepared_target = state['prepared_target']
        self.reference_flags = list(state['reference_flags'])
        self.proposals_this_round = state['proposals_this_round']


class GeneratedRounds:
    def __init__(self, directory, cfg, method, cohorts, pool, lhs_config, device, workers, gf=None):
        self.directory = directory
        self.workers = workers
        self.bank_size = 512
        path = directory / '_state/generation.json'
        state = json.loads(path.read_text()) if path.exists() else {}
        self.gf = gf
        self.store = GeneratedTrainingStore(cohorts.source.path, gf.rows if gf else cohorts.initial_rows,
            directory/'data', pool, cfg.seed, chunks=state.get('chunks', ()),
            generation_metadata=dict(method=method, schedule='continual_rounds'))
        initial = cohorts.initial_inputs
        previous = state.get('domain', {})
        self.domain = FrozenBuddingDomain(pool, child_seed(cfg.seed, 'generated_proposals'),
            directory/'_state/proposals', lhs_config=lhs_config, forbidden=cohorts.forbidden,
            seen=previous.get('seen', effective_signatures(initial.params, initial.initial)),
            next_index=previous.get('next_index', 0))
        self.policy = FrozenPolicy(method, initial, self.store.initial['data'][:len(initial.ids)],
            child_seed(cfg.seed, 'generation_policy'), device, self.domain, self.bank_size)
        if gf:
            self.domain.seen.update(effective_signatures(self.store.initial['params'], self.store.initial['y_init']))
        if state:
            if self.domain.sources != previous['sources'] or file_sha256(state['policy_path']) != state['policy_sha256']:
                raise ValueError('Generated round recovery identity changed')
            self.domain.counts.update(previous['counts'])
            self.policy.load_state_dict(torch.load(state['policy_path'], map_location=device, weights_only=False))

    def costs(self):
        costs = query_costs(self.directory / '_state/ode_attempts.jsonl')
        costs['proposal_counts'] = dict(self.domain.counts)
        if self.policy.ogas:
            controller = self.policy.controller
            costs.update(ddpm_updates=controller.cycles*controller.config.updates,
                         discriminator_updates=controller.cycles*controller.config.updates,
                         guided_successes=self.policy.reference_flags.count(False))
        return costs

    def training(self, count):
        if count > self.store.count:
            raise ValueError('Missing committed generated rows')
        return QueriedTraining(_view(self.store, count=count), self.store.array('data')[:count])

    def acquire(self, previous, target, predictor):
        if self.gf and target <= self.gf.budgets[5]:
            with resource_slot('scoring', 'HGGS GF pool selection'):
                details = self.gf.choose(previous, target, predictor)
            self.store = GeneratedTrainingStore(self.store.source.path, self.gf.rows, self.store.directory,
                self.store.kind, self.store.seed, generation_metadata=self.store.generation_metadata)
            self.domain.seen.update(effective_signatures(self.store.initial['params'], self.store.initial['y_init']))
            return np.arange(previous, target), np.ones(target-previous), details
        if not previous <= self.store.count <= target:
            raise ValueError('Generated round progress disagrees with stage boundary')
        if self.store.count < target:
            # Any partial-round resume must reuse the previously frozen policy.
            if self.store.count > previous and self.policy.prepared_target != target:
                raise ValueError('Partial generated round has no matching frozen policy')
            if self.policy.prepared_target != target:
                previous_training = self.training(previous)
                with resource_slot('scoring', 'prepare frozen round proposals'):
                    self.policy.refresh(previous_training.inputs, previous_training.trajectories, predictor, target)
            with ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context('spawn'),
                    initializer=worker_lifecycle, initargs=(os.getpid(),)) as executor:
                _acquire(target, self.domain, self.store, self.policy, predictor, executor, self.directory,
                         bank_size=self.bank_size, query_batch_size=32, max_attempts_mult=30,
                         frozen_feedback=True)
        details = dict(feedback_rows=previous)
        if self.gf:
            details['phase'] = 'mgs'
        if self.policy.ogas:
            guided = np.count_nonzero(~np.asarray(self.policy.reference_flags[previous:target], dtype=bool))
            details.update(guided_successes=int(guided), guided_fraction=guided/(target-previous),
                           ddpm_updates=self.policy.controller.config.updates,
                           discriminator_updates=self.policy.controller.config.updates)
        return np.arange(previous, target), np.ones(target-previous), details
