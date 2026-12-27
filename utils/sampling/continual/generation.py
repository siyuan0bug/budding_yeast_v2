"""Round-controlled query synthesis with frozen feedback and recoverable ODE chunks.

Supports two generation modes:
- 'projected': legacy legal-bank projection via generation/runner.py:_acquire.
- 'continuous': true pool-free continuous query synthesis (Track 2):
  * 'lhs': latent [0, 1]^141 with canonical coupled coords -> mixture_ppf -> live ODE.
  * 'mutation': normalized active varying parameters [0, 1]^d -> canonical IC -> live ODE.
  Supports ogas_round, breed, hggs_gf_mgs (Surrogate-GF + pool-free MGS), hggs_mgs,
  oed_temporal (zero-cost UCB search batch -> live ODE), and random_generate.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing as mp
import os
import pickle

import numpy as np
import torch

from budding_yeast_v2.data.dataset_archive import file_sha256
from budding_yeast_v2.data.simulation_guards import bounded_ordered_map
from budding_yeast_v2.data.systems.budding.offline_pool import simulate
from budding_yeast_v2.utils.experiments.logging import log_event, log_stage
from budding_yeast_v2.utils.experiments.resources import resource_slot
from ..baseline.hggs_full import HGGS_DISTANCE
from .lite_generation import LitePolicy
from ..ours.compass_lite import GEN
from ..baseline.breed import BreedConfig, BreedController
from ..baseline.hggs import HGGSConfig, MultigridGenetic
from ..baseline.oed import BayesianOED, OEDConfig, temporal_informativeness
from ..baseline.ogas import ConditionalOGAS, OGASConfig
from ..baseline.regression import criterion_per_sample
from ..benchmark.protocol import child_seed, protected_keys
from ..benchmark.runner import _json_safe
from ..contracts import QueriedTraining
from ..generation.async_queries import query_costs
from ..generation.domain import FrozenBuddingDomain, feature_inputs, project_legal_targets
from ..generation.policies import GenerationPolicy
from ..generation.runner import _acquire, _commit, _view, worker_lifecycle
from ..generation.storage import GeneratedTrainingStore
from ..ours.compass import CompassConfig, CompassController
from .continuous_domain import ContinuousBuddingDomain
from .hggs_full import FullMGSPolicy

GENERATORS = {*GEN, *HGGS_DISTANCE, 'hggs_gf_mgs', 'hggs_mgs', 'ogas_round', 'oed_temporal', 'breed', 'random_generate', 'ours_compass'}
SIM_CHUNK_SIZE = 128


class FrozenPolicy(GenerationPolicy):
    """Legacy legal-bank projection policy for generation_mode='projected'."""

    def __init__(self, name, initial, truth, seed, device, domain, bank_size):
        base = {'hggs_gf_mgs': 'hggs_projected', 'hggs_mgs': 'hggs_projected', 'ogas_round': 'random_generate'}.get(name, name)
        super().__init__(base, initial, truth, seed, device=device)
        self.domain = domain
        self.bank_size = bank_size
        self.reference_flags = [True] * len(initial.ids)
        self.ogas = name == 'ogas_round'
        self.breed = False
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


class ContinuousPolicy:
    """Pool-free continuous query synthesis policy operating directly in ContinuousBuddingDomain."""

    def __init__(self, name, initial, truth, seed, device, domain, *,
                 compass_permute_step_b=False, compass_permute_step5=False):
        self.name = name
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.domain = domain
        self.device = device
        self.ogas = name == 'ogas_round'
        self.breed = name == 'breed'
        self.hggs = name in ('hggs_gf_mgs', 'hggs_mgs')
        self.oed = name == 'oed_temporal'
        self.compass = name == 'ours_compass'
        self.reference_flags = [True] * len(initial.ids)
        self.observed = len(initial.ids)
        self.prepared_target = None
        self.proposals_this_round = 0
        self.channel_scale = np.maximum(np.asarray(truth, dtype=np.float64).std((0, 2)), 1e-3)
        self.oed_config = OEDConfig()
        u_init = domain.encode(initial.params, rng=self.rng)
        self.controller = None
        if self.ogas:
            self.encoded_rows = u_init
            self.controller = ConditionalOGAS(u_init, self.seed, OGASConfig(
                width=1024, updates=100, melissa_mlp=True, discriminator_dropout=0.), device)
        elif self.breed:
            self.encoded_rows = u_init
            self.controller = BreedController(u_init, self.seed, BreedConfig())
        elif self.hggs:
            self.controller = MultigridGenetic(self.seed, HGGSConfig())
        elif self.oed:
            self.controller = BayesianOED(u_init, self.seed, self.oed_config)
            self.controller.observe(u_init, temporal_informativeness(truth, channel_scale=self.channel_scale, config=self.oed_config))
        elif self.compass:
            compass_cfg = CompassConfig()
            if compass_permute_step_b or compass_permute_step5:
                from dataclasses import replace as _dc_replace
                compass_cfg = _dc_replace(
                    compass_cfg,
                    permute_step_b_epistasis=bool(compass_permute_step_b),
                    permute_step5_epistasis=bool(compass_permute_step5),
                )
            self.controller = CompassController(initial.params, self.seed, compass_cfg, device)
        elif name != 'random_generate':
            raise ValueError(f'Unsupported continuous generation method: {name}')

    def _per_sample_losses(self, inputs, truth, predictor):
        signal = []
        for start, prediction in predictor.batches(inputs):
            y = predictor.normalization.targets(truth[start:start + len(prediction)])
            value, _ = criterion_per_sample(predictor, prediction, y.to(prediction.device))
            signal.extend(value.detach().cpu().tolist())
        arr = np.asarray(signal, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise FloatingPointError(f'Nonfinite training feedback loss for {self.name}')
        return arr

    def refresh(self, inputs, truth, predictor, target=None, *, feedback=None):
        if self.prepared_target == target:
            return
        if self.oed:
            if len(inputs.ids) > self.observed:
                new_u = self.domain.encode(inputs.params[self.observed:], rng=self.rng)
                new_y = truth[self.observed:]
                self.controller.observe(
                    new_u, temporal_informativeness(new_y, channel_scale=self.channel_scale, config=self.oed_config)
                )
        elif self.ogas:
            if feedback is None:
                raise ValueError('Continuous OGAS requires training batch feedback')
            feedback.apply(self.controller, self.encoded_rows, self.reference_flags, target)
        elif self.breed:
            if feedback is None:
                raise ValueError('Continuous Breed requires training batch feedback')
            feedback.apply(self.controller, self.encoded_rows, self.reference_flags, target)
        elif self.hggs:
            residual = self._per_sample_losses(inputs, truth, predictor)
            u_all = self.domain.encode(inputs.params, rng=self.rng)
            self.controller.refresh(u_all, residual)
        elif self.compass:
            round_budget = max(1, int(target) - len(inputs.ids)) if target is not None else max(1, len(inputs.ids))
            self.controller.plan_round(inputs, truth, predictor, self.domain, round_budget)
        self.proposals_this_round = 0
        self.prepared_target = target
        self.observed = len(inputs.ids)

    def _draw_continuous_candidates(self, count, sampler_fn, *, tag, extra_seen=()):
        """Draw `count` unique, collision-free continuous candidates from `sampler_fn(n)`."""
        collected_c, collected_s = [], []
        local_seen = set(extra_seen)
        attempts = 0
        limit = max(64, int(count) * 20)
        while len(collected_c) < count and attempts < limit:
            need = max(count - len(collected_c), 8)
            if self.breed:
                u_raw, parents = sampler_fn(need)
                lineage = {u.tobytes(): info for u, info in zip(u_raw, parents, strict=True)}
            else:
                u_raw = sampler_fn(need)
            cands, sigs, accepted = self.domain.make_candidates(u_raw, tag=tag, extra_seen=local_seen)
            for ci, si, u in zip(cands, sigs, accepted, strict=True):
                if len(collected_c) == count:
                    break
                if self.breed:
                    parent, variance = lineage[u.tobytes()]
                    self._child_latents[ci.metadata['generation_proposal_index']] = u
                    self._child_variances[ci.metadata['generation_proposal_index']] = variance
                    ci = replace(ci, metadata={**ci.metadata, 'breed_parent_row': parent})
                collected_c.append(ci)
                collected_s.append(si)
                local_seen.add(si)
            attempts += need
        if len(collected_c) < count:
            if self.ogas or self.breed:
                raise RuntimeError(f'{tag} guided proposals exhausted after {attempts} draws, '
                                   f'accepted {len(collected_c)}/{count}')
            # Fallback to prior draws only if degenerate space cannot produce more unique points.
            rem = count - len(collected_c)
            pc, ps, _ = self.domain.sample_prior_candidates(rem, rng=self.rng, tag=f'{tag}_fallback', extra_seen=local_seen)
            collected_c.extend(pc)
            collected_s.extend(ps)
        return collected_c, collected_s

    def _mixed_chunk(self, count):
        # Each round maps to one author resampling event. Quantize at round level,
        # then allocate prefixes by *accepted* rows so failures and resumes refill
        # the missing source without advancing the controller.
        if self.ogas:
            fraction = np.linspace(0., 1. - self.controller.config.exploration, 4)[
                min(self.controller.cycles - 1, 3)]
            quantize = int
            tag = 'ogas'
        else:
            fraction = self.controller.guided_fraction()
            quantize = round
            tag = 'breed'
            self._child_variances = {}
            self._child_latents = {}
        accepted = self.reference_flags[self.observed:]
        budget = self.prepared_target - self.observed
        quota = quantize(budget * fraction)
        done = accepted.count(False)
        if (len(accepted) + count > budget or done > quota
                or len(accepted) - done > budget - quota):
            raise ValueError(f'{tag} round state incompatible with guided quota')
        guided = min(count, max(0, quantize((len(accepted) + count) * fraction) - done))
        explore = count - guided
        cands, sigs = [], []
        if explore:
            cands, sigs, latent = self.domain.sample_prior_candidates(
                explore, rng=self.rng, tag=f'{tag}_prior')
            if self.breed:
                self._child_latents.update((c.metadata['generation_proposal_index'], u)
                                           for c, u in zip(cands, latent, strict=True))
        if guided:
            if self.ogas:
                unit_box = np.stack([np.zeros(self.domain.latent_dim), np.ones(self.domain.latent_dim)])

                def draw(n):
                    return self.controller.sample_targets(n, unit_box, exploration=False)[0]
            else:
                draw = self.controller.sample_targets
            extra, signatures = self._draw_continuous_candidates(
                guided, draw, tag=tag, extra_seen=sigs)
            cands.extend(extra)
            sigs.extend(signatures)
        self.proposals_this_round += count
        order = self.rng.permutation(count)
        key = f'{tag}_is_reference'
        flags = [bool(i < explore) for i in order]
        chosen = [replace(cands[i], metadata={**cands[i].metadata, key: flag})
                  for i, flag in zip(order, flags)]
        diagnostics = dict(reference_flags=flags, guided_queries=guided,
                           target_fraction=float(fraction), round_guided_quota=quota,
                           continuous_pool_free=True)
        if self.breed:
            diagnostics['sigma'] = float(self.controller.config.sigma)
        return chosen, [sigs[i] for i in order], diagnostics

    def propose_chunk(self, count):
        """Directly synthesize `count` pool-free candidates (zero random-bank projection)."""
        count = int(count)
        if self.ogas or self.breed:
            return self._mixed_chunk(count)
        if self.hggs:
            diag_box = {}
            def _hggs_draw(n):
                targets, d = self.controller.propose(n)
                diag_box['last'] = d
                return targets
            chosen, chosen_sigs = self._draw_continuous_candidates(count, _hggs_draw, tag='hggs_mgs')
            last = diag_box.get('last', {})
            return chosen, chosen_sigs, dict(
                cycle=last.get('cycle'),
                crossover_count=last.get('crossover_count'),
                mutation_count=last.get('mutation_count'),
                strata_fallback=last.get('strata_fallback'),
                rule='HGGS MGS Eq5 pool-free continuous synthesis',
                continuous_pool_free=True,
            )
        if self.compass:
            return self.controller.pop_chunk(count, self.domain)
        if self.name == 'random_generate':
            chosen, chosen_sigs, _ = self.domain.sample_prior_candidates(count, rng=self.rng, tag='random')
            return chosen, chosen_sigs, dict(rule='pool-free prior random reference', continuous_pool_free=True)
        raise ValueError(f'propose_chunk not applicable to {self.name}')

    def rank_oed_search(self, search_size, max_keep):
        """Evaluate BayesianOED UCB on `search_size` zero-cost prior parameters and return top `max_keep`."""
        search_size = int(search_size)
        if self.domain.kind == 'lhs':
            # Score pure latent vectors first; decode only top-ranked UCB points into Candidates.
            u_search = self.domain.sample_prior_u(search_size, rng=self.rng)
            scores = self.controller.scores(u_search)
            order = np.argsort(-scores, kind='stable')
            ranked = []
            local_seen = set()
            cursor = 0
            while len(ranked) < max_keep and cursor < len(order):
                step = max(max_keep - len(ranked), 64)
                idx_chunk = order[cursor:cursor + step]
                cursor += len(idx_chunk)
                cands, sigs, u_acc = self.domain.make_candidates(u_search[idx_chunk], tag='oed', extra_seen=local_seen)
                for si in sigs:
                    local_seen.add(si)
                sc_acc = self.controller.scores(u_acc) if len(u_acc) else np.empty(0)
                for ci, si, sc in zip(cands, sigs, sc_acc):
                    if len(ranked) == max_keep:
                        break
                    ranked.append((ci, si, float(sc)))
            ranked.sort(key=lambda item: -item[2])
            return ranked, dict(
                rule='Xu2026 Eq5/8 posterior UCB (pool-free search)',
                observations=int(self.controller.observations),
                available_candidates=search_size,
                continuous_pool_free=True,
            )
        cands, sigs, u_search = self.domain.sample_prior_candidates(search_size, rng=self.rng, tag='oed')
        scores = self.controller.scores(u_search)
        order = np.argsort(-scores, kind='stable')[:max_keep]
        ranked = [(cands[i], sigs[i], float(scores[i])) for i in order]
        return ranked, dict(
            rule='Xu2026 Eq5/8 posterior UCB (pool-free search)',
            observations=int(self.controller.observations),
            available_candidates=int(len(cands)),
            continuous_pool_free=True,
        )

    def state_dict(self):
        return dict(
            mode='continuous',
            encoded_rows=self.encoded_rows if self.ogas or self.breed else None,
            name=self.name,
            rng=self.rng.bit_generator.state,
            channel_scale=self.channel_scale,
            observed=self.observed,
            prepared_target=self.prepared_target,
            reference_flags=self.reference_flags,
            proposals_this_round=self.proposals_this_round,
            controller=None if self.controller is None else self.controller.state_dict(),
        )

    def load_state_dict(self, state):
        if state.get('name') != self.name:
            raise ValueError('Continuous generation method changed')
        self.rng.bit_generator.state = state['rng']
        if self.ogas or self.breed:
            self.encoded_rows = np.asarray(state['encoded_rows'])
        self.channel_scale = np.asarray(state['channel_scale'])
        self.observed = int(state['observed'])
        self.prepared_target = state['prepared_target']
        self.reference_flags = list(state['reference_flags'])
        self.proposals_this_round = int(state['proposals_this_round'])
        if self.controller is not None:
            self.controller.load_state_dict(state['controller'])


def _acquire_continuous(target, domain, store, policy, executor, directory, *,
                        sim_chunk_size=SIM_CHUNK_SIZE, oed_search_size=8500, max_attempts_mult=30):
    """Pool-free continuous synthesis + chunked parallel ODE execution with crash-resume."""
    mixed = policy.ogas or policy.breed
    full_mgs = isinstance(policy, FullMGSPolicy)
    quota_controlled = mixed or full_mgs or isinstance(policy, LitePolicy)
    attempts = policy.proposals_this_round if quota_controlled else 0
    needed = target - (policy.observed if quota_controlled else store.count)
    if full_mgs and store.count != policy.observed + sum(policy.accepted.values()):
        raise ValueError('HGGS checkpoint disagrees with committed MGS rows')
    state_dir = directory / '_state'
    oed_plan_path = state_dir / 'oed_ranked.pkl'
    oed_ranked = None
    oed_meta = None
    if policy.oed:
        if oed_plan_path.exists():
            with oed_plan_path.open('rb') as fh:
                saved = pickle.load(fh)
            if saved.get('target') == target:
                oed_ranked = [(c, s, sc) for c, s, sc in saved['ranked'] if s not in domain.seen]
                oed_meta = saved['meta']
        if oed_ranked is None:
            with resource_slot('scoring', 'pool-free OED UCB search'):
                search_n = max(int(oed_search_size), needed)
                oed_ranked, oed_meta = policy.rank_oed_search(search_n, max_keep=min(search_n, needed * 4))
            tmp = oed_plan_path.with_suffix('.tmp')
            with tmp.open('wb') as fh:
                pickle.dump(dict(target=target, ranked=oed_ranked, meta=oed_meta), fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, oed_plan_path)
            _commit(directory, domain, store, policy)

    while store.count < target:
        if attempts >= needed * max_attempts_mult:
            raise RuntimeError('Continuous generation query cap reached; no partial completion')
        batch_need = min(int(sim_chunk_size), target - store.count, needed * max_attempts_mult - attempts)
        if policy.oed:
            if len(oed_ranked) < batch_need:
                with resource_slot('scoring', 'pool-free OED refill search'):
                    refill_n = max(int(oed_search_size), batch_need * 4)
                    extra, oed_meta = policy.rank_oed_search(refill_n, max_keep=min(refill_n, batch_need * 4))
                    oed_ranked.extend(extra)
            slice_items = oed_ranked[:batch_need]
            oed_ranked = oed_ranked[batch_need:]
            chosen = [c for c, _, _ in slice_items]
            sigs = [s for _, s, _ in slice_items]
            diagnostics = dict(oed_meta, selected_scores=[sc for _, _, sc in slice_items])
        else:
            with resource_slot('scoring', f'pool-free continuous proposal ({policy.name})'):
                chosen, sigs, diagnostics = policy.propose_chunk(batch_need)

        for candidate, sig in zip(chosen, sigs, strict=True):
            # A persisted plan may be restored without its transient key lookup.
            if 'model_input_key' in candidate.metadata:
                domain.pending_visible[sig] = candidate.metadata['model_input_key']
            domain.consume(sig)
        # Unselected proposal banks can be much larger than the training set.
        # Saved plans retain their own keys for the next chunk or a restart.
        if isinstance(domain, ContinuousBuddingDomain):
            domain.pending_visible.clear()
        with (state_dir / 'ode_attempts.jsonl').open('a') as log:
            for candidate in chosen:
                log.write(json.dumps(_json_safe(dict(
                    event='start',
                    proposal_id=candidate.metadata['generation_proposal_index'],
                    overrides=candidate.overrides,
                ))) + '\n')
            log.flush()
            os.fsync(log.fileno())
        with log_stage('new canonical ODE queries', queries=len(chosen), target=target):
            results = list(bounded_ordered_map(executor, simulate, chosen, stall_timeout=35.))
        successful = []
        with (state_dir / 'ode_attempts.jsonl').open('a') as log:
            for result in results:
                attempts += 1
                record = dict(
                    event='finish',
                    proposal_id=result.candidate.metadata['generation_proposal_index'],
                    status=result.status,
                    overrides=result.candidate.overrides,
                    diagnostics=result.diagnostics,
                )
                log.write(json.dumps(_json_safe(record), allow_nan=False) + '\n')
                if result.status == 'success':
                    successful.append(result)
            log.flush()
            os.fsync(log.fileno())
        if mixed:
            key = 'ogas_is_reference' if policy.ogas else 'breed_is_reference'
            guided_ok = sum(not r.candidate.metadata[key] for r in successful)
            diagnostics.update(guided_successes=guided_ok, prior_successes=len(successful) - guided_ok,
                               guided_failures=diagnostics['guided_queries'] - guided_ok,
                               prior_failures=len(results) - len(successful) - diagnostics['guided_queries'] + guided_ok)
        if full_mgs:
            policy.record(successful)
            diagnostics.update(accepted_by_stage=policy.accepted.copy())
        if successful:
            if policy.ogas:
                policy.reference_flags.extend(r.candidate.metadata['ogas_is_reference'] for r in successful)
            elif policy.breed:
                metadata = [r.candidate.metadata for r in successful]
                # Preserve the proposal coordinate even on non-invertible CDF plateaus.
                added = np.stack([policy._child_latents[m['generation_proposal_index']] for m in metadata])
                policy.encoded_rows = np.concatenate((policy.encoded_rows, added))
                policy.controller.record_children([
                    None if m['breed_is_reference'] else policy._child_variances[m['generation_proposal_index']]
                    for m in metadata])
                policy.reference_flags.extend(m['breed_is_reference'] for m in metadata)
            store.append(successful)
        if policy.oed:
            tmp = oed_plan_path.with_suffix('.tmp')
            with tmp.open('wb') as fh:
                pickle.dump(dict(target=target, ranked=oed_ranked, meta=oed_meta), fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, oed_plan_path)
        _commit(directory, domain, store, policy)
        diagnostics.update(valid=len(successful), attempts=len(results), accepted_total=store.count)
        with (state_dir / 'acquisition.jsonl').open('a') as log:
            log.write(json.dumps(_json_safe(diagnostics), allow_nan=False) + '\n')
        log_event('PROGRESS', 'generated training data', accepted=store.count, target=target,
                  successful=len(successful), failed=len(results) - len(successful))

    if policy.oed:
        oed_plan_path.unlink(missing_ok=True)
    return dict(oed_search_size=int(oed_meta['available_candidates'])) if (policy.oed and oed_meta) else {}


class GeneratedRounds:
    def __init__(self, directory, cfg, method, cohorts, pool, lhs_config, device, workers, gf=None, *,
                 generation_mode='projected', oed_search_size=8500,
                 compass_permute_step_b=False, compass_permute_step5=False):
        self.directory = directory
        self.workers = workers
        self.generation_mode = generation_mode
        self.oed_search_size = int(oed_search_size)
        self.bank_size = 512
        self.sim_chunk_size = SIM_CHUNK_SIZE
        if method in ('breed', 'ours_compass', *HGGS_DISTANCE, *GEN) and generation_mode != 'continuous':
            raise ValueError(f'{method} requires generation_mode="continuous"')
        path = directory / '_state/generation.json'
        state = json.loads(path.read_text()) if path.exists() else {}
        self.gf = gf
        self.store = GeneratedTrainingStore(
            cohorts.source.path, gf.rows if gf else cohorts.initial_rows,
            directory / 'data', pool, cfg.seed, chunks=state.get('chunks', ()),
            generation_metadata=dict(method=method, schedule='continual_rounds', generation_mode=generation_mode),
        )
        initial = cohorts.initial_inputs
        previous = state.get('domain', {})
        if generation_mode == 'continuous':
            self.domain = ContinuousBuddingDomain(
                pool, child_seed(cfg.seed, 'generated_proposals'),
                directory / '_state/proposals',
                initial_params=initial.params,
                lhs_config=lhs_config,
                forbidden=cohorts.forbidden,
                seen=previous.get('seen', protected_keys(initial.params, initial.initial)),
                next_index=previous.get('next_index', 0),
            )
            policy_seed = child_seed(cfg.seed, 'generation_policy')
            if method in GEN:
                self.policy = LitePolicy(method, policy_seed, self.domain, len(initial.ids), self.oed_search_size)
            elif method in HGGS_DISTANCE:
                self.policy = FullMGSPolicy(policy_seed, self.domain, name=method)
            else:
                self.policy = ContinuousPolicy(
                    method, initial, self.store.initial['data'][:len(initial.ids)],
                    policy_seed, device, self.domain,
                    compass_permute_step_b=compass_permute_step_b,
                    compass_permute_step5=compass_permute_step5,
                )
        else:
            self.domain = FrozenBuddingDomain(
                pool, child_seed(cfg.seed, 'generated_proposals'),
                directory / '_state/proposals', lhs_config=lhs_config, forbidden=cohorts.forbidden,
                seen=previous.get('seen', protected_keys(initial.params, initial.initial)),
                next_index=previous.get('next_index', 0),
            )
            self.policy = FrozenPolicy(
                method, initial, self.store.initial['data'][:len(initial.ids)],
                child_seed(cfg.seed, 'generation_policy'), device, self.domain, self.bank_size,
            )
        if gf:
            self.domain.seen.update(protected_keys(self.store.initial['params'], self.store.initial['y_init']))
            if hasattr(self.domain, 'prior_domain'):
                self.domain.prior_domain.seen.update(self.domain.seen)
        if state:
            if self.domain.sources != previous['sources'] or file_sha256(state['policy_path']) != state['policy_sha256']:
                raise ValueError('Generated round recovery identity changed')
            if generation_mode == 'continuous':
                self.domain.load_state(previous)
            else:
                self.domain.counts.update(previous['counts'])
            self.policy.load_state_dict(torch.load(state['policy_path'], map_location=device, weights_only=False))

    def costs(self):
        costs = query_costs(self.directory / '_state/ode_attempts.jsonl')
        costs['proposal_counts'] = dict(self.domain.counts)
        costs['generation_mode'] = self.generation_mode
        if self.policy.ogas:
            controller = self.policy.controller
            costs.update(
                ddpm_updates=controller.cycles * controller.config.updates,
                discriminator_updates=controller.cycles * controller.config.updates,
                guided_successes=self.policy.reference_flags.count(False),
            )
        elif getattr(self.policy, 'breed', False):
            costs.update(
                breed_cycles=self.policy.controller.cycles,
                breed_parent_attempts=self.policy.controller.parent_attempts,
                breed_oob_retries=self.policy.controller.oob_retries,
                breed_parent_redraws=self.policy.controller.parent_fallbacks,
                guided_successes=self.policy.reference_flags.count(False),
            )
        elif getattr(self.policy, 'compass', False):
            costs.update(
                compass_cycles=self.policy.controller.cycles,
                manifold=self.policy.controller.manifold.summary(),
            )
        return costs

    def training(self, count):
        if count > self.store.count:
            raise ValueError('Missing committed generated rows')
        return QueriedTraining(_view(self.store, count=count), self.store.array('data')[:count])

    def acquire(self, previous, target, predictor, *, feedback=None):
        if self.gf and target <= self.gf.gf_end_budget:
            with resource_slot('scoring', 'HGGS GF pool selection'):
                details = self.gf.choose(previous, target, predictor)
            self.store = GeneratedTrainingStore(
                self.store.source.path, self.gf.rows, self.store.directory,
                self.store.kind, self.store.seed, generation_metadata=self.store.generation_metadata,
            )
            self.domain.seen.update(protected_keys(self.store.initial['params'], self.store.initial['y_init']))
            if hasattr(self.domain, 'prior_domain'):
                self.domain.prior_domain.seen.update(self.domain.seen)
            return np.arange(previous, target), np.ones(target - previous), details
        if not previous <= self.store.count <= target:
            raise ValueError('Generated round progress disagrees with stage boundary')
        extra_meta = {}
        if self.store.count < target:
            # Any partial-round resume must reuse the previously frozen policy.
            if self.store.count > previous and self.policy.prepared_target != target:
                raise ValueError('Partial generated round has no matching frozen policy')
            if self.policy.prepared_target != target:
                with resource_slot('scoring', 'prepare frozen round proposals'):
                    if self.generation_mode == 'continuous' and (self.policy.ogas or self.policy.breed):
                        self.policy.refresh(_view(self.store, count=previous), None, None, target, feedback=feedback)
                    else:
                        previous_training = self.training(previous)
                        if isinstance(self.policy, LitePolicy):
                            metadata = tuple(json.loads(str(m)) for m in
                                             self.store.array('candidate_metadata_json')[:previous])
                            previous_training = replace(previous_training, inputs=replace(
                                previous_training.inputs, metadata=metadata))
                        self.policy.refresh(previous_training.inputs, previous_training.trajectories, predictor, target)
                if self.generation_mode == 'continuous':
                    _commit(self.directory, self.domain, self.store, self.policy)
            with ProcessPoolExecutor(
                max_workers=self.workers, mp_context=mp.get_context('spawn'),
                initializer=worker_lifecycle, initargs=(os.getpid(),),
            ) as executor:
                if self.generation_mode == 'continuous':
                    extra_meta = _acquire_continuous(
                        target, self.domain, self.store, self.policy, executor, self.directory,
                        sim_chunk_size=self.sim_chunk_size, oed_search_size=self.oed_search_size,
                        max_attempts_mult=30,
                    )
                else:
                    _acquire(
                        target, self.domain, self.store, self.policy, predictor, executor, self.directory,
                        bank_size=self.bank_size, query_batch_size=32, max_attempts_mult=30,
                        frozen_feedback=True,
                    )
        details = dict(feedback_rows=previous, generation_mode=self.generation_mode)
        if feedback is not None:
            details.update(feedback_rows=len(self.policy.controller.inputs),
                           feedback_batches=feedback.batches, feedback_draws=feedback.draws,
                           feedback_loss=feedback.loss_name,
                           feedback_source='training_batch_loss')
        if 'oed_search_size' in extra_meta:
            details['available_candidates'] = extra_meta['oed_search_size']
        if self.gf:
            details['phase'] = 'mgs'
        if isinstance(self.policy, LitePolicy):
            details.update(self.policy.details)
            details['reserve_used'] = self.policy.proposals_this_round - (target - previous)
        if isinstance(self.policy, FullMGSPolicy):
            details.update(self.policy.summary())
        if self.policy.ogas:
            guided = np.count_nonzero(~np.asarray(self.policy.reference_flags[previous:target], dtype=bool))
            details.update(
                guided_successes=int(guided),
                guided_fraction=guided / (target - previous),
                ddpm_updates=len(feedback.update_batches),
                discriminator_updates=len(feedback.update_batches),
                update_batches=feedback.update_batches,
            )
        elif getattr(self.policy, 'breed', False):
            guided = np.count_nonzero(~np.asarray(self.policy.reference_flags[previous:target], dtype=bool))
            details.update(
                guided_successes=int(guided),
                guided_fraction=guided / (target - previous),
                feedback_source='training_batch_delta_loss',
                feedback_unique_rows=int(np.count_nonzero(feedback.counts)),
                sigma=float(self.policy.controller.config.sigma),
            )
        elif getattr(self.policy, 'compass', False):
            details.update(self.policy.controller.last_diagnostics)
        return np.arange(previous, target), np.ones(target - previous), details
