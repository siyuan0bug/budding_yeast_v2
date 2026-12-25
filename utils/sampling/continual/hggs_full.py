"""Full HGGS: labelled coarse GF, five live residual stages, fresh FNO for MGS."""
from dataclasses import replace
import json
import time
import numpy as np

from budding_yeast_v2.data.dataset_archive import atomic_json, fingerprint
from budding_yeast_v2.utils.evaluation.checkpoints import Predictor
from budding_yeast_v2.utils.training.monitoring import evaluation_state
from ..baseline.hggs_full import GeneticMGS, boundary_scores, gf_plan, residual_norms
from ..benchmark.protocol import child_seed, effective_signatures
from ..benchmark.rounds import fit_round
from ..benchmark.runner import input_view
from ..generation.hggs_stages import GFProvider, HGGSStages


class ResidualGF(GFProvider):
    """Rank only the remaining labelled coarse rows using the live auxiliary FNO."""

    def acquire(self, target, model, norm):
        remaining = np.setdiff1d(self.coarse, self.rows)
        count = target - len(self.rows)
        if not 0 < count <= len(remaining):
            raise ValueError('Invalid GF residual budget')
        predictor = Predictor([model], norm, self.truth.shape[-1], self.device, self.batch_size)
        positions = np.asarray([self.lookup[int(r)] for r in remaining])
        with evaluation_state(model):
            scores = residual_norms(predictor, input_view(self.inputs, remaining),
                                    lambda section: self.truth[positions[section]])
        self.rows.extend(remaining[np.argsort(-scores, kind='stable')[:count]].tolist())


def prepare_gf(directory, cfg, cohorts, inputs, oracle, reference, device, stage_epochs, draws, *, distance_mode='raw'):
    """Use the shared initial rows within the coarse budget, never in addition to it."""
    start = time.monotonic()
    state = directory / '_state'
    path = state / 'hggs_full_gf.json'
    n, budgets = gf_plan(cfg.budgets[0])
    initial = cohorts.initial_rows.copy()
    if len(initial) != budgets[-1]:
        raise ValueError('HGGS shared initial count differs from protocol')
    if n > len(initial) + len(cohorts.pool_anchor_rows):
        raise ValueError('HGGS coarse budget exceeds the training-side pool')
    rng = np.random.default_rng(child_seed(cfg.seed, 'hggs_full_coarse'))
    coarse = np.r_[initial, rng.choice(cohorts.pool_anchor_rows, n - len(initial), replace=False)]
    identity = fingerprint(dict(distance_mode=distance_mode, coarse=coarse.tolist(), budgets=budgets, epochs=stage_epochs, draws=draws))
    if path.exists():
        result = json.loads(path.read_text())
    else:
        truth = oracle.reveal(coarse, purpose='candidate_scoring')['data']
        scores = boundary_scores(inputs['params'][coarse], truth, reference, cfg.prediction_batch_size,
                                 distance_mode=distance_mode)
        boundary = coarse[np.argsort(-scores, kind='stable')[:budgets[0]]]
        provider = ResidualGF(cohorts.source, inputs, coarse, truth, boundary, cfg.prediction_batch_size, device)
        pilot = state / 'hggs_full_pilot'
        phases = pilot / 'phases'
        phases.mkdir(parents=True, exist_ok=True)
        epochs = [stage_epochs] * len(budgets)
        stages = HGGSStages(provider, budgets, epochs, phases, reference, initial,
                            cohorts.validation, 'val_loss_synth', keep_phase_weights=False,
                            resume_path=pilot / 'primary/_state/resume.ckpt', fixed_draws=draws)
        snapshot = pilot / 'dataset.json'
        provider.snapshot(snapshot, budgets[0], 0)
        pilot_cfg = replace(cfg, budgets=(budgets[0],), epochs=(sum(epochs),),
                            warmup=(min(cfg.warmup[0], sum(epochs) - 1),),
                            validation_metric='normalized_loss')
        # This fit is independent of the continual model. Its returned best model
        # is discarded. All selection happens in HGGSStages before that reload.
        model, _, _ = fit_round(
            pilot_cfg, 0, provider.training(budgets[0]), cohorts.validation, pilot / 'primary',
            child_seed(cfg.seed, 'hggs_full_pilot'), device=device, dataset_path=snapshot,
            identity=dict(role='hggs_full_GF', schedule=identity), data_adapter=stages.adapt_data,
            after_epoch_callbacks=(stages,), reload_dataloaders_every_n_epochs=1)
        model.cpu()
        progress = json.loads((phases / 'stages.json').read_text())
        if not progress['complete'] or len(progress['records']) != len(budgets):
            raise RuntimeError('Incomplete HGGS auxiliary stages')
        provider.restore(progress['provider'])
        result = dict(identity=identity, distance_mode=distance_mode, coarse_source_ids=coarse.tolist(), selected_ids=provider.rows,
                      boundary_ids=boundary.tolist(), budgets=list(budgets), neighbors=5,
                      pilot_optimizer_steps=progress['records'][-1]['optimizer_steps_total'],
                      pilot_seconds=time.monotonic() - start, stages=progress['records'])
        atomic_json(path, result)
    rows = np.asarray(result['selected_ids'], dtype=int)
    if (result.get('distance_mode') != distance_mode or result['identity'] != identity or result['coarse_source_ids'] != coarse.tolist()
            or result['budgets'] != list(budgets) or len(rows) != budgets[-1] or len(set(rows)) != len(rows)
            or not set(rows) <= set(coarse) or oracle.revealed != set(coarse)
            or rows[:budgets[0]].tolist() != result['boundary_ids']):
        raise ValueError('Full HGGS cohort or label ledger changed')
    # No fresh solver call may repeat a discarded GF row either.
    cohorts.forbidden.update(effective_signatures(inputs['params'][coarse], inputs['y_init'][coarse]))
    cohorts.initial_rows = rows
    cohorts.initial_inputs = input_view(inputs, rows)
    return result


class FullMGSPolicy:
    """Direct parent-box synthesis. Successful A/D quotas survive chunking and restarts."""

    name = 'hggs_full'
    ogas = breed = oed = compass = False

    def __init__(self, seed, domain, *, name='hggs_full'):
        self.name = name
        self.domain = domain
        self.controller = GeneticMGS(seed)
        self.prepared_target = None
        self.observed = self.proposals_this_round = 0
        self.accepted = {'A': 0, 'D': 0}

    def refresh(self, inputs, truth, predictor, target):
        if self.prepared_target == target:
            return
        residuals = residual_norms(predictor, inputs, lambda section: truth[section])
        self.controller.refresh(inputs.params, residuals)
        self.prepared_target = target
        self.observed = len(inputs.ids)
        self.proposals_this_round = 0
        self.accepted = {'A': 0, 'D': 0}

    def propose_chunk(self, count):
        # Author order A then D. If some A calls failed, fill their deficit first.
        budget = self.prepared_target - self.observed
        quota_a = 3 * budget // 5
        if count > budget - sum(self.accepted.values()) or self.accepted['A'] > quota_a:
            raise ValueError('Invalid HGGS MGS chunk or saved quota')
        a = min(count, quota_a - self.accepted['A'])
        candidates, signatures = [], []
        for stage, requested in [('A', a), ('D', count - a)]:
            remaining = requested
            for _ in range(20):
                if not remaining:
                    break
                raw, parents = self.controller.draw(remaining, stage)
                # Preserve the established discrete atoms, coupled coordinates and
                # canonical initial conditions after physical box interpolation.
                u = self.domain.encode(raw, rng=self.controller.rng)
                first = self.domain.next_index
                rows, sigs, _ = self.domain.make_candidates(
                    u, tag=f'{self.name}_{stage}', extra_seen=signatures)
                for candidate in rows:
                    index = candidate.metadata['generation_proposal_index'] - first
                    meta = dict(candidate.metadata, hggs_stage=stage, hggs_parents=parents[index].tolist())
                    candidates.append(replace(candidate, metadata=meta))
                signatures.extend(sigs)
                remaining -= len(rows)
            if remaining:
                raise RuntimeError(f'HGGS {stage} exhausted legal proposals')
        self.proposals_this_round += count
        return candidates, signatures, dict(stage_A_queries=a, stage_D_queries=count - a,
                                           stratification=self.controller.stratification)

    def record(self, successful):
        for result in successful:
            self.accepted[result.candidate.metadata['hggs_stage']] += 1

    def summary(self):
        return dict(phase='mgs', crossover_count=self.accepted['A'], mutation_count=self.accepted['D'],
                    stratification=self.controller.stratification, high_count=len(self.controller.high),
                    middle_count=len(self.controller.middle), proposals=self.proposals_this_round)

    def state_dict(self):
        return dict(name=self.name, controller=self.controller.state_dict(), accepted=self.accepted.copy(),
                    prepared_target=self.prepared_target, observed=self.observed,
                    proposals_this_round=self.proposals_this_round)

    def load_state_dict(self, state):
        if state['name'] != self.name:
            raise ValueError('Incompatible HGGS MGS checkpoint')
        self.controller.load_state_dict(state['controller'])
        for key in ('accepted', 'prepared_target', 'observed', 'proposals_this_round'):
            setattr(self, key, state[key])
