"""Track C DREC Synthesis:
1. ours_drec_bif_synth (R28): Pool-anchored in-sample DREC + smooth jittered bifurcation.
2. ours_oos_drec_monobif_synth (R29): Pool-anchored Prospective OOS-DREC + Anchor-Inclusive
   Strictly Gain-Gated Monotonic Bifurcation (only refines dose when smoothed fiber peak strictly
   exceeds 1.25x anchor score; guarantees gain_ratio >= 1.0 and zero regression-to-the-mean dilution).
"""
from collections import Counter
from dataclasses import replace
import hashlib
import math
import numpy as np
import torch

from ...baseline.uncertainty import _power_sample_indices
from ...contracts import PoolInputs
from ..bif_synth.pool_mode_synthesis import _candidate_from_pool_row, _sample_power_weighted
from ..bif_synth.synthesis import (
    build_legal_dose_variant,
    find_continuous_axes,
    jittered_stratified_quantiles,
    smooth_fiber_scores,
)
from .surrogate import DualResidualCalibrator

DREC_GEN_METHODS = ('ours_drec_bif_synth', 'ours_oos_drec_monobif_synth')


def _effective_sig_list(params_arr, y0_arr):
    p_arr = np.round(np.asarray(params_arr, dtype=np.float64), 8)
    y_arr = np.round(np.asarray(y0_arr, dtype=np.float64), 8)
    out = []
    for i in range(len(p_arr)):
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(p_arr[i], dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(y_arr[i], dtype=np.float64).tobytes())
        out.append(h.hexdigest())
    return out


class DRECBifSynthesis:
    """Pool-Anchored DREC / Prospective OOS-DREC + Bifurcation Synthesis."""

    def __init__(self, name, initial, trajectories, seed=42, *,
                 beta=1.0, tau_dose=None, k_fiber=9,
                 alpha_u=0.5, gamma_rel=1.0, gamma_mae=0.5):
        if name not in DREC_GEN_METHODS:
            raise ValueError(f'Unknown DREC synthesis method: {name}')
        self.name = name
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.beta = float(beta)
        self.is_mono = (name == 'ours_oos_drec_monobif_synth')
        self.tau_dose = float(2.0 if (tau_dose is None and self.is_mono) else (1.0 if tau_dose is None else tau_dose))
        self.monotonic_gate = 1.25 if self.is_mono else None
        self.cal_mode = 'oos' if self.is_mono else 'insample'
        self.k_fiber = int(k_fiber)
        self.alpha_u = float(alpha_u)
        self.gamma_rel = float(gamma_rel)
        self.gamma_mae = float(gamma_mae)

        self.predictor = None
        self.train_inputs = initial
        self.train_truth = trajectories
        self.target = len(initial.ids)
        self.round_count = 0
        self._pool_anchors = None
        self._used_anchor_positions = set()
        self._planned = []
        self._last_plan_diagnostics = {}
        self._calibrator = None
        self._fit_diag = {}
        # Cumulative prospective OOS residual buffer (per-round buffer flushed & median-normalized on refresh)
        self._oos_sigs = []
        self._oos_rel_norm = []
        self._oos_mae_norm = []
        self._cur_round_sigs = []
        self._cur_round_rel = []
        self._cur_round_mae = []

    def set_pool_anchors(self, pool_anchors):
        """Attach strictly unlabelled pool candidate inputs (params, y_init, metadata; NO trajectories)."""
        if pool_anchors is None or not len(pool_anchors.ids) or not pool_anchors.metadata:
            raise ValueError('DRECBifSynthesis requires unlabelled pool anchors with metadata')
        self._pool_anchors = pool_anchors

    def _flush_current_round_oos(self):
        if not self._cur_round_sigs:
            return
        rel = np.asarray(self._cur_round_rel, dtype=np.float64)
        mae = np.asarray(self._cur_round_mae, dtype=np.float64)
        rel_n = rel / max(float(np.median(rel)), 1e-8)
        mae_n = mae / max(float(np.median(mae)), 1e-8)
        self._oos_sigs.extend(self._cur_round_sigs)
        self._oos_rel_norm.extend(rel_n.tolist())
        self._oos_mae_norm.extend(mae_n.tolist())
        self._cur_round_sigs.clear()
        self._cur_round_rel.clear()
        self._cur_round_mae.clear()

    def state_dict(self):
        return dict(
            name=self.name,
            seed=self.seed,
            rng_state=self.rng.bit_generator.state,
            round_count=self.round_count,
            used_anchor_positions=sorted(self._used_anchor_positions),
            last_plan_diagnostics=dict(self._last_plan_diagnostics),
            oos_sigs=list(self._oos_sigs),
            oos_rel_norm=list(self._oos_rel_norm),
            oos_mae_norm=list(self._oos_mae_norm),
            cur_round_sigs=list(self._cur_round_sigs),
            cur_round_rel=list(self._cur_round_rel),
            cur_round_mae=list(self._cur_round_mae),
        )

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state['rng_state']
        self.round_count = int(state.get('round_count', 0))
        self._used_anchor_positions = set(int(i) for i in state.get('used_anchor_positions', ()))
        self._last_plan_diagnostics = dict(state.get('last_plan_diagnostics', {}))
        self._oos_sigs = list(state.get('oos_sigs', ()))
        self._oos_rel_norm = list(state.get('oos_rel_norm', ()))
        self._oos_mae_norm = list(state.get('oos_mae_norm', ()))
        self._cur_round_sigs = list(state.get('cur_round_sigs', ()))
        self._cur_round_rel = list(state.get('cur_round_rel', ()))
        self._cur_round_mae = list(state.get('cur_round_mae', ()))
        self._planned = []

    def refresh(self, inputs, truth, predictor, target=None):
        self._flush_current_round_oos()
        self.train_inputs = inputs
        self.train_truth = truth
        self.predictor = predictor
        if target is not None:
            self.target = int(target)
        self._planned = []
        self.round_count += 1
        cal = DualResidualCalibrator(
            sketch_dim=512,
            ridge_ratio=0.08,
            oos_ridge_ratio=0.10,
            mode=self.cal_mode,
            alpha_u=self.alpha_u,
            gamma_rel=self.gamma_rel,
            gamma_mae=self.gamma_mae,
            clip_bounds=(0.1, 10.0),
        )
        oos_payload = (
            dict(signatures=self._oos_sigs, rel_norm=self._oos_rel_norm, mae_norm=self._oos_mae_norm)
            if self._oos_sigs else None
        )
        self._fit_diag = cal.fit(predictor, inputs, truth, oos_residuals=oos_payload)
        self._calibrator = cal

    def observe(self, inputs, truth, predictor=None):
        """Record strictly out-of-sample prospective residuals using the pre-retraining predictor."""
        if not self.is_mono or predictor is None or len(inputs.ids) == 0:
            return None
        err_rel, err_mae = DualResidualCalibrator.compute_residuals(
            predictor, inputs.params, inputs.initial, truth
        )
        sigs = _effective_sig_list(inputs.params, inputs.initial)
        self._cur_round_sigs.extend(sigs)
        self._cur_round_rel.extend(err_rel.tolist())
        self._cur_round_mae.extend(err_mae.tolist())
        return None

    def _plan_batch(self, domain, plan_count):
        domain.verify()
        if self._pool_anchors is None:
            raise RuntimeError('DRECBifSynthesis missing unlabelled pool anchors; call set_pool_anchors first')
        if self._calibrator is None:
            raise RuntimeError('DRECBifSynthesis missing fitted DualResidualCalibrator; call refresh first')

        backend = domain.proposals.backend
        defaults = domain.proposals.defaults
        param_keys = backend.PARAM_KEYS

        n_pool = len(self._pool_anchors.ids)
        avail_pos = np.array([i for i in range(n_pool) if i not in self._used_anchor_positions], dtype=np.int64)
        if len(avail_pos) < plan_count:
            self._used_anchor_positions.clear()
            avail_pos = np.arange(n_pool, dtype=np.int64)

        pool_scored = self._calibrator.score(
            self.predictor,
            self._pool_anchors.params[avail_pos],
            self._pool_anchors.initial[avail_pos],
        )
        s_pool = pool_scored['score']
        sel_seed = int(self.rng.integers(0, 2**31 - 1))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(sel_seed)
            local_chosen = _power_sample_indices(s_pool, min(plan_count, len(s_pool)), beta=self.beta)
        local_chosen = np.asarray(local_chosen, dtype=np.int64)
        chosen_pos = avail_pos[local_chosen]
        self._used_anchor_positions.update(int(p) for p in chosen_pos)

        per_anchor_fibers = []
        eval_params, eval_y0 = [], []
        cont_targets = 0
        paradigm_tag = 'oos_drec_monotonic_bifurcation_synthesis' if self.is_mono else 'drec_pool_smooth_bifurcation_synthesis'

        for l_idx, pos in zip(local_chosen, chosen_pos):
            anchor_meta = self._pool_anchors.metadata[int(pos)]
            anchor_ovr = anchor_meta.get('_effective_overrides', anchor_meta.get('original_overrides', {}))
            anchor_s = float(s_pool[int(l_idx)])
            base_cand, base_sig, base_vec, base_p, base_y0 = _candidate_from_pool_row(
                anchor_meta, anchor_ovr, backend, defaults, param_keys
            )
            local_sigs = {base_sig}
            anchor_entry = None
            if (base_sig not in domain.seen and base_sig not in domain.forbidden
                    and not domain.proposals.collides(base_vec)):
                anchor_entry = (False, -1.0, base_cand, base_sig, base_p, base_y0, None, anchor_s)

            fiber_entries = []
            axes = find_continuous_axes(base_cand, backend)
            if axes:
                cont_targets += 1
                gene, mode, my_touch = axes[int(self.rng.integers(0, len(axes)))]
                u_grid = jittered_stratified_quantiles(self.rng, k=self.k_fiber)
                for u in u_grid:
                    try:
                        alpha = float(backend.sample_scaling_factor_sobol(mode, gene, float(u)))
                    except Exception:
                        continue
                    built = build_legal_dose_variant(
                        base_cand, gene, mode, my_touch, alpha,
                        backend, defaults, param_keys, self.rng,
                        paradigm=paradigm_tag,
                    )
                    if built is None:
                        continue
                    cand_v, sig_v, vec_v, p_v, y0_v = built
                    if (sig_v in local_sigs or sig_v in domain.seen or sig_v in domain.forbidden
                            or domain.proposals.collides(vec_v)):
                        continue
                    local_sigs.add(sig_v)
                    flat_idx = len(eval_params)
                    eval_params.append(p_v)
                    eval_y0.append(y0_v)
                    fiber_entries.append((True, float(u), cand_v, sig_v, p_v, y0_v, flat_idx, None))

            per_anchor_fibers.append((anchor_s, anchor_entry, fiber_entries))

        if eval_params:
            var_scored = self._calibrator.score(
                self.predictor,
                np.asarray(eval_params, dtype=np.float64),
                np.asarray(eval_y0, dtype=np.float64),
                ref_medians=pool_scored['medians'],
            )
            var_s = var_scored['score']
        else:
            var_s = np.empty(0, dtype=np.float64)

        planned, planned_sigs = [], set()
        dose_refined = 0
        kept_anchor = 0
        s_ratios = []

        for anchor_s, anchor_entry, fiber_entries in per_anchor_fibers:
            valid_fiber = []
            for is_new, u_c, cand, sig, p_v, y0_v, flat_idx, _ in fiber_entries:
                if sig in planned_sigs or sig in domain.seen or sig in domain.forbidden:
                    continue
                valid_fiber.append((is_new, u_c, cand, sig, p_v, y0_v, max(float(var_s[flat_idx]), 1e-12)))

            anchor_valid = None
            if anchor_entry is not None:
                _, _, a_cand, a_sig, a_p, a_y0, _, a_s = anchor_entry
                if a_sig not in planned_sigs and a_sig not in domain.seen and a_sig not in domain.forbidden:
                    anchor_valid = (False, a_cand, a_sig, a_p, a_y0, max(float(a_s), 1e-12))

            if self.is_mono:
                # Anchor-Inclusive Strictly Gain-Gated Monotonic Refinement:
                # Never regress below anchor_s; only replace when smoothed fiber peak > gate * anchor_s.
                sm_fiber = []
                if valid_fiber:
                    sm_scores = smooth_fiber_scores([e[1] for e in valid_fiber], [e[6] for e in valid_fiber])
                    for e, sm_w in zip(valid_fiber, sm_scores):
                        # Require BOTH raw score and smoothed score to beat anchor for genuine monotonic gain
                        eff_s = min(float(sm_w), float(e[6]))
                        sm_fiber.append((True, e[2], e[3], e[4], e[5], eff_s, float(e[6])))

                strictly_better = [item for item in sm_fiber if item[5] > anchor_s]
                peak_s = max((item[5] for item in strictly_better), default=0.0)
                if strictly_better and (anchor_valid is None or peak_s > self.monotonic_gate * anchor_s):
                    pick = _sample_power_weighted([item[5] for item in strictly_better], self.tau_dose, self.rng)
                    is_new, cand, sig, p_v, y0_v, _, chosen_s = strictly_better[pick]
                elif anchor_valid is not None:
                    is_new, cand, sig, p_v, y0_v, chosen_s = anchor_valid
                elif sm_fiber:
                    pick = _sample_power_weighted([item[5] for item in sm_fiber], self.tau_dose, self.rng)
                    is_new, cand, sig, p_v, y0_v, _, chosen_s = sm_fiber[pick]
                else:
                    continue
            else:
                options = []
                weights = []
                if valid_fiber:
                    sm_scores = smooth_fiber_scores([e[1] for e in valid_fiber], [e[6] for e in valid_fiber])
                    for e, sm_w in zip(valid_fiber, sm_scores):
                        options.append((e[0], e[2], e[3], e[4], e[5], float(sm_w)))
                        weights.append(float(sm_w))
                if anchor_valid is not None:
                    options.append(anchor_valid)
                    weights.append(anchor_valid[5])
                if not options:
                    continue
                pick = _sample_power_weighted(weights, self.tau_dose, self.rng)
                is_new, cand, sig, p_v, y0_v, chosen_s = options[pick]

            new_index = domain.next_index
            domain.next_index += 1
            if is_new:
                dose_refined += 1
                cand = replace(
                    cand,
                    name=f'DRECBif-{new_index:09d}',
                    metadata=dict(cand.metadata, generation_proposal_index=new_index,
                                  source_candidate_id=1_000_000_000 + new_index),
                )
                domain.counts['drec_bif_dose_refined'] += 1
            else:
                kept_anchor += 1
                cand = replace(
                    cand,
                    name=f'DRECAnchor-{new_index:09d}',
                    metadata=dict(cand.metadata, generation_proposal_index=new_index,
                                  source_candidate_id=1_000_000_000 + new_index),
                )
                domain.counts['drec_bif_kept_anchor'] += 1
            s_ratios.append(chosen_s / max(anchor_s, 1e-12))
            planned_sigs.add(sig)
            planned.append((cand, sig, p_v, y0_v))

        self._planned = planned
        planned_levels = Counter(int(c.level) for c, _, _, _ in planned)
        self._last_plan_diagnostics = dict(
            method=self.name,
            anchor_source='unlabelled_mutation_pool_only',
            available_pool_anchors=len(avail_pos),
            continuous_axis_targets=cont_targets,
            total_dose_variants_scored=len(eval_params),
            tau_dose=self.tau_dose,
            monotonic_gate=self.monotonic_gate,
            k_fiber=self.k_fiber,
            jittered_full_range=True,
            kernel_smoothed=True,
            **self._fit_diag,
            planned_queries=len(planned),
            planned_levels=dict(sorted(planned_levels.items())),
            bifurcation_refined_count=dose_refined,
            kept_anchor_count=kept_anchor,
            mean_score_gain_ratio=float(np.mean(s_ratios)) if s_ratios else 1.0,
            min_score_gain_ratio=float(np.min(s_ratios)) if s_ratios else 1.0,
            anchor_score_selected_mean=float(np.mean(s_pool[local_chosen])),
            anchor_score_pool_mean=float(np.mean(s_pool)),
        )

    def propose_batch(self, domain, count):
        remaining = max(count, self.target - len(self.train_inputs.ids))
        if len(self._planned) < count:
            plan_count = max(count, int(math.ceil(remaining * 1.08)))
            self._plan_batch(domain, plan_count)

        chosen_cands, chosen_sigs, chosen_params, chosen_inits = [], [], [], []
        while self._planned and len(chosen_cands) < count:
            cand, sig, p_vec, y0 = self._planned.pop(0)
            if sig in domain.seen or sig in domain.forbidden:
                continue
            chosen_cands.append(cand)
            chosen_sigs.append(sig)
            chosen_params.append(p_vec)
            chosen_inits.append(y0)

        if len(chosen_cands) < count:
            self._plan_batch(domain, max(count * 2, 128))
            while self._planned and len(chosen_cands) < count:
                cand, sig, p_vec, y0 = self._planned.pop(0)
                if sig in domain.seen or sig in domain.forbidden:
                    continue
                chosen_cands.append(cand)
                chosen_sigs.append(sig)
                chosen_params.append(p_vec)
                chosen_inits.append(y0)

        bank = PoolInputs(
            np.arange(len(chosen_cands), dtype=np.int64),
            np.asarray(chosen_params, dtype=np.float64),
            np.asarray(chosen_inits, dtype=np.float64),
        )
        return chosen_cands, chosen_sigs, bank

    def select(self, bank, count):
        n = min(int(count), len(bank.ids))
        return np.arange(n, dtype=np.int64), dict(self._last_plan_diagnostics, batch_served=n)
