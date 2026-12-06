"""COMPASS v3 Track 2 Controller: Causal Compositional Motif Manifold + Dual 0-ODE Bifurcation + Trajectory-Response Selection.

Zero leverage (lev_ll), zero candidate pool, zero ensemble (M=1), zero domain/gene/medium hardcoding.
"""
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np
import torch

from ...contracts import PoolInputs
from .manifold import CompositionalManifold, is_perturbed
from .scoring import (
    calibrate_and_score_physics,
    fit_and_predict_ridge_risk,
    forward_latent_and_summary,
    labeled_badcase_metrics,
)
from .selection import trajectory_response_diverse_select


@dataclass(frozen=True)
class CompassConfig:
    """Hyperparameters for COMPASS v3 (100% zero-lev, zero-prior, zero-leakage)."""
    pure_anchor_fraction: float = 0.25      # Pure causal-motif prior anchors (protects P3/P4, Easycase, exact order)
    spread_anchor_fraction: float = 0.20    # Trajectory-response D^beta spread anchors (covers all dynamical regimes)
    candidate_multiplier: float = 3.0       # Zero-ODE guided candidate bank multiplier
    recomb_share: float = 0.42              # Stream A: context-conditioned motif-unit recombination (k <= max_order)
    order_explore_share: float = 0.28       # Stream B: context-first motif epistasis exploration (k <= max_order)
    cliff_fiber_count: int = 200            # Stream C1: 0-ODE 1D continuous fiber bifurcation sweeps
    cliff_sweep_points: int = 9             # Points per 1D fiber sweep
    cliff_bracket_delta: float = 0.035      # Left/right straddle width around continuous cliff
    discrete_cliff_count: int = 100         # Stream C2: 0-ODE discrete-motif counterfactual toggle sweeps
    physics_weight: float = 0.25            # Weight on Trajectory-Relative Safe Physics Residual (RelPRE); Ridge=0.75
    risk_alpha: float = 0.75                # Risk exponent in trajectory-response D^beta selection
    diversity_beta: float = 0.80            # Distance repulsion exponent in dynamical-response space
    topo_weight: float = 0.25               # Compositional motif-topology weight in diversity metric
    sketch_dim: int = 512                   # Latent sketch dimension used only inside supervised Ridge error predictor
    coact_threshold: float = 0.70           # Co-activation implication threshold for coupled block discovery
    context_mode_threshold: float = 0.75    # Low mode-dominance threshold for automatic ambient context decoupling
    motif_lift_threshold: float = 3.0       # Pairwise lift threshold for automatic composite motif discovery
    min_motif_count: int = 25               # Minimum P0 co-occurrence count for composite motif discovery
    max_order: int | None = None            # None -> auto motif-collapsed 99th-percentile order from P0 (= 3)
    shrinkage_main: float = 10.0            # Empirical-Bayes shrinkage for unit-level failure attribution
    shrinkage_pair: float = 5.0             # Empirical-Bayes shrinkage for pairwise epistasis attribution


class CompassController:
    """Pool-free Track 2 active query synthesizer on data-discovered causal compositional motif manifolds."""

    def __init__(self, initial_params, seed=42, config=None, device='cpu'):
        self.seed = int(seed)
        self.config = config if config is not None else CompassConfig()
        self.device = device
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 2026]))
        self.manifold = CompositionalManifold(
            initial_params,
            coact_threshold=self.config.coact_threshold,
            context_mode_threshold=self.config.context_mode_threshold,
            motif_lift_threshold=self.config.motif_lift_threshold,
            min_motif_count=self.config.min_motif_count,
        )
        self.cycles = 0
        self.planned = []             # List of (Candidate, signature, stream_tag)
        self.last_diagnostics = {}

    def _compute_unit_attributions(self, z_u, unit_topos, severity):
        """Coverage-balanced Empirical-Bayes attribution directly over atomic MotifUnits."""
        m = self.manifold
        global_mean = float(np.mean(severity)) if len(severity) else 1.0
        n_rows = float(max(len(z_u), 1))
        n_u = z_u.sum(axis=0)  # (U,)
        sum_u = z_u.T @ severity
        k1 = float(self.config.shrinkage_main)
        u_raw = (sum_u + k1 * global_mean) / (n_u + k1)

        # Mask out solo units that never occur solo in P0 (only exist inside composite motifs)
        valid_mask = np.array([u.count > 0 for u in m.units], dtype=np.float64)
        cur_freq = (n_u + 1.0) / (n_rows + 1.0)
        p0_freq = np.maximum(m.unit_freq, 1e-4)
        cov_ratio = np.clip(cur_freq / p0_freq, 0.25, 4.0)
        u_main = (u_raw / np.sqrt(cov_ratio)) * valid_mask

        pair_n = z_u.T @ z_u  # (U, U)
        pair_sum = (z_u * severity[:, None]).T @ z_u
        k2 = float(self.config.shrinkage_pair)
        prior_pair = 0.5 * (u_raw[:, None] + u_raw[None, :])
        e_pair = (pair_sum + k2 * prior_pair) / (pair_n + k2)
        pair_cov = np.sqrt(np.sqrt(cov_ratio[:, None] * cov_ratio[None, :]))
        pair_score = (e_pair / np.sqrt(1.0 + pair_n / 5.0) / pair_cov) * np.outer(valid_mask, valid_mask)
        np.fill_diagonal(pair_score, 0.0)
        support_counts = Counter(unit_topos)
        return u_main, pair_score, cov_ratio, support_counts

    def _pick_compatible_unit(self, existing_units, unit_weights, ctx_idx=None):
        m = self.manifold
        valid_ids = [
            u.unit_id for u in m.units
            if u.count > 0
            and m.can_add_unit(existing_units, u.unit_id)
            and m.unit_allows_context(u.unit_id, ctx_idx)
        ]
        if not valid_ids:
            return None
        w = np.asarray([max(float(unit_weights[uid]), 1e-8) for uid in valid_ids], dtype=np.float64)
        w /= w.sum()
        return int(self.rng.choice(valid_ids, p=w))

    def _synthesize_sparse_streams(self, inputs, labeled_info, budget):
        """Generate Motif-native Streams A (recomb), B (epistasis), C1/C2 (cliff seeds), and D (pure + spread anchors)."""
        m = self.manifold
        cfg = self.config
        severity = labeled_info['severity']
        z_u, unit_topos, sub_maps, u_maps, ctx_maps = m.decompose_matrix(inputs.params)
        u_main, pair_score, cov_ratio, support_counts = self._compute_unit_attributions(z_u, unit_topos, severity)

        total_anchor_frac = min(0.85, float(cfg.pure_anchor_fraction + cfg.spread_anchor_fraction))
        guided_budget = max(1, int(round(budget * (1.0 - total_anchor_frac))))
        total_guided_bank = max(int(round(guided_budget * cfg.candidate_multiplier)), guided_budget * 2)
        n_stream_a = max(32, int(round(total_guided_bank * cfg.recomb_share)))
        n_stream_b = max(32, int(round(total_guided_bank * cfg.order_explore_share)))
        n_pure_anchor = max(16, int(round(budget * 1.15 * cfg.pure_anchor_fraction * 1.35)))
        n_spread_bank = max(64, int(round(budget * 1.15 * cfg.spread_anchor_fraction * 3.0)))

        # Strictly respect discovered motif-collapsed true max_order (= 3 on budding yeast; zero phantom k=4!)
        max_k = min(
            int(m.max_order if cfg.max_order is None else cfg.max_order),
            max(1, len(m.valid_blocks)),
        )
        bad_prob = np.power(np.maximum(severity, 1e-4), 1.15)
        bad_prob /= bad_prob.sum()

        # --- Stream A: Context-Conditioned Motif-Unit Badcase Recombination (strictly 1 <= k <= max_k) ---
        stream_a_params = []
        stream_a_meta = []
        for _ in range(n_stream_a):
            parent_i = int(self.rng.choice(len(inputs.params), p=bad_prob))
            cur_units = list(unit_topos[parent_i])
            p_u_map = dict(u_maps[parent_i])
            if m.context_vars:
                if self.rng.random() < 0.70 and ctx_maps[parent_i]:
                    ctx_idx = m.context_idx_from_values(ctx_maps[parent_i])
                else:
                    ctx_idx = m.sample_context_state(self.rng, balanced=True)
                    cur_units = [uid for uid in cur_units if m.unit_allows_context(uid, ctx_idx)]
                ctx_ov = m.context_values_from_idx(ctx_idx)
            else:
                ctx_idx = None
                ctx_ov = None

            if not cur_units:
                uid = self._pick_compatible_unit((), u_main, ctx_idx=ctx_idx)
                if uid is not None:
                    cur_units = [uid]
                    p_u_map = {}

            op = float(self.rng.random())
            if op < 0.20 and len(cur_units) < max_k:
                w_add = pair_score[cur_units].mean(axis=0) if cur_units else u_main
                new_uid = self._pick_compatible_unit(cur_units, w_add, ctx_idx=ctx_idx)
                if new_uid is not None:
                    cur_units.append(new_uid)
            elif op < 0.60 and len(cur_units) >= 1:
                drop_pos = int(self.rng.integers(len(cur_units)))
                cur_units.pop(drop_pos)
                w_swap = pair_score[cur_units].mean(axis=0) if cur_units else u_main
                new_uid = self._pick_compatible_unit(cur_units, w_swap, ctx_idx=ctx_idx)
                if new_uid is not None:
                    cur_units.append(new_uid)
            elif op < 0.80 and len(cur_units) >= 2:
                drop_pos = int(self.rng.integers(len(cur_units)))
                cur_units.pop(drop_pos)
            else:
                parent_j = int(self.rng.choice(len(inputs.params), p=bad_prob))
                other_units = list(unit_topos[parent_j])
                merged = []
                take_a = max(1, len(cur_units) // 2)
                if cur_units:
                    pick_idx = self.rng.choice(len(cur_units), size=min(take_a, len(cur_units)), replace=False)
                    merged.extend(cur_units[int(idx)] for idx in pick_idx)
                self.rng.shuffle(other_units)
                for uid_b in other_units:
                    if len(merged) >= max_k:
                        break
                    if m.can_add_unit(merged, uid_b) and m.unit_allows_context(uid_b, ctx_idx):
                        merged.append(uid_b)
                if merged:
                    cur_units = merged

            while len(cur_units) > max_k:
                cur_units.pop(int(self.rng.integers(len(cur_units))))

            if cur_units:
                u_ov = {}
                for uid in cur_units:
                    unit = m.units[uid]
                    if not unit.is_composite:
                        sid = unit.submode_ids[0]
                        sm = m.submodes[sid]
                        if sm.is_fiber:
                            if sm.block_id in p_u_map and self.rng.random() < 0.55:
                                u_ov[sid] = float(np.clip(p_u_map[sm.block_id] + self.rng.normal(0.0, 0.14), 0.01, 0.99))
                            else:
                                u_ov[sid] = float(self.rng.uniform(0.01, 0.99))
                units_sorted = tuple(sorted(cur_units))
                p_vec = m.compose_units(units_sorted, self.rng, u_overrides=u_ov, context_overrides=ctx_ov, balanced_context=True)
                stream_a_params.append(p_vec)
                stream_a_meta.append((units_sorted, u_ov, m.decompose_context(p_vec)))

        # --- Stream B: Context-First Tempered-Order Motif Epistasis Exploration (strictly 1 <= k <= max_k) ---
        # Data-driven p^0.35 tempering over empirical orders (on budding yeast: ~12% k=1, ~30% k=2, ~58% k=3, 0% k=4)
        emp_orders = {k: p for k, p in m.order_probs.items() if 1 <= k <= max_k}
        if not emp_orders:
            emp_orders = {k: 1.0 for k in range(1, max_k + 1)}
        order_candidates = sorted(emp_orders.keys())
        o_probs = np.array([emp_orders[k] ** 0.35 for k in order_candidates], dtype=np.float64)
        o_probs /= max(o_probs.sum(), 1e-12)

        u_cnt = len(m.units)
        compat_pairs = []
        compat_weights = []
        for i in range(u_cnt):
            if m.units[i].count <= 0:
                continue
            for j in range(i + 1, u_cnt):
                if m.units[j].count <= 0:
                    continue
                if m.can_add_unit((i,), j):
                    compat_pairs.append((i, j))
                    compat_weights.append(max(float(pair_score[i, j]), 1e-6))
        compat_weights = np.asarray(compat_weights, dtype=np.float64)
        pair_cache = {}

        def _pairs_for_ctx(ctx_idx):
            key = tuple(sorted(ctx_idx.items())) if ctx_idx else ()
            if key not in pair_cache:
                idxs = [
                    idx for idx, (ui, uj) in enumerate(compat_pairs)
                    if m.unit_allows_context(ui, ctx_idx) and m.unit_allows_context(uj, ctx_idx)
                ]
                if idxs:
                    w = compat_weights[idxs].copy()
                    w /= max(w.sum(), 1e-12)
                    pair_cache[key] = ([compat_pairs[idx] for idx in idxs], w)
                else:
                    pair_cache[key] = ([], np.empty(0, dtype=np.float64))
            return pair_cache[key]

        stream_b_params = []
        stream_b_meta = []
        for _ in range(n_stream_b):
            ctx_idx = m.sample_context_state(self.rng, balanced=True) if m.context_vars else None
            ctx_ov = m.context_values_from_idx(ctx_idx) if ctx_idx else None
            k = int(self.rng.choice(order_candidates, p=o_probs))
            chosen_units = []
            ctx_pairs, ctx_pw = _pairs_for_ctx(ctx_idx)
            if k == 1 or not len(ctx_pairs):
                uid = self._pick_compatible_unit((), u_main, ctx_idx=ctx_idx)
                if uid is not None:
                    chosen_units.append(uid)
            else:
                p_idx = int(self.rng.choice(len(ctx_pairs), p=ctx_pw))
                ui, uj = ctx_pairs[p_idx]
                chosen_units.extend((ui, uj))
                while len(chosen_units) < k:
                    w_next = pair_score[chosen_units].mean(axis=0)
                    nxt = self._pick_compatible_unit(chosen_units, w_next, ctx_idx=ctx_idx)
                    if nxt is None:
                        break
                    chosen_units.append(nxt)
            if chosen_units:
                units_sorted = tuple(sorted(chosen_units))
                p_vec = m.compose_units(units_sorted, self.rng, context_overrides=ctx_ov, balanced_context=True)
                stream_b_params.append(p_vec)
                stream_b_meta.append((units_sorted, {}, m.decompose_context(p_vec)))

        # --- Stream D1 (Pure Causal-Motif Prior Anchors) & D2 (Dynamical-Spread Anchor Bank) ---
        # Mix 80% exact empirical P0 unit-order prior + 20% square-root tempered prior (all strictly <= max_k)
        temp_op = {k: (p ** 0.5) for k, p in emp_orders.items()}
        n_p_emp = int(round(n_pure_anchor * 0.80))
        pure_anchor_params = np.vstack((
            m.sample_prior_params(n_p_emp, self.rng, order_probs=emp_orders, balanced_context=True),
            m.sample_prior_params(max(1, n_pure_anchor - n_p_emp), self.rng, order_probs=temp_op, balanced_context=True),
        ))
        n_s_emp = int(round(n_spread_bank * 0.75))
        spread_anchor_bank = np.vstack((
            m.sample_prior_params(n_s_emp, self.rng, order_probs=emp_orders, balanced_context=True),
            m.sample_prior_params(max(1, n_spread_bank - n_s_emp), self.rng, order_probs=temp_op, balanced_context=True),
        ))

        # --- Stream C1 Seeds: 0-ODE 1D Continuous Fiber Sweeps ---
        fiber_seeds = []
        top_bad_idx = np.argsort(-severity, kind='stable')[:min(len(severity), cfg.cliff_fiber_count * 2)]
        for idx in top_bad_idx:
            uids = unit_topos[int(idx)]
            if not uids or len(uids) > max_k:
                continue
            sids = tuple(sorted(sid for uid in uids for sid in m.units[uid].submode_ids))
            fiber_sids = [sid for sid in sids if m.submodes[sid].is_fiber]
            if fiber_sids:
                fiber_seeds.append((uids, u_maps[int(idx)], ctx_maps[int(idx)], fiber_sids))
            if len(fiber_seeds) >= cfg.cliff_fiber_count // 2:
                break
        extra_pool = stream_a_meta + stream_b_meta
        self.rng.shuffle(extra_pool)
        seen_fiber_keys = {(uids, fs[0]) for uids, _, _, fs in fiber_seeds}
        for uids, u_ov, ctx_ov in extra_pool:
            sids = [sid for uid in uids for sid in m.units[uid].submode_ids]
            fiber_sids = [sid for sid in sids if m.submodes[sid].is_fiber]
            if not fiber_sids:
                continue
            target_f = fiber_sids[int(self.rng.integers(len(fiber_sids)))]
            key = (uids, target_f)
            if key in seen_fiber_keys:
                continue
            seen_fiber_keys.add(key)
            u_by_block = {m.submodes[sid].block_id: val for sid, val in u_ov.items()}
            fiber_seeds.append((uids, u_by_block, ctx_ov, [target_f]))
            if len(fiber_seeds) >= cfg.cliff_fiber_count:
                break

        # --- Stream C2 Seeds: 0-ODE Discrete-Motif Counterfactual Toggle Pairs (symmetric to C1 fibers!) ---
        discrete_units = [u.unit_id for u in m.units if u.count > 0 and (not u.is_fiber)]
        discrete_seeds = []
        if discrete_units and cfg.discrete_cliff_count > 0:
            dw = np.array([max(float(u_main[uid]), 1e-6) for uid in discrete_units], dtype=np.float64)
            dw /= dw.sum()
            cand_bg = [(unit_topos[int(i)], ctx_maps[int(i)]) for i in top_bad_idx] + [(u, c) for u, _, c in extra_pool]
            seen_disc = set()
            for uids, ctx_ov in cand_bg:
                if len(discrete_seeds) >= cfg.discrete_cliff_count:
                    break
                if not uids:
                    continue
                ctx_idx = m.context_idx_from_values(ctx_ov) if (m.context_vars and ctx_ov) else {}
                base_u = list(uids)
                # Keep base background <= max_k - 1 so toggling discrete unit ON stays strictly <= max_k
                while len(base_u) >= max_k and len(base_u) > 1:
                    base_u.pop(int(self.rng.integers(len(base_u))))
                elig_d = [uid for uid in discrete_units if m.can_add_unit(base_u, uid) and m.unit_allows_context(uid, ctx_idx)]
                if not elig_d:
                    continue
                ew = np.array([max(float(u_main[uid]), 1e-6) for uid in elig_d], dtype=np.float64)
                ew /= ew.sum()
                toggle_uid = int(self.rng.choice(elig_d, p=ew))
                key = (tuple(sorted(base_u)), toggle_uid, tuple(sorted(ctx_idx.items())))
                if key in seen_disc:
                    continue
                seen_disc.add(key)
                discrete_seeds.append((tuple(sorted(base_u)), tuple(sorted(base_u + [toggle_uid])), ctx_ov))

        return (
            np.asarray(stream_a_params, dtype=np.float64) if stream_a_params else np.empty((0, m.param_dim)),
            np.asarray(stream_b_params, dtype=np.float64) if stream_b_params else np.empty((0, m.param_dim)),
            fiber_seeds,
            discrete_seeds,
            pure_anchor_params,
            spread_anchor_bank,
            cov_ratio,
            dict(
                unit_cov_ratio_min_max=[round(float(cov_ratio.min()), 2), round(float(cov_ratio.max()), 2)] if len(cov_ratio) else [],
                unique_labeled_topologies=int(len(support_counts)),
            ),
        )

    def _sweep_sparse_cliffs(self, fiber_seeds, discrete_seeds, predictor, domain):
        """Dual 0-ODE bifurcation sweeping: (C1) 1D continuous dosage fibers + (C2) discrete knockout toggles."""
        m = self.manifold
        cfg = self.config
        bracket_params = []
        bracket_boosts = []
        n_jump_cliffs = 0

        # --- C1: Continuous 1D Fiber Sweeps ---
        if fiber_seeds:
            k_pts = max(5, int(cfg.cliff_sweep_points))
            u_grid = np.linspace(0.04, 0.96, k_pts)
            sweep_params = []
            sweep_specs = []
            for uids, u_by_block, ctx_ov, fiber_sids in fiber_seeds:
                target_f = int(fiber_sids[0])
                base_u = {}
                for uid in uids:
                    for sid in m.units[uid].submode_ids:
                        if sid != target_f and m.submodes[sid].is_fiber:
                            b = m.submodes[sid].block_id
                            base_u[sid] = float(u_by_block.get(b, self.rng.uniform(0.05, 0.95)))
                base_p = m.compose_units(uids, self.rng, u_overrides=base_u, context_overrides=ctx_ov, balanced_context=True)
                sm = m.submodes[target_f]
                fiber_vals = sm.sweep(u_grid)
                block_cols = list(sm.cols)
                for row_v in fiber_vals:
                    p_pt = base_p.copy()
                    p_pt[block_cols] = row_v
                    sweep_params.append(p_pt)
                sweep_specs.append((base_p, target_f))

            sweep_view = self._prepare_pool_view(np.asarray(sweep_params, dtype=np.float64), domain)
            norm_preds = [pn.cpu() for _, pn in predictor.batches(sweep_view)]
            raw_pn = torch.cat(norm_preds, dim=0)
            all_pn = raw_pn.reshape(len(sweep_specs), k_pts, -1)
            step_l2 = (all_pn[:, 1:, :] - all_pn[:, :-1, :]).square().mean(dim=-1).sqrt().numpy()
            diff_t = raw_pn[:, :, :-1] - raw_pn[:, :, 1:]
            sharp = (diff_t > 0.75).float()
            onset = sharp.clone()
            onset[:, :, 1:] = sharp[:, :, 1:] * (1.0 - sharp[:, :, :-1])
            j_cnt = (onset.sum(dim=(1, 2)) / max(float(raw_pn.shape[1]), 1.0)).reshape(len(sweep_specs), k_pts).numpy()
            jump_step = np.abs(j_cnt[:, 1:] - j_cnt[:, :-1])

            med_step = max(float(np.median(step_l2)), 1e-6)
            cliff_mat = (step_l2 / med_step) + 2.0 * jump_step
            peak_cliff = cliff_mat.max(axis=1)
            peak_idx = cliff_mat.argmax(axis=1)
            med_peak = max(float(np.median(peak_cliff)), 1e-6)

            delta = float(cfg.cliff_bracket_delta)
            for f_i, (base_p, target_f) in enumerate(sweep_specs):
                j_star = int(peak_idx[f_i])
                ratio = float(peak_cliff[f_i] / med_peak)
                has_jump = bool(jump_step[f_i, j_star] > 0.01)
                if has_jump:
                    n_jump_cliffs += 1
                u_mid = 0.5 * (float(u_grid[j_star]) + float(u_grid[j_star + 1]))
                u_list = ([max(0.01, u_mid - delta), u_mid, min(0.99, u_mid + delta)]
                          if (has_jump or ratio >= 1.15) else [u_mid])
                sm = m.submodes[target_f]
                pts = sm.sweep(u_list)
                cols = list(sm.cols)
                boost = max(0.0, min(1.8, (ratio - 1.0) + (0.7 if has_jump else 0.0)))
                for row_v in pts:
                    p_pt = base_p.copy()
                    p_pt[cols] = row_v
                    bracket_params.append(p_pt)
                    bracket_boosts.append(boost)

        # --- C2: Discrete-Motif Counterfactual Toggle Sweeps ---
        n_disc_cliffs = 0
        if discrete_seeds:
            pair_params = []
            pair_on_pts = []
            for base_u, on_u, ctx_ov in discrete_seeds:
                p_off = m.compose_units(base_u, self.rng, context_overrides=ctx_ov, balanced_context=True)
                p_on = m.compose_units(on_u, self.rng, context_overrides=ctx_ov, balanced_context=True)
                pair_params.extend((p_off, p_on))
                pair_on_pts.append(p_on)
            d_view = self._prepare_pool_view(np.asarray(pair_params, dtype=np.float64), domain)
            d_preds = torch.cat([pn.cpu() for _, pn in predictor.batches(d_view)], dim=0)
            p_off_t = d_preds[0::2]
            p_on_t = d_preds[1::2]
            delta_l2 = (p_on_t - p_off_t).square().mean(dim=(1, 2)).sqrt().numpy()
            med_dl2 = max(float(np.median(delta_l2)), 1e-6)
            for i_d, p_on in enumerate(pair_on_pts):
                ratio_d = float(delta_l2[i_d] / med_dl2)
                if ratio_d >= 1.05:
                    n_disc_cliffs += 1
                    bracket_params.append(p_on)
                    bracket_boosts.append(max(0.0, min(1.5, ratio_d - 0.8)))

        return (
            np.asarray(bracket_params, dtype=np.float64) if bracket_params else np.empty((0, m.param_dim)),
            np.asarray(bracket_boosts, dtype=np.float64) if bracket_boosts else np.empty(0, dtype=np.float64),
            dict(
                fibers_swept=int(len(fiber_seeds)),
                jump_cliffs_detected=int(n_jump_cliffs),
                discrete_cliffs_detected=int(n_disc_cliffs),
                bracket_candidates=int(len(bracket_params)),
            ),
        )

    def _synthesize_dense_streams(self, inputs, labeled_info, domain, budget):
        """Seamless fallback for dense continuous domains (e.g. LHS [0, 1]^141)."""
        cfg = self.config
        severity = labeled_info['severity']
        u_train = domain.encode(inputs.params, rng=self.rng)
        bad_prob = np.power(np.maximum(severity, 1e-4), 1.15)
        bad_prob /= bad_prob.sum()

        total_anc = min(0.85, float(cfg.pure_anchor_fraction + cfg.spread_anchor_fraction))
        n_guided = max(64, int(round(budget * (1.0 - total_anc) * cfg.candidate_multiplier)))
        n_pure = max(16, int(round(budget * 1.15 * cfg.pure_anchor_fraction * 1.35)))
        n_spread = max(64, int(round(budget * 1.15 * cfg.spread_anchor_fraction * 3.0)))
        d = u_train.shape[1]

        u_guided = np.empty((n_guided, d), dtype=np.float64)
        for i in range(n_guided):
            pa = int(self.rng.choice(len(u_train), p=bad_prob))
            if self.rng.random() < 0.5:
                pb = int(self.rng.choice(len(u_train), p=bad_prob))
                alpha = float(self.rng.uniform(0.1, 0.9))
                base = alpha * u_train[pa] + (1.0 - alpha) * u_train[pb]
                sigma = 0.06
            else:
                base = u_train[pa]
                sigma = 0.12 if self.rng.random() < 0.6 else 0.25
            u_guided[i] = np.clip(base + self.rng.normal(0.0, sigma, size=d), 0.0, 1.0)

        return (
            domain.decode(u_guided),
            domain.decode(domain.sample_prior_u(n_pure, rng=self.rng)),
            domain.decode(domain.sample_prior_u(n_spread, rng=self.rng)),
        )

    def _prepare_pool_view(self, params_mat, domain):
        if not len(params_mat):
            n_vars = len(domain.backend.prepare_initial_conditions({})[1])
            return PoolInputs(
                np.empty(0, dtype=int),
                np.empty((0, len(domain.param_names)), dtype=np.float32),
                np.empty((0, n_vars), dtype=np.float32),
            )
        inits = [domain.backend.prepare_initial_conditions(
            {k: float(row[j]) for j, k in enumerate(domain.param_names)}
        )[1] for row in params_mat]
        return PoolInputs(np.arange(len(params_mat)), params_mat.astype(np.float32), np.asarray(inits, dtype=np.float32))

    def plan_round(self, inputs, truth, predictor, domain, budget):
        """Plan an entire round of zero-lev, motif-faithful, trajectory-diverse COMPASS v3 queries."""
        self.cycles += 1
        budget = int(budget)
        cfg = self.config
        sketch_dim = min(int(cfg.sketch_dim), 512)
        device = getattr(predictor, 'device', self.device)

        # 1. Score all currently labeled training samples (regime-symmetric severity + dynamical summaries)
        labeled_info = labeled_badcase_metrics(predictor, inputs, truth, sketch_dim=sketch_dim)
        labeled_summary = labeled_info['summary']
        is_sparse_ready = bool(self.manifold.is_sparse and len(self.manifold.units) > 0)
        labeled_unit_mat = self.manifold.decompose_matrix(inputs.params)[0] if is_sparse_ready else None

        # 2. Synthesize 0-ODE on-manifold candidate streams
        if is_sparse_ready:
            p_a, p_b, fiber_seeds, discrete_seeds, p_pure_anc, p_spread_bank, cov_ratio, attr_diag = (
                self._synthesize_sparse_streams(inputs, labeled_info, budget)
            )
            p_c, c_boost, cliff_diag = self._sweep_sparse_cliffs(fiber_seeds, discrete_seeds, predictor, domain)
            guided_streams = [
                ('recomb', p_a, np.zeros(len(p_a), dtype=np.float64)),
                ('order_epistasis', p_b, np.zeros(len(p_b), dtype=np.float64)),
                ('cliff_bracket', p_c, c_boost),
            ]
        else:
            p_guided, p_pure_anc, p_spread_bank = self._synthesize_dense_streams(inputs, labeled_info, domain, budget)
            guided_streams = [('dense_guided', p_guided, np.zeros(len(p_guided), dtype=np.float64))]
            cov_ratio = np.empty(0, dtype=np.float64)
            attr_diag = {}
            cliff_diag = {}

        # 3. Filter strictly through ContinuousBuddingDomain anti-collision guard
        plan_total = int(np.ceil(budget * 1.15))
        n_pure_pick = min(plan_total, max(1, int(round(plan_total * cfg.pure_anchor_fraction))))
        n_spread_pick = min(plan_total - n_pure_pick, max(1, int(round(plan_total * cfg.spread_anchor_fraction))))
        n_guided_pick = max(0, plan_total - n_pure_pick - n_spread_pick)

        # 3a. Pure causal-motif prior anchors (no selector distortion -> exact P3/P4 & Easycase preservation)
        pure_c, pure_s, pure_u = domain.make_candidates(domain.encode(p_pure_anc, rng=self.rng), tag='compass_pure_anchor')
        local_seen = set(pure_s)
        if len(pure_c) < n_pure_pick:
            ec, es, eu = domain.sample_prior_candidates(n_pure_pick - len(pure_c) + 16, rng=self.rng, tag='compass_pure_anchor')
            for ci, si, ui in zip(ec, es, eu):
                if si not in local_seen:
                    local_seen.add(si)
                    pure_c.append(ci)
                    pure_s.append(si)
                    pure_u = np.vstack((pure_u, ui[None, :])) if len(pure_u) else ui[None, :]
        pure_sel_n = min(n_pure_pick, len(pure_c))
        chosen_pure = [(pure_c[i], pure_s[i], 'pure_anchor') for i in range(pure_sel_n)]
        pure_p_sel = domain.decode(pure_u[:pure_sel_n]) if pure_sel_n else np.empty((0, self.manifold.param_dim))

        # 3b. Dynamical-response spread anchor bank
        spr_c, spr_s, spr_u = domain.make_candidates(
            domain.encode(p_spread_bank, rng=self.rng), tag='compass_spread_anchor', extra_seen=local_seen
        )
        local_seen.update(spr_s)

        # 3c. Guided badcase & bifurcation candidate bank
        g_cands, g_sigs, g_u_chunks, g_tags, g_boost = [], [], [], [], []
        for s_tag, p_mat, b_arr in guided_streams:
            if not len(p_mat):
                continue
            u_raw = domain.encode(p_mat, rng=self.rng)
            start_prop_idx = int(domain.next_index)
            c_acc, s_acc, u_acc = domain.make_candidates(u_raw, tag=f'compass_{s_tag}', extra_seen=local_seen)
            if not c_acc:
                continue
            local_seen.update(s_acc)
            g_cands.extend(c_acc)
            g_sigs.extend(s_acc)
            g_u_chunks.append(u_acc)
            g_tags.extend([s_tag] * len(c_acc))
            for ci in c_acc:
                orig_row = int(ci.metadata['generation_proposal_index']) - start_prop_idx
                g_boost.append(float(b_arr[orig_row]) if 0 <= orig_row < len(b_arr) else 0.0)
        g_u_arr = np.vstack(g_u_chunks) if g_u_chunks else np.empty((0, domain.latent_dim), dtype=np.float64)
        g_boost_arr = np.asarray(g_boost, dtype=np.float64) if g_boost else np.empty(0, dtype=np.float64)

        # Build conditioned dynamical-response set L U PureAnchors
        if len(pure_p_sel) > 0:
            pure_view = self._prepare_pool_view(pure_p_sel, domain)
            _, pure_sum, _, _ = forward_latent_and_summary(predictor, pure_view, sketch_dim=sketch_dim, need_physical=False)
            cond_summary = np.vstack((labeled_summary, pure_sum)) if len(labeled_summary) else pure_sum
            if is_sparse_ready and labeled_unit_mat is not None:
                cond_unit_mat = np.vstack((labeled_unit_mat, self.manifold.decompose_matrix(pure_p_sel)[0]))
            else:
                cond_unit_mat = None
        else:
            cond_summary = labeled_summary
            cond_unit_mat = labeled_unit_mat

        # 4. Select Dynamical-Response Spread Anchors (zero lev_ll!)
        chosen_spread = []
        if len(spr_c) > 0 and n_spread_pick > 0:
            spr_p_mat = domain.decode(spr_u)
            spr_view = self._prepare_pool_view(spr_p_mat, domain)
            _, spr_sum, _, _ = forward_latent_and_summary(predictor, spr_view, sketch_dim=sketch_dim, need_physical=False)
            spr_unit_mat = self.manifold.decompose_matrix(spr_p_mat)[0] if is_sparse_ready else None
            spr_sel = trajectory_response_diverse_select(
                spr_sum, min(n_spread_pick, len(spr_c)),
                labeled_summary=cond_summary,
                cand_unit_mat=spr_unit_mat,
                labeled_unit_mat=cond_unit_mat,
                risk_weights=None,
                beta=cfg.diversity_beta,
                topo_weight=cfg.topo_weight,
                rng=self.rng,
                device=device,
            )
            chosen_spread = [(spr_c[int(i)], spr_s[int(i)], 'spread_anchor') for i in spr_sel]
            if len(spr_sel):
                cond_summary = np.vstack((cond_summary, spr_sum[spr_sel])) if len(cond_summary) else spr_sum[spr_sel]
                if is_sparse_ready and cond_unit_mat is not None and spr_unit_mat is not None:
                    cond_unit_mat = np.vstack((cond_unit_mat, spr_unit_mat[spr_sel]))

        chosen_anchors = chosen_pure + chosen_spread
        self.rng.shuffle(chosen_anchors)

        # 5. Select Guided Badcase & Dual-Bifurcation Quota via Coverage-Balanced Ridge+RelPRE & Trajectory Diversity
        chosen_guided = []
        ridge_r2 = 0.0
        phys_active = False
        stream_counts = Counter()
        if len(g_cands) > 0 and n_guided_pick > 0:
            g_p_mat = domain.decode(g_u_arr)
            g_view = self._prepare_pool_view(g_p_mat, domain)
            g_lat, g_sum, _, _ = forward_latent_and_summary(predictor, g_view, sketch_dim=sketch_dim, need_physical=False)
            s_phys, _, phys_active = calibrate_and_score_physics(
                predictor, inputs, g_view, seed=self.seed + self.cycles
            )
            r_ridge, ridge_r2 = fit_and_predict_ridge_risk(
                labeled_info['latent'], labeled_info['summary'], labeled_info['severity'],
                g_lat, g_sum,
            )
            r_phys_norm = s_phys / max(float(np.median(s_phys)), 1e-8)
            r_ridge_norm = r_ridge / max(float(np.median(r_ridge)), 1e-8)
            w_p = float(cfg.physics_weight) if phys_active else 0.0

            if is_sparse_ready:
                g_unit_mat, g_topos, _, _, _ = self.manifold.decompose_matrix(g_p_mat)
                # Direct unit-level inverse-coverage damping inside final risk (prevents 2x/OE 3x snowballing)
                cov_damp = np.ones(len(g_cands), dtype=np.float64)
                if len(cov_ratio):
                    inv_sqrt_cov = 1.0 / np.sqrt(cov_ratio)
                    for idx_g, uids in enumerate(g_topos):
                        if uids:
                            cov_damp[idx_g] = float(np.clip(np.mean(inv_sqrt_cov[list(uids)]), 0.50, 1.80))
            else:
                g_unit_mat = None
                cov_damp = np.ones(len(g_cands), dtype=np.float64)

            combined_risk = (
                np.power(np.maximum(r_phys_norm, 1e-3), w_p)
                * np.power(np.maximum(r_ridge_norm, 1e-3), 1.0 - w_p)
                * (1.0 + g_boost_arr)
                * cov_damp
            )
            g_sel = trajectory_response_diverse_select(
                g_sum, min(n_guided_pick, len(g_cands)),
                labeled_summary=cond_summary,
                cand_unit_mat=g_unit_mat,
                labeled_unit_mat=cond_unit_mat,
                risk_weights=combined_risk,
                alpha=cfg.risk_alpha,
                beta=cfg.diversity_beta,
                topo_weight=cfg.topo_weight,
                rng=self.rng,
                device=device,
            )
            for idx in g_sel:
                i = int(idx)
                chosen_guided.append((g_cands[i], g_sigs[i], g_tags[i]))
                stream_counts[g_tags[i]] += 1

        # Interleave anchors & guided queries cleanly
        combined = []
        ia, ig = 0, 0
        total_plan = len(chosen_anchors) + len(chosen_guided)
        for _ in range(total_plan):
            want_anchor = (ia < len(chosen_anchors)) and (
                ig >= len(chosen_guided) or (ia / max(len(chosen_anchors), 1)) <= (ig / max(len(chosen_guided), 1))
            )
            if want_anchor:
                combined.append(chosen_anchors[ia])
                ia += 1
            else:
                combined.append(chosen_guided[ig])
                ig += 1

        self.planned = combined
        l0_vals = []
        unit_orders = []
        for cand, _, _ in combined[:budget]:
            vec = np.array([cand.overrides.get(k, self.manifold.wt[j]) for j, k in enumerate(domain.param_names)], dtype=np.float64)
            l0_vals.append(int(is_perturbed(vec, self.manifold.wt).sum()))
            if is_sparse_ready:
                sm_map, _ = self.manifold.decompose_row(vec)
                unit_orders.append(len(self.manifold.submodes_to_units(sm_map.values())))
        self.last_diagnostics = dict(
            version='compass_v3',
            cycle=int(self.cycles),
            manifold=self.manifold.summary(),
            planned_total=int(len(combined)),
            pure_anchor_planned=int(len(chosen_pure)),
            spread_anchor_planned=int(len(chosen_spread)),
            guided_planned=int(len(chosen_guided)),
            guided_streams=dict(stream_counts),
            planned_unit_orders=dict(sorted(Counter(unit_orders).items())) if unit_orders else {},
            mean_planned_l0=float(np.mean(l0_vals)) if l0_vals else 0.0,
            physics_modulation_active=bool(phys_active),
            ridge_log_severity_r2=float(ridge_r2),
            **attr_diag,
            **cliff_diag,
        )
        return self.last_diagnostics

    def pop_chunk(self, count, domain):
        """Pop `count` pre-planned collision-free candidates (refilling on-manifold if rare ODEs failed)."""
        count = int(count)
        chosen, sigs, tags = [], [], []
        while self.planned and len(chosen) < count:
            cand, sig, tag = self.planned.pop(0)
            if sig in domain.seen or sig in domain.forbidden:
                continue
            chosen.append(cand)
            sigs.append(sig)
            tags.append(tag)
        if len(chosen) < count:
            need = count - len(chosen)
            local_seen = set(sigs)
            p_extra = self.manifold.sample_prior_params(need * 3, self.rng, balanced_context=True)
            u_extra = domain.encode(p_extra, rng=self.rng)
            ec, es, _ = domain.make_candidates(u_extra, tag='compass_refill', extra_seen=local_seen)
            for ci, si in zip(ec, es):
                if len(chosen) == count:
                    break
                chosen.append(ci)
                sigs.append(si)
                tags.append('refill')
                local_seen.add(si)
            if len(chosen) < count:
                pc, ps, _ = domain.sample_prior_candidates(count - len(chosen), rng=self.rng, tag='compass_fallback')
                for ci, si in zip(pc, ps):
                    chosen.append(ci)
                    sigs.append(si)
                    tags.append('fallback')
        return chosen, sigs, dict(
            self.last_diagnostics,
            chunk_tags=dict(Counter(tags)),
            continuous_pool_free=True,
        )

    def state_dict(self):
        return dict(
            seed=self.seed,
            config=asdict(self.config),
            rng=self.rng.bit_generator.state,
            cycles=self.cycles,
            planned=self.planned,
            last_diagnostics=dict(self.last_diagnostics),
        )

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state['rng']
        self.cycles = int(state.get('cycles', 0))
        self.planned = list(state.get('planned', ()))
        self.last_diagnostics = dict(state.get('last_diagnostics', {}))
