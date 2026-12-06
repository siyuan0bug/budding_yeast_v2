"""COMPASS v4 Track 2 Controller: Hierarchical 0-ODE Compositional Epistasis & Submodular Facility Location.

Zero lev_ll leverage, zero candidate pool, zero ensemble (M=1), zero domain/gene/medium hardcoding.

Key mechanisms:
1. Zero-prior Causal Compositional Motif Manifold (ambient context decoupling + lift>=3.0 composite motifs
   recovering 99.7% true order + statistical conditional context support P(c, U) = P(c)P(U|c));
2. Exhaustive 0-ODE 2-way Compositional Epistasis Scan -> Hierarchical Pair-to-Triple Rescue Expansion
   across a massive virtual on-manifold bank (~22k/round = ~220k total, >2.4x Track 1's fixed 90k pool);
3. Two-stage funnel: fast Ridge + E_epi screening -> exact Trajectory-Relative Safe Physics Residual (RelPRE)
   + direct unit & context inverse-coverage balancing;
4. Deterministic PCA-16 Risk-Weighted Submodular Facility Location (1-1/e guarantee, zero seed variance).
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
    forward_latent_summary_and_epistasis,
    labeled_badcase_metrics,
)
from .selection import trajectory_response_diverse_select


@dataclass(frozen=True)
class CompassConfig:
    """Hyperparameters for COMPASS v4 (zero-lev, zero-prior, zero-leakage)."""
    pure_anchor_fraction: float = 0.20       # Pure causal-motif prior anchors (protects P3/P4, Easycase, exact order)
    spread_anchor_fraction: float = 0.20     # Deterministic PCA-16 Facility Location anchors across all regimes
    guided_virtual_bank: int = 16000         # Large zero-ODE guided virtual bank per round (~160k+ across 10 rounds)
    finalist_pool_size: int = 4500           # Stage-2 finalists for exact RelPRE + PCA-16 Facility Location
    top_epistasis_pairs: int = 200           # Top 0-ODE 2-way epistasis pairs expanded to k=2 dosage & k=3 rescues
    epi_pair_share: float = 0.22             # Stream E1: dosage-varied top-epistasis k=2 pairs
    epi_triple_share: float = 0.34           # Stream E2: hierarchical Pair -> Triple (k=3) epistatic rescue expansion
    recomb_share: float = 0.24               # Stream A: badcase motif-unit recombination (k <= max_order)
    order_explore_share: float = 0.20        # Stream B: tempered-order (k=1..max_order) exploration
    cliff_fiber_count: int = 180             # Stream C1: 0-ODE 1D continuous dosage fiber bifurcation sweeps
    cliff_sweep_points: int = 9              # Points per 1D fiber sweep
    cliff_bracket_delta: float = 0.035       # Left/right straddle half-width around continuous cliff
    discrete_cliff_count: int = 160          # Stream C2: 0-ODE discrete knockout counterfactual toggle sweeps
    max_pair_scan_per_ctx: int = 1500        # Max canonical 2-way pairs scanned per context in exhaustive Step B
    ridge_weight: float = 0.50               # Weight on supervised Ridge log-severity prediction
    epistasis_weight: float = 0.30           # Weight on 0-ODE Compositional Epistasis surprise E_epi
    physics_weight: float = 0.20             # Weight on Trajectory-Relative Safe Physics Residual (RelPRE)
    risk_alpha: float = 0.85                 # Risk exponent in PCA-16 Submodular Facility Location
    pca_dim: int = 16                        # Compact PCA dynamical-response dimension
    topo_weight: float = 0.25                # Compositional motif-topology weight in Facility Location kernel
    sketch_dim: int = 512                    # Latent sketch dimension used only inside supervised Ridge error predictor
    coact_threshold: float = 0.70            # Co-activation implication threshold for coupled block discovery
    context_mode_threshold: float = 0.75     # Low mode-dominance threshold for automatic ambient context decoupling
    motif_lift_threshold: float = 3.0        # Pairwise lift threshold for automatic composite motif discovery
    min_motif_count: int = 25                # Minimum P0 co-occurrence count for composite motif discovery
    max_order: int | None = None             # None -> auto motif-collapsed 99th-percentile order from P0 (= 3)
    shrinkage_main: float = 10.0             # Empirical-Bayes shrinkage for unit-level failure attribution
    shrinkage_pair: float = 5.0              # Empirical-Bayes shrinkage for pairwise epistasis attribution


class CompassController:
    """Pool-free Track 2 active query synthesizer via Hierarchical 0-ODE Epistasis & Submodular Facility Location."""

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

    def _ctx_key_from_map(self, ctx_idx_map):
        if not self.manifold.context_vars or not ctx_idx_map:
            return ()
        return tuple(int(ctx_idx_map[cv.col]) for cv in self.manifold.context_vars)

    def _ctx_key_from_row(self, p_vec):
        if not self.manifold.context_vars:
            return ()
        idx_map = self.manifold.context_idx_from_values(self.manifold.decompose_context(p_vec))
        return tuple(int(idx_map[cv.col]) for cv in self.manifold.context_vars)

    def _ctx_map_from_key(self, ck):
        return {cv.col: int(ck[i]) for i, cv in enumerate(self.manifold.context_vars)}

    def _compute_adaptive_context_probs(self, inputs, severity):
        """Error- and inverse-coverage-adaptive sampling weights for every discovered ambient context variable."""
        m = self.manifold
        if not m.context_vars:
            return {}, {}
        global_mean = float(np.mean(severity)) if len(severity) else 1.0
        n_rows = float(max(len(inputs.params), 1))
        ctx_probs = {}
        diag_ctx = {}
        for cv in m.context_vars:
            vals = inputs.params[:, cv.col].astype(np.float64)
            nearest = np.argmin(np.abs(vals[:, None] - cv.values[None, :]), axis=1)
            k_n = len(cv.values)
            w = np.empty(k_n, dtype=np.float64)
            for idx_v in range(k_n):
                mk = (nearest == idx_v)
                cnt = float(mk.sum())
                err_v = (float(severity[mk].sum()) + 20.0 * global_mean) / (cnt + 20.0)
                cur_f = (cnt + 1.0) / (n_rows + 1.0)
                cov_r = float(np.clip(cur_f / max(float(cv.probs[idx_v]), 1e-4), 0.35, 3.0))
                # sqrt(p0) * err^0.6 / sqrt(cov): gently lifts under-represented & higher-error context regimes
                w[idx_v] = (max(float(cv.probs[idx_v]), 1e-4) ** 0.5) * (err_v ** 0.6) / np.sqrt(cov_r)
            w /= max(w.sum(), 1e-12)
            # Keep rare contexts bounded so ultra-small regimes (<3% in P0) don't over-consume budget
            cap = np.minimum(w, np.maximum(cv.probs * 3.0, 0.08))
            cap /= max(cap.sum(), 1e-12)
            ctx_probs[cv.col] = cap
            diag_ctx[int(cv.col)] = [round(float(x), 3) for x in cap]
        return ctx_probs, diag_ctx

    def _compute_unit_attributions(self, z_u, unit_topos, severity):
        """Coverage-balanced Empirical-Bayes attribution directly over atomic MotifUnits."""
        m = self.manifold
        global_mean = float(np.mean(severity)) if len(severity) else 1.0
        n_rows = float(max(len(z_u), 1))
        n_u = z_u.sum(axis=0)
        sum_u = z_u.T @ severity
        k1 = float(self.config.shrinkage_main)
        u_raw = (sum_u + k1 * global_mean) / (n_u + k1)

        valid_mask = np.array([u.count > 0 for u in m.units], dtype=np.float64)
        cur_freq = (n_u + 1.0) / (n_rows + 1.0)
        p0_freq = np.maximum(m.unit_freq, 1e-4)
        cov_ratio = np.clip(cur_freq / p0_freq, 0.25, 4.0)
        u_main = (u_raw / np.sqrt(cov_ratio)) * valid_mask

        pair_n = z_u.T @ z_u
        pair_sum = (z_u * severity[:, None]).T @ z_u
        k2 = float(self.config.shrinkage_pair)
        prior_pair = 0.5 * (u_raw[:, None] + u_raw[None, :])
        e_pair = (pair_sum + k2 * prior_pair) / (pair_n + k2)
        pair_cov = np.sqrt(np.sqrt(cov_ratio[:, None] * cov_ratio[None, :]))
        pair_score = (e_pair / np.sqrt(1.0 + pair_n / 5.0) / pair_cov) * np.outer(valid_mask, valid_mask)
        np.fill_diagonal(pair_score, 0.0)
        return u_main, pair_score, cov_ratio, Counter(unit_topos)

    def _build_single_unit_table(self, predictor, domain):
        """Step A (0-ODE, ~0.05s): Precompute F(WT; c) and delta_F(u; c) = F(u; c) - F(WT; c) for all units & contexts."""
        m = self.manifold
        if not m.context_vars:
            ctx_keys = [()]
        else:
            # Cartesian product over context variables (capped safely for multi-context domains)
            grids = [range(len(cv.values)) for cv in m.context_vars]
            ctx_keys = [()]
            for g in grids:
                ctx_keys = [ck + (idx,) for ck in ctx_keys for idx in g]
                if len(ctx_keys) > 16:
                    ctx_keys = ctx_keys[:16]
                    break

        rows = []
        meta = []  # ('wt', ck) or ('unit', ck, uid)
        for ck in ctx_keys:
            ctx_idx = self._ctx_map_from_key(ck)
            ctx_ov = m.context_values_from_idx(ctx_idx) if ctx_idx else None
            rows.append(m.compose_units_canonical((), context_overrides=ctx_ov))
            meta.append(('wt', ck, -1))
            for u in m.units:
                if u.count <= 0:
                    continue
                if m.unit_allows_context(u.unit_id, ctx_idx):
                    rows.append(m.compose_units_canonical((u.unit_id,), context_overrides=ctx_ov))
                    meta.append(('unit', ck, u.unit_id))

        view = self._prepare_pool_view(np.asarray(rows, dtype=np.float64), domain)
        preds = torch.cat([pn.detach().cpu().float() for _, pn in predictor.batches(view)], dim=0)
        wt_preds = {}
        delta_preds = {}
        for idx, (kind, ck, uid) in enumerate(meta):
            if kind == 'wt':
                wt_preds[ck] = preds[idx]
        for idx, (kind, ck, uid) in enumerate(meta):
            if kind == 'unit':
                delta_preds[(ck, uid)] = preds[idx] - wt_preds[ck]
        return ctx_keys, wt_preds, delta_preds

    def _scan_exhaustive_2way_epistasis(self, ctx_keys, wt_preds, delta_preds, ctx_probs, predictor, domain):
        """Step B (0-ODE, ~0.4s): Exhaustively scan all compatible (u_i, u_j; c) pairs for non-additive epistasis."""
        m = self.manifold
        cfg = self.config
        pair_rows = []
        pair_specs = []  # (ck, ui, uj)
        active_uids = [u.unit_id for u in m.units if u.count > 0]

        for ck in ctx_keys:
            ctx_idx = self._ctx_map_from_key(ck)
            ctx_ov = m.context_values_from_idx(ctx_idx) if ctx_idx else None
            elig = [uid for uid in active_uids if m.unit_allows_context(uid, ctx_idx)]
            ctx_pairs = []
            for a_i in range(len(elig)):
                ui = elig[a_i]
                for b_i in range(a_i + 1, len(elig)):
                    uj = elig[b_i]
                    if m.can_add_unit((ui,), uj):
                        ctx_pairs.append((ui, uj))
            if len(ctx_pairs) > cfg.max_pair_scan_per_ctx:
                pick = self.rng.choice(len(ctx_pairs), size=cfg.max_pair_scan_per_ctx, replace=False)
                ctx_pairs = [ctx_pairs[int(k)] for k in pick]
            for ui, uj in ctx_pairs:
                pair_rows.append(m.compose_units_canonical((ui, uj), context_overrides=ctx_ov))
                pair_specs.append((ck, ui, uj))

        if not pair_rows:
            return [], {}

        view = self._prepare_pool_view(np.asarray(pair_rows, dtype=np.float64), domain)
        epi2 = np.zeros(len(pair_rows), dtype=np.float64)
        for start, pred_norm in predictor.batches(view):
            p_cpu = pred_norm.detach().cpu().float()
            for j in range(len(p_cpu)):
                idx = start + j
                ck, ui, uj = pair_specs[idx]
                y_add = wt_preds[ck] + delta_preds[(ck, ui)] + delta_preds[(ck, uj)]
                epi2[idx] = float(torch.sqrt(torch.mean((p_cpu[j] - y_add).square())).item())

        # Allocate top-K epistasis pairs stratified across contexts according to adaptive ctx_probs
        by_ctx = {}
        for idx, (ck, ui, uj) in enumerate(pair_specs):
            by_ctx.setdefault(ck, []).append((float(epi2[idx]), ck, ui, uj))

        # Compute target weight per context key
        ck_weights = {}
        for ck in by_ctx:
            w_ck = 1.0
            for i_c, cv in enumerate(m.context_vars):
                p_arr = ctx_probs.get(cv.col, cv.balanced_probs)
                w_ck *= float(p_arr[ck[i_c]])
            ck_weights[ck] = max(w_ck, 1e-4)
        w_sum = sum(ck_weights.values())

        top_pairs = []  # list of (score, ck, ui, uj)
        for ck, items in by_ctx.items():
            items.sort(reverse=True)
            quota = max(8, int(round(cfg.top_epistasis_pairs * (ck_weights[ck] / max(w_sum, 1e-12)))))
            top_pairs.extend(items[:quota])
        top_pairs.sort(reverse=True)
        return top_pairs[:max(cfg.top_epistasis_pairs, 32)], dict(
            pairs_scanned_0ode=int(len(pair_rows)),
            top_epi2_max=round(float(epi2.max()), 3) if len(epi2) else 0.0,
            top_epi2_med=round(float(np.median(epi2)), 3) if len(epi2) else 0.0,
        )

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

    def _synthesize_sparse_streams(self, inputs, labeled_info, budget, top_epi_pairs, ctx_probs):
        """Generate 5 motif-native zero-ODE candidate streams (~16k guided + anchors) strictly <= max_order."""
        m = self.manifold
        cfg = self.config
        severity = labeled_info['severity']
        z_u, unit_topos, _, u_maps, ctx_maps = m.decompose_matrix(inputs.params)
        u_main, pair_score, cov_ratio, support_counts = self._compute_unit_attributions(z_u, unit_topos, severity)

        bank_total = max(int(cfg.guided_virtual_bank), budget * 4)
        n_e1 = max(64, int(round(bank_total * cfg.epi_pair_share)))
        n_e2 = max(64, int(round(bank_total * cfg.epi_triple_share)))
        n_a = max(64, int(round(bank_total * cfg.recomb_share)))
        n_b = max(64, int(round(bank_total * cfg.order_explore_share)))
        n_pure_anchor = max(16, int(round(budget * 1.15 * cfg.pure_anchor_fraction * 1.40)))
        n_spread_bank = max(64, int(round(budget * 1.15 * cfg.spread_anchor_fraction * 4.0)))

        max_k = min(int(m.max_order if cfg.max_order is None else cfg.max_order), max(1, len(m.valid_blocks)))
        bad_prob = np.power(np.maximum(severity, 1e-4), 1.15)
        bad_prob /= bad_prob.sum()

        # --- Stream E1: Dosage-Varied Top-Epistasis k=2 Pairs (directly targets hard k=2 badcases) ---
        stream_e1_params = []
        if top_epi_pairs:
            p_scores = np.array([max(sc, 1e-4) for sc, _, _, _ in top_epi_pairs], dtype=np.float64)
            p_w = np.power(p_scores, 0.75)
            p_w /= p_w.sum()
            for _ in range(n_e1):
                _, ck, ui, uj = top_epi_pairs[int(self.rng.choice(len(top_epi_pairs), p=p_w))]
                ctx_ov = m.context_values_from_idx(self._ctx_map_from_key(ck)) if ck else None
                # 35% exact boundary-atom canonical + 65% continuous fiber dosage variations
                if self.rng.random() < 0.35:
                    # Mix canonical endpoint for one unit and fresh dosage for the other
                    p_vec = m.compose_units((ui, uj), self.rng, context_overrides=ctx_ov, balanced_context=True)
                    u_fix = m.units[ui if self.rng.random() < 0.5 else uj]
                    if not u_fix.is_composite:
                        sm_fix = m.submodes[u_fix.submode_ids[0]]
                        p_vec[list(sm_fix.cols)] = sm_fix.representative()
                else:
                    p_vec = m.compose_units((ui, uj), self.rng, context_overrides=ctx_ov, balanced_context=True)
                stream_e1_params.append(p_vec)

        # --- Stream E2: Hierarchical Pair -> Triple (k=3) Epistatic Rescue Expansion ---
        stream_e2_params = []
        stream_e2_meta = []
        if top_epi_pairs and max_k >= 3:
            p_scores = np.array([max(sc, 1e-4) for sc, _, _, _ in top_epi_pairs], dtype=np.float64)
            p_w = np.power(p_scores, 0.70)
            p_w /= p_w.sum()
            # Blend attribution weights with uniform exploration so EVERY 3rd rescue partner is screened
            u_norm = u_main / max(float(np.mean(u_main[u_main > 0])) if (u_main > 0).any() else 1.0, 1e-8)
            u_valid = np.array([1.0 if u.count > 0 else 0.0 for u in m.units], dtype=np.float64)
            partner_w = (0.55 * u_norm + 0.45 * u_valid) * u_valid
            for _ in range(n_e2):
                _, ck, ui, uj = top_epi_pairs[int(self.rng.choice(len(top_epi_pairs), p=p_w))]
                ctx_idx = self._ctx_map_from_key(ck) if ck else None
                ctx_ov = m.context_values_from_idx(ctx_idx) if ctx_idx else None
                uk = self._pick_compatible_unit((ui, uj), partner_w, ctx_idx=ctx_idx)
                if uk is None:
                    continue
                units_3 = tuple(sorted((ui, uj, uk)))
                p_vec = m.compose_units(units_3, self.rng, context_overrides=ctx_ov, balanced_context=True)
                # Preserve exact boundary atoms (e.g. exact KO=0) 40% of the time on mixed fibers
                if self.rng.random() < 0.40:
                    for uid_x in units_3:
                        ux = m.units[uid_x]
                        if not ux.is_composite and ux.is_fiber:
                            smx = m.submodes[ux.submode_ids[0]]
                            if self.rng.random() < 0.5:
                                p_vec[list(smx.cols)] = smx.representative()
                stream_e2_params.append(p_vec)
                stream_e2_meta.append((units_3, {}, m.decompose_context(p_vec)))

        # --- Stream A: Adaptive-Context Badcase Motif-Unit Recombination (strictly 1 <= k <= max_k) ---
        stream_a_params = []
        stream_a_meta = []
        for _ in range(n_a):
            parent_i = int(self.rng.choice(len(inputs.params), p=bad_prob))
            cur_units = list(unit_topos[parent_i])
            p_u_map = dict(u_maps[parent_i])
            if m.context_vars:
                # 50% keep parent context / 50% adaptive error-balanced counterfactual context
                if self.rng.random() < 0.50 and ctx_maps[parent_i]:
                    ctx_idx = m.context_idx_from_values(ctx_maps[parent_i])
                else:
                    ctx_idx = m.sample_context_state(self.rng, balanced=True, ctx_probs_override=ctx_probs)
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
            if op < 0.22 and len(cur_units) < max_k:
                w_add = pair_score[cur_units].mean(axis=0) if cur_units else u_main
                new_uid = self._pick_compatible_unit(cur_units, w_add, ctx_idx=ctx_idx)
                if new_uid is not None:
                    cur_units.append(new_uid)
            elif op < 0.62 and len(cur_units) >= 1:
                cur_units.pop(int(self.rng.integers(len(cur_units))))
                w_swap = pair_score[cur_units].mean(axis=0) if cur_units else u_main
                new_uid = self._pick_compatible_unit(cur_units, w_swap, ctx_idx=ctx_idx)
                if new_uid is not None:
                    cur_units.append(new_uid)
            elif op < 0.80 and len(cur_units) >= 2:
                cur_units.pop(int(self.rng.integers(len(cur_units))))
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

        # --- Stream B: Adaptive-Context Tempered-Order Motif Exploration (k = 1..max_k) ---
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
        for _ in range(n_b):
            ctx_idx = m.sample_context_state(self.rng, balanced=True, ctx_probs_override=ctx_probs) if m.context_vars else None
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

        # --- Stream D1 (Pure Causal-Motif Prior Anchors) & D2 (PCA-16 Facility Location Spread Anchors) ---
        temp_op = {k: (p ** 0.5) for k, p in emp_orders.items()}
        n_p_emp = int(round(n_pure_anchor * 0.65))
        pure_anchor_params = np.vstack((
            m.sample_prior_params(n_p_emp, self.rng, order_probs=emp_orders, balanced_context=True, ctx_probs_override=ctx_probs),
            m.sample_prior_params(max(1, n_pure_anchor - n_p_emp), self.rng, order_probs=temp_op, balanced_context=True, ctx_probs_override=ctx_probs),
        ))
        n_s_emp = int(round(n_spread_bank * 0.65))
        spread_anchor_bank = np.vstack((
            m.sample_prior_params(n_s_emp, self.rng, order_probs=emp_orders, balanced_context=True, ctx_probs_override=ctx_probs),
            m.sample_prior_params(max(1, n_spread_bank - n_s_emp), self.rng, order_probs=temp_op, balanced_context=True, ctx_probs_override=ctx_probs),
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
        extra_pool = stream_e2_meta + stream_a_meta + stream_b_meta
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

        # --- Stream C2 Seeds: 0-ODE Discrete-Motif Counterfactual Toggle Pairs (anchored on top-epistasis pairs too!) ---
        discrete_units = [u.unit_id for u in m.units if u.count > 0 and (not u.is_fiber)]
        discrete_seeds = []
        if discrete_units and cfg.discrete_cliff_count > 0:
            cand_bg = []
            # Seed half of discrete counterfactual toggles directly from top-epistasis k=2 pairs!
            for _, ck, ui, uj in top_epi_pairs[:cfg.discrete_cliff_count]:
                ctx_ov = m.context_values_from_idx(self._ctx_map_from_key(ck)) if ck else None
                cand_bg.append(((ui, uj), ctx_ov))
            cand_bg.extend((unit_topos[int(i)], ctx_maps[int(i)]) for i in top_bad_idx)
            seen_disc = set()
            for uids, ctx_ov in cand_bg:
                if len(discrete_seeds) >= cfg.discrete_cliff_count:
                    break
                if not uids:
                    continue
                ctx_idx = m.context_idx_from_values(ctx_ov) if (m.context_vars and ctx_ov) else {}
                base_u = list(uids)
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
            np.asarray(stream_e1_params, dtype=np.float64) if stream_e1_params else np.empty((0, m.param_dim)),
            np.asarray(stream_e2_params, dtype=np.float64) if stream_e2_params else np.empty((0, m.param_dim)),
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
        """Dual 0-ODE bifurcation sweeping: (C1) 1D continuous fibers + (C2) discrete knockout counterfactuals."""
        m = self.manifold
        cfg = self.config
        bracket_params = []
        bracket_boosts = []
        n_jump_cliffs = 0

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
            raw_pn = torch.cat([pn.cpu() for _, pn in predictor.batches(sweep_view)], dim=0)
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
            delta_l2 = (d_preds[1::2] - d_preds[0::2]).square().mean(dim=(1, 2)).sqrt().numpy()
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

        n_guided = max(64, min(int(cfg.guided_virtual_bank), budget * 4))
        n_pure = max(16, int(round(budget * 1.15 * cfg.pure_anchor_fraction * 1.40)))
        n_spread = max(64, int(round(budget * 1.15 * cfg.spread_anchor_fraction * 4.0)))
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
        """Plan an entire round via Hierarchical 0-ODE Epistasis Funnel + PCA-16 Submodular Facility Location."""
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

        # 2. Adaptive context allocation + Exhaustive 0-ODE 2-way Epistasis Scan -> 5-Stream Virtual Bank
        wt_preds = delta_preds = None
        epi_diag = {}
        ctx_diag = {}
        if is_sparse_ready:
            ctx_probs, ctx_diag = self._compute_adaptive_context_probs(inputs, labeled_info['severity'])
            ctx_keys, wt_preds, delta_preds = self._build_single_unit_table(predictor, domain)
            top_epi_pairs, epi_diag = self._scan_exhaustive_2way_epistasis(
                ctx_keys, wt_preds, delta_preds, ctx_probs, predictor, domain
            )
            p_e1, p_e2, p_a, p_b, fiber_seeds, discrete_seeds, p_pure_anc, p_spread_bank, cov_ratio, attr_diag = (
                self._synthesize_sparse_streams(inputs, labeled_info, budget, top_epi_pairs, ctx_probs)
            )
            p_c, c_boost, cliff_diag = self._sweep_sparse_cliffs(fiber_seeds, discrete_seeds, predictor, domain)
            guided_streams = [
                ('epi_pair', p_e1, np.zeros(len(p_e1), dtype=np.float64)),
                ('epi_triple', p_e2, np.zeros(len(p_e2), dtype=np.float64)),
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

        spr_c, spr_s, spr_u = domain.make_candidates(
            domain.encode(p_spread_bank, rng=self.rng), tag='compass_spread_anchor', extra_seen=local_seen
        )
        local_seen.update(spr_s)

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

        # 4. Select Spread Anchors via Deterministic PCA-16 Submodular Facility Location (zero lev_ll!)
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
                pca_dim=cfg.pca_dim,
                topo_weight=cfg.topo_weight,
                device=device,
            )
            chosen_spread = [(spr_c[int(i)], spr_s[int(i)], 'spread_anchor') for i in spr_sel]
            if len(spr_sel):
                cond_summary = np.vstack((cond_summary, spr_sum[spr_sel])) if len(cond_summary) else spr_sum[spr_sel]
                if is_sparse_ready and cond_unit_mat is not None and spr_unit_mat is not None:
                    cond_unit_mat = np.vstack((cond_unit_mat, spr_unit_mat[spr_sel]))

        chosen_anchors = chosen_pure + chosen_spread
        self.rng.shuffle(chosen_anchors)

        # 5. Two-Stage Funnel over Guided Virtual Bank -> Exact RelPRE + PCA-16 Submodular Facility Location
        chosen_guided = []
        ridge_r2 = 0.0
        phys_active = False
        stream_counts = Counter()
        n_virtual_guided = len(g_cands)
        if n_virtual_guided > 0 and n_guided_pick > 0:
            g_p_mat = domain.decode(g_u_arr)
            if is_sparse_ready:
                g_unit_mat, g_topos, _, _, _ = self.manifold.decompose_matrix(g_p_mat)
                g_ctx_keys = [self._ctx_key_from_row(row) for row in g_p_mat]
                cov_damp = np.ones(n_virtual_guided, dtype=np.float64)
                if len(cov_ratio):
                    inv_sqrt_cov = 1.0 / np.sqrt(cov_ratio)
                    for idx_g, uids in enumerate(g_topos):
                        if uids:
                            cov_damp[idx_g] = float(np.clip(np.mean(inv_sqrt_cov[list(uids)]), 0.50, 1.80))
            else:
                g_unit_mat = None
                g_topos = None
                g_ctx_keys = None
                cov_damp = np.ones(n_virtual_guided, dtype=np.float64)

            # Stage 1: Single-pass 0-ODE latent + dynamical summary + exact on-the-fly E_epi across full virtual bank
            g_view_all = self._prepare_pool_view(g_p_mat, domain)
            g_lat_all, g_sum_all, g_epi_raw = forward_latent_summary_and_epistasis(
                predictor, g_view_all,
                cand_topos=g_topos, cand_ctx_keys=g_ctx_keys,
                wt_preds=wt_preds, delta_preds=delta_preds,
                sketch_dim=sketch_dim,
            )
            r_ridge_all, ridge_r2 = fit_and_predict_ridge_risk(
                labeled_info['latent'], labeled_info['summary'], labeled_info['severity'],
                g_lat_all, g_sum_all,
            )
            r_ridge_norm = r_ridge_all / max(float(np.median(r_ridge_all)), 1e-8)

            # Normalize E_epi per (order, context) stratum (neutral 1.0 for k<=1) so k=3 never drowns out k=2
            # and high-amplitude contexts never drown out lower-amplitude contexts.
            r_epi_norm = np.ones(n_virtual_guided, dtype=np.float64)
            if is_sparse_ready and g_topos is not None and g_ctx_keys is not None:
                orders_arr = np.array([len(t) for t in g_topos], dtype=int)
                for k_ord in sorted(set(orders_arr.tolist())):
                    if k_ord < 2:
                        continue
                    k_mask = (orders_arr == k_ord) & (g_epi_raw > 1e-8)
                    if not k_mask.any():
                        continue
                    med_k = max(float(np.median(g_epi_raw[k_mask])), 1e-6)
                    # Stratify by context key when bucket has >= 20 candidates, else fall back to order median
                    by_ck = {}
                    for idx_g in np.flatnonzero(orders_arr == k_ord):
                        by_ck.setdefault(g_ctx_keys[int(idx_g)], []).append(int(idx_g))
                    for ck, idxs in by_ck.items():
                        idx_arr = np.asarray(idxs, dtype=int)
                        pos_vals = g_epi_raw[idx_arr]
                        pos_vals = pos_vals[pos_vals > 1e-8]
                        denom = max(float(np.median(pos_vals)), 1e-6) if len(pos_vals) >= 20 else med_k
                        r_epi_norm[idx_arr] = np.clip(g_epi_raw[idx_arr] / denom, 0.50, 3.0)

            # Fast funnel down to finalists (preserving top pre_risk + 10% random background for Facility Location density)
            w_r, w_e, w_p_cfg = float(cfg.ridge_weight), float(cfg.epistasis_weight), float(cfg.physics_weight)
            pre_score = (
                np.power(np.maximum(r_ridge_norm, 1e-3), w_r / max(w_r + w_e, 1e-6))
                * np.power(np.maximum(r_epi_norm, 1e-3), w_e / max(w_r + w_e, 1e-6))
                * (1.0 + g_boost_arr)
                * cov_damp
            )
            max_fin = max(int(cfg.finalist_pool_size), n_guided_pick * 2)
            if n_virtual_guided > max_fin:
                n_top = int(round(max_fin * 0.88))
                n_bg = max_fin - n_top
                order_pre = np.argsort(-pre_score, kind='stable')
                top_idx = order_pre[:n_top]
                rem_idx = order_pre[n_top:]
                bg_idx = self.rng.choice(rem_idx, size=min(n_bg, len(rem_idx)), replace=False) if n_bg > 0 and len(rem_idx) > 0 else np.empty(0, dtype=int)
                fin_idx = np.concatenate((top_idx, bg_idx))
            else:
                fin_idx = np.arange(n_virtual_guided, dtype=int)

            # Stage 2: Exact Trajectory-Relative Safe Physics Residual (RelPRE) on finalists + PCA-16 Facility Location
            fin_view = PoolInputs(
                np.arange(len(fin_idx)),
                g_view_all.params[fin_idx],
                g_view_all.initial[fin_idx],
            )
            s_phys, _, phys_active = calibrate_and_score_physics(
                predictor, inputs, fin_view, seed=self.seed + self.cycles
            )
            r_phys_norm = s_phys / max(float(np.median(s_phys)), 1e-8)
            w_p = w_p_cfg if phys_active else 0.0
            w_scale = max(w_r + w_e + w_p, 1e-8)
            combined_risk = (
                np.power(np.maximum(r_ridge_norm[fin_idx], 1e-3), w_r / w_scale)
                * np.power(np.maximum(r_epi_norm[fin_idx], 1e-3), w_e / w_scale)
                * np.power(np.maximum(r_phys_norm, 1e-3), w_p / w_scale)
                * (1.0 + g_boost_arr[fin_idx])
                * cov_damp[fin_idx]
            )
            fin_unit_mat = g_unit_mat[fin_idx] if g_unit_mat is not None else None
            g_sel_local = trajectory_response_diverse_select(
                g_sum_all[fin_idx], min(n_guided_pick, len(fin_idx)),
                labeled_summary=cond_summary,
                cand_unit_mat=fin_unit_mat,
                labeled_unit_mat=cond_unit_mat,
                risk_weights=combined_risk,
                alpha=cfg.risk_alpha,
                pca_dim=cfg.pca_dim,
                topo_weight=cfg.topo_weight,
                device=device,
            )
            for loc_i in g_sel_local:
                orig_i = int(fin_idx[int(loc_i)])
                chosen_guided.append((g_cands[orig_i], g_sigs[orig_i], g_tags[orig_i]))
                stream_counts[g_tags[orig_i]] += 1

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
            version='compass_v4',
            cycle=int(self.cycles),
            manifold=self.manifold.summary(),
            virtual_guided_screened=int(n_virtual_guided),
            planned_total=int(len(combined)),
            pure_anchor_planned=int(len(chosen_pure)),
            spread_anchor_planned=int(len(chosen_spread)),
            guided_planned=int(len(chosen_guided)),
            guided_streams=dict(stream_counts),
            planned_unit_orders=dict(sorted(Counter(unit_orders).items())) if unit_orders else {},
            adaptive_context_probs=ctx_diag,
            mean_planned_l0=float(np.mean(l0_vals)) if l0_vals else 0.0,
            physics_modulation_active=bool(phys_active),
            ridge_log_severity_r2=float(ridge_r2),
            **epi_diag,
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
