"""COMPASS v6 Track 2 Controller: Prevalence-Faithful Dual-Space Stratified FL & Degree-Capped 0-ODE Triangle Epistasis.

Zero candidate pool, zero ensemble (M=1), zero domain/species/context hardcoding.

Key mechanisms:
1. Zero-prior Causal Compositional Motif Manifold (ambient context decoupling + lift>=3.0 composite motifs
   recovering true compositional order + statistical conditional context support P(c, U) = P(c)P(U|c));
2. Three Decoupled Roles (50% Unweighted Dual-Space Backbone + 25% 0-ODE Epistasis/Cliff Surgery + 25%
   Stratified Residual Coverage) with prevalence-faithful empirical anchoring preventing rare-unit inversion;
3. Dual-Space Submodular Facility Location combining PCA-16 dynamical trajectory summaries, compositional
   motif-unit topology, and standardized active parameter geometry (eliminating early-round blind-spot collapse
   and directly reducing local k-NN parameter gaps);
4. Prevalence-tempered, novelty-damped, per-unit degree-capped 0-ODE 2-way pair & 3-edge C3 triangle clique
   mining preventing hub monopoly across rounds;
5. Per-(order, context) stratified median normalization of ALL risk signals (Ridge, E_epi, RelPRE) with
   post-selection quota protection and deterministic proportional prefix interleaving.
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
from .selection import _allocate_strata_quotas, stratified_trajectory_diverse_select


@dataclass(frozen=True)
class CompassConfig:
    """Hyperparameters for COMPASS v6 (zero-pool, zero-prior, zero-leakage)."""
    # Role 1 (50%): Unweighted Dual-Space Manifold Backbone
    pure_anchor_fraction: float = 0.24       # Pure causal-motif prior anchors (protects interior/easy regimes)
    spread_anchor_fraction: float = 0.26     # Unweighted dual-space stratified PCA-16+Param Facility Location
    # Role 2 (25%): Targeted 0-ODE Epistasis & Bifurcation Surgery
    epistasis_fraction: float = 0.25         # Dedicated budget for E1 (k=2) + E2 (degree-capped C3 k=3) + C (cliffs)
    epi_pair_bank: int = 1800                # Stream E1: degree-capped top-epistasis k=2 pairs (2x det + varied)
    epi_triple_bank: int = 3800              # Stream E2: degree-capped 0-ODE C3 triangle cliques + exploratory rescues
    top_epistasis_pairs: int = 240           # Top 0-ODE degree-capped 2-way epistasis pairs seeded into E1, E2, C2
    top_triangle_cliques: int = 1200         # Top 0-ODE degree-capped C3 3-edge epistatic cliques seeded into E2
    hub_cap_multiplier: float = 2.2          # Prevalence-proportional unit cap (<= 2.2x empirical P0 prior share)
    epi_finalist_pool_size: int = 2500       # Stratum-stratified Stage-2 finalists in Role 2
    cliff_fiber_count: int = 160             # Stream C1: 0-ODE 1D continuous dosage fiber bifurcation sweeps
    cliff_sweep_points: int = 9              # Points per 1D fiber sweep
    cliff_bracket_delta: float = 0.035       # Left/right straddle half-width around continuous cliff
    discrete_cliff_count: int = 140          # Stream C2: 0-ODE discrete counterfactual toggle sweeps
    max_pair_scan_per_ctx: int = 1500        # Max canonical 2-way pairs scanned per context in Step B
    epi_ridge_weight: float = 0.35           # Role 2 weight on stratified Ridge log-severity
    epi_epistasis_weight: float = 0.45       # Role 2 weight on stratified 0-ODE E_epi
    epi_physics_weight: float = 0.20         # Role 2 weight on stratified RelPRE
    epi_risk_alpha: float = 0.70             # Surgical risk exponent in degree-capped Role 2 Facility Location
    # Role 3 (25% = remainder): Stratified Residual-Guided Coverage (ZERO Stage-1 truncation)
    recomb_bank: int = 2000                  # Stream A: prevalence-faithful adaptive-context badcase recombination
    order_explore_bank: int = 1500           # Stream B: prevalence-faithful tempered-order + fiber-aware k=1
    residual_ridge_weight: float = 0.65      # Role 3 weight on stratified Ridge log-severity
    residual_epistasis_weight: float = 0.15  # Role 3 weight on stratified 0-ODE E_epi
    residual_physics_weight: float = 0.20    # Role 3 weight on stratified RelPRE
    residual_risk_alpha: float = 0.45        # Gentle risk exponent in Role 3 stratified Facility Location
    # Shared Dual-Space Geometry & Manifold Discovery Parameters
    pca_dim: int = 16                        # Compact PCA dynamical-response dimension
    topo_weight: float = 0.25                # Compositional motif-topology weight in Facility Location kernel
    param_weight: float = 0.35               # Active parameter / fiber-dosage geometry weight in Facility Location
    sketch_dim: int = 512                    # Latent sketch dimension inside supervised Ridge error predictor
    coact_threshold: float = 0.70            # Co-activation implication threshold for coupled block discovery
    context_mode_threshold: float = 0.75     # Low mode-dominance threshold for automatic ambient context decoupling
    motif_lift_threshold: float = 3.0        # Pairwise lift threshold for automatic composite motif discovery
    min_motif_count: int = 25                # Minimum P0 co-occurrence count for composite motif discovery
    max_order: int | None = None             # None -> auto motif-collapsed 99th-percentile order from P0
    shrinkage_main: float = 10.0             # Empirical-Bayes shrinkage for unit-level failure attribution
    shrinkage_pair: float = 5.0              # Empirical-Bayes shrinkage for pairwise epistasis attribution


def _waterfill_cap_probs(weights, cap_limits):
    """Normalize positive weights while capping upper bounds and redistributing excess strictly to uncapped entries."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    caps = np.maximum(np.asarray(cap_limits, dtype=np.float64), 1e-8)
    if caps.sum() <= 1.0 + 1e-12:
        return caps / max(caps.sum(), 1e-12)
    out = w / max(w.sum(), 1e-12)
    fixed = np.zeros(len(w), dtype=bool)
    for _ in range(len(w)):
        over = (~fixed) & (out > caps + 1e-12)
        if not over.any():
            break
        out[over] = caps[over]
        fixed |= over
        free = ~fixed
        rem = max(0.0, 1.0 - float(out[fixed].sum()))
        if not free.any():
            break
        free_w = w[free]
        out[free] = rem * (free_w / max(float(free_w.sum()), 1e-12))
    out /= max(float(out.sum()), 1e-12)
    return out


def _stratified_median_norm(values, orders, ctx_keys, *, lo=0.25, hi=4.0, min_bucket=12, skip_orders=()):
    """Normalize a nonnegative risk signal per (order, context) stratum with order/global fallbacks."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    pos_all = arr[arr > 1e-8]
    g_med = max(float(np.median(pos_all)), 1e-8) if len(pos_all) else 1.0
    if orders is None or ctx_keys is None:
        return np.clip(arr / g_med, float(lo), float(hi))

    orders_arr = np.asarray(orders, dtype=int)
    skip_set = set(int(k) for k in skip_orders)
    out = np.ones(n, dtype=np.float64)
    for k_ord in sorted(set(orders_arr.tolist())):
        if k_ord in skip_set:
            continue
        k_idxs = np.flatnonzero(orders_arr == k_ord)
        pos_k = arr[k_idxs]
        pos_k = pos_k[pos_k > 1e-8]
        med_k = max(float(np.median(pos_k)), 1e-8) if len(pos_k) else g_med
        by_ck = {}
        for idx in k_idxs:
            by_ck.setdefault(ctx_keys[int(idx)], []).append(int(idx))
        for _, idxs in by_ck.items():
            idx_arr = np.asarray(idxs, dtype=int)
            pos_b = arr[idx_arr]
            pos_b = pos_b[pos_b > 1e-8]
            denom = max(float(np.median(pos_b)), 1e-8) if len(pos_b) >= int(min_bucket) else med_k
            out[idx_arr] = np.clip(arr[idx_arr] / denom, float(lo), float(hi))
    return out


def _greedy_degree_capped_select(sorted_items, quota, max_deg_map, units_getter):
    """Select up to `quota` items in descending score order while enforcing per-unit prevalence-scaled caps."""
    quota = int(quota)
    if quota <= 0 or not sorted_items:
        return []
    is_dict = isinstance(max_deg_map, dict)
    default_cap = max(1, int(max_deg_map)) if not is_dict else 4
    deg = Counter()
    picked = []
    skipped = []
    for item in sorted_items:
        if len(picked) >= quota:
            break
        us = units_getter(item)
        if all(deg[u] < (max_deg_map.get(u, default_cap) if is_dict else default_cap) for u in us):
            picked.append(item)
            for u in us:
                deg[u] += 1
        else:
            skipped.append(item)
    if len(picked) < quota and skipped:
        picked.extend(skipped[:quota - len(picked)])
    return picked


def _interleave_lists(named_lists):
    """Deterministically interleave multiple ordered lists proportionally by (taken + 0.5) / total."""
    active = [(name, lst) for name, lst in named_lists if len(lst) > 0]
    if not active:
        return []
    pos = {name: 0 for name, _ in active}
    totals = {name: len(lst) for name, lst in active}
    by_name = {name: lst for name, lst in active}
    order_names = [name for name, _ in active]
    total_out = sum(totals.values())
    merged = []
    for _ in range(total_out):
        best = min(
            (name for name in order_names if pos[name] < totals[name]),
            key=lambda name: ((pos[name] + 0.5) / totals[name], order_names.index(name)),
        )
        merged.append(by_name[best][pos[best]])
        pos[best] += 1
    return merged


class CompassController:
    """Pool-free Track 2 active query synthesizer via Prevalence-Faithful Dual-Space FL & Degree-Capped 0-ODE Cliques."""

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
        self.active_param_cols = (
            np.asarray(self.manifold.active_cols, dtype=int)
            if len(self.manifold.active_cols) > 0
            else np.arange(self.manifold.param_dim, dtype=int)
        )
        self.cycles = 0
        self.planned = []             # List of (Candidate, signature, stream_tag)
        self.last_diagnostics = {}

    def _active_params(self, params_mat):
        arr = np.asarray(params_mat, dtype=np.float64)
        if arr.ndim != 2 or len(arr) == 0:
            return np.empty((0, len(self.active_param_cols)), dtype=np.float64)
        return arr[:, self.active_param_cols]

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

    def _unit_cap_map(self, quota, k_order, mult=None):
        """Prevalence-proportional per-unit cap: rare units cannot exceed mult * P0 prior share."""
        m = self.manifold
        mul = float(self.config.hub_cap_multiplier if mult is None else mult)
        p0_p = np.maximum(m.unit_prior, 1e-4)
        p0_p = p0_p / max(float(p0_p.sum()), 1e-12)
        return {
            u.unit_id: max(3, int(round(float(quota) * float(k_order) * min(mul * float(p0_p[u.unit_id]), 0.14))))
            for u in m.units
        }

    def _prevalence_density_factor(self, topos_list, exponent):
        """Empirical manifold prevalence weight per candidate countering Facility Location's rare-mode bias."""
        if not len(topos_list) or float(exponent) <= 0.0:
            return np.ones(len(topos_list), dtype=np.float64)
        p0_p = np.maximum(self.manifold.unit_prior, 1e-4)
        p0_p = p0_p / max(float(p0_p.mean()), 1e-12)
        out = np.ones(len(topos_list), dtype=np.float64)
        exp_f = float(exponent)
        for i, uids in enumerate(topos_list):
            if uids:
                g_mean = float(np.exp(np.mean(np.log(p0_p[list(uids)]))))
                out[i] = float(np.clip(g_mean ** exp_f, 0.35, 2.50))
        return out

    def _context_key_weight(self, ck, ctx_probs):
        if not self.manifold.context_vars or not ck:
            return 1.0
        w_ck = 1.0
        for i_c, cv in enumerate(self.manifold.context_vars):
            p_arr = ctx_probs.get(cv.col, cv.balanced_probs)
            w_ck *= float(p_arr[int(ck[i_c])])
        return max(w_ck, 1e-6)

    def _target_order_distributions(self, max_k):
        """Derive domain-agnostic empirical, backbone, epistasis, and exploration order weights from P0."""
        m = self.manifold
        raw = {k: float(p) for k, p in m.order_probs.items() if 1 <= int(k) <= int(max_k) and float(p) > 0.0}
        if not raw:
            raw = {k: 1.0 for k in range(1, int(max_k) + 1)}
        s_raw = sum(raw.values())
        emp = {k: v / max(s_raw, 1e-12) for k, v in raw.items()}

        t45_raw = {k: v ** 0.45 for k, v in emp.items()}
        s_t45 = sum(t45_raw.values())
        t45 = {k: v / max(s_t45, 1e-12) for k, v in t45_raw.items()}
        backbone = {k: 0.55 * emp[k] + 0.45 * t45[k] for k in emp}

        epi_raw = {k: (0.12 * (v ** 0.45) if k == 1 else (v ** 0.45)) for k, v in emp.items()}
        s_epi = sum(epi_raw.values())
        epi_w = {k: v / max(s_epi, 1e-12) for k, v in epi_raw.items()}

        exp_raw = {k: v ** 0.30 for k, v in emp.items()}
        s_exp = sum(exp_raw.values())
        explore = {k: v / max(s_exp, 1e-12) for k, v in exp_raw.items()}
        return emp, t45, backbone, epi_w, explore

    def _build_strata_weights(self, strata_keys, order_w_map, ctx_probs):
        """Compute target joint weights over observed (order, context) strata."""
        weights = {}
        for key in set(strata_keys):
            k_ord, ck = key
            w_o = max(float(order_w_map.get(int(k_ord), 1e-4)), 1e-6)
            w_c = self._context_key_weight(ck, ctx_probs)
            weights[key] = max(w_o * w_c, 1e-8)
        return weights

    def _compute_adaptive_context_probs(self, inputs, severity):
        """Error- and inverse-coverage-adaptive sampling weights with water-filling rare-context cap."""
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
                # p0^0.30 * err^0.60 / cov^0.40 holds higher-error secondary contexts steadily across all rounds
                w[idx_v] = (max(float(cv.probs[idx_v]), 1e-4) ** 0.30) * (err_v ** 0.60) / (cov_r ** 0.40)
            cap_lim = np.maximum(cv.probs * 2.5, 0.055)
            cap = _waterfill_cap_probs(w, cap_lim)
            ctx_probs[cv.col] = cap
            diag_ctx[int(cv.col)] = [round(float(x), 3) for x in cap]
        return ctx_probs, diag_ctx

    def _compute_unit_attributions(self, z_u, unit_topos, ctx_maps, severity):
        """Prevalence-faithful Empirical-Bayes attribution + exact-topology & pair coverage counters."""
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
        p0_prior = np.maximum(m.unit_prior, 1e-4)
        cov_ratio = np.clip(cur_freq / p0_freq, 0.25, 4.0)

        # Prevalence-faithful balancing: anchors to P0 prevalence while strongly pulling back over-sampled hubs
        u_main = (u_raw * np.power(p0_prior, 0.55) / np.power(cov_ratio, 0.85)) * valid_mask

        pair_n = z_u.T @ z_u
        pair_sum = (z_u * severity[:, None]).T @ z_u
        k2 = float(self.config.shrinkage_pair)
        prior_pair = 0.5 * (u_raw[:, None] + u_raw[None, :])
        e_pair = (pair_sum + k2 * prior_pair) / (pair_n + k2)
        pair_prior = np.sqrt(np.outer(p0_prior, p0_prior))
        pair_cov = np.power(np.outer(cov_ratio, cov_ratio), 0.45)
        pair_score = (e_pair * pair_prior / np.sqrt(1.0 + pair_n / 15.0) / pair_cov) * np.outer(valid_mask, valid_mask)
        np.fill_diagonal(pair_score, 0.0)

        exact_counts = Counter()
        pair_counts = Counter()
        for i, uids in enumerate(unit_topos):
            ck_i = self._ctx_key_from_map(m.context_idx_from_values(ctx_maps[i])) if (m.context_vars and ctx_maps[i]) else ()
            exact_counts[(uids, ck_i)] += 1
            lu = len(uids)
            for a in range(lu):
                ua = uids[a]
                for b in range(a + 1, lu):
                    ub = uids[b]
                    pair_counts[(ua, ub, ck_i)] += 1
        return u_main, u_raw, pair_score, cov_ratio, exact_counts, pair_counts, Counter(unit_topos)

    def _build_single_unit_table(self, predictor, domain):
        """Step A (0-ODE, ~0.05s): Precompute F(WT; c) and delta_F(u; c) = F(u; c) - F(WT; c) for all units & contexts."""
        m = self.manifold
        if not m.context_vars:
            ctx_keys = [()]
        else:
            grids = [range(len(cv.values)) for cv in m.context_vars]
            ctx_keys = [()]
            for g in grids:
                ctx_keys = [ck + (idx,) for ck in ctx_keys for idx in g]
                if len(ctx_keys) > 16:
                    ctx_keys = ctx_keys[:16]
                    break

        rows = []
        meta = []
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

    def _scan_exhaustive_2way_epistasis(
        self, ctx_keys, wt_preds, delta_preds, ctx_probs, cov_ratio, exact_counts, pair_counts, predictor, domain
    ):
        """Step B (0-ODE, ~0.4s): Exhaustive E2[i,j;c] + prevalence/novelty-adjusted, degree-capped top pairs."""
        m = self.manifold
        cfg = self.config
        pair_rows = []
        pair_specs = []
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
            return [], {}, {}

        view = self._prepare_pool_view(np.asarray(pair_rows, dtype=np.float64), domain)
        epi2 = np.zeros(len(pair_rows), dtype=np.float64)
        for start, pred_norm in predictor.batches(view):
            p_cpu = pred_norm.detach().cpu().float()
            for j in range(len(p_cpu)):
                idx = start + j
                ck, ui, uj = pair_specs[idx]
                y_add = wt_preds[ck] + delta_preds[(ck, ui)] + delta_preds[(ck, uj)]
                epi2[idx] = float(torch.sqrt(torch.mean((p_cpu[j] - y_add).square())).item())

        by_ctx_raw = {}
        for idx, (ck, ui, uj) in enumerate(pair_specs):
            by_ctx_raw.setdefault(ck, []).append((float(epi2[idx]), ui, uj))

        p0_prior = np.maximum(m.unit_prior, 1e-4)
        epi2_norm_map = {}
        by_ctx_ranked = {}
        for ck, items in by_ctx_raw.items():
            vals = np.array([v for v, _, _ in items], dtype=np.float64)
            pos = vals[vals > 1e-8]
            med_ck = max(float(np.median(pos)), 1e-6) if len(pos) else 1.0
            ranked_list = []
            for raw_v, ui, uj in items:
                nv = float(np.clip(raw_v / med_ck, 0.25, 4.0))
                a, b = (ui, uj) if ui < uj else (uj, ui)
                epi2_norm_map[(ck, a, b)] = nv
                ex_n = exact_counts.get(((a, b), ck), 0)
                pr_n = pair_counts.get((a, b, ck), 0)
                adj_s2 = (
                    nv
                    * ((float(p0_prior[a]) * float(p0_prior[b])) ** 0.18)
                    / np.sqrt(1.0 + ex_n / 2.0)
                    / ((1.0 + pr_n / 25.0) ** 0.35)
                    / ((float(cov_ratio[a]) * float(cov_ratio[b])) ** 0.35)
                )
                ranked_list.append((float(adj_s2), nv, ck, a, b))
            ranked_list.sort(reverse=True)
            by_ctx_ranked[ck] = ranked_list

        # Allocate per-context quotas with prevalence-proportional per-unit degree cap preventing hub monopoly
        ck_weights = {ck: self._context_key_weight(ck, ctx_probs) for ck in by_ctx_ranked}
        w_sum = sum(ck_weights.values())
        target_k = max(int(cfg.top_epistasis_pairs), 32)
        top_pairs = []
        for ck, items in by_ctx_ranked.items():
            quota = max(8, int(round(target_k * (ck_weights[ck] / max(w_sum, 1e-12)))))
            cap_map = self._unit_cap_map(quota, k_order=2)
            top_pairs.extend(_greedy_degree_capped_select(items, quota, cap_map, lambda x: (x[3], x[4])))
        top_pairs.sort(reverse=True)
        return top_pairs[:target_k], epi2_norm_map, dict(
            pairs_scanned_0ode=int(len(pair_rows)),
            top_epi2_max=round(float(epi2.max()), 3) if len(epi2) else 0.0,
            top_epi2_med=round(float(np.median(epi2)), 3) if len(epi2) else 0.0,
        )

    def _mine_triangle_epistasis_cliques(
        self, ctx_keys, epi2_norm_map, ctx_probs, cov_ratio, exact_counts, pair_counts, max_k
    ):
        """Step B2 (0-ODE, ~0.04s): Prevalence- & novelty-adjusted, per-unit degree-capped C3 triangle cliques."""
        m = self.manifold
        cfg = self.config
        if max_k < 3 or not epi2_norm_map:
            return []
        p0_prior = np.maximum(m.unit_prior, 1e-4)
        active_uids = [u.unit_id for u in m.units if u.count > 0]
        by_ctx_tri = {}
        for ck in ctx_keys:
            ctx_idx = self._ctx_map_from_key(ck)
            elig = [uid for uid in active_uids if m.unit_allows_context(uid, ctx_idx)]
            if len(elig) > 80:
                mean_e = []
                for ua in elig:
                    vals = [epi2_norm_map.get((ck, min(ua, ub), max(ua, ub)), 1.0) for ub in elig if ub != ua]
                    mean_e.append((float(np.mean(vals)) if vals else 1.0, ua))
                mean_e.sort(reverse=True)
                elig = sorted(ua for _, ua in mean_e[:80])
            n_e = len(elig)
            if n_e < 3:
                continue
            compat = [[m.can_add_unit((elig[a],), elig[b]) for b in range(n_e)] for a in range(n_e)]
            tris = []
            for a in range(n_e):
                ua = elig[a]
                pa = float(p0_prior[ua])
                ca = float(cov_ratio[ua])
                for b in range(a + 1, n_e):
                    if not compat[a][b]:
                        continue
                    ub = elig[b]
                    e_ab = epi2_norm_map.get((ck, ua, ub), 1.0)
                    if e_ab < 0.85:
                        continue
                    pab = pa * float(p0_prior[ub])
                    cab = ca * float(cov_ratio[ub])
                    n_ab = pair_counts.get((ua, ub, ck), 0)
                    for c in range(b + 1, n_e):
                        if not (compat[a][c] and compat[b][c]):
                            continue
                        uc = elig[c]
                        e_ac = epi2_norm_map.get((ck, ua, uc), 1.0)
                        e_bc = epi2_norm_map.get((ck, ub, uc), 1.0)
                        c3 = float((e_ab * e_ac * e_bc) ** (1.0 / 3.0))
                        ex_3 = exact_counts.get(((ua, ub, uc), ck), 0)
                        avg_pr = (n_ab + pair_counts.get((ua, uc, ck), 0) + pair_counts.get((ub, uc, ck), 0)) / 3.0
                        adj_c3 = (
                            c3
                            * ((pab * float(p0_prior[uc])) ** 0.12)
                            / np.sqrt(1.0 + ex_3)
                            / ((1.0 + avg_pr / 30.0) ** 0.25)
                            / ((cab * float(cov_ratio[uc])) ** 0.25)
                        )
                        tris.append((float(adj_c3), c3, ck, ua, ub, uc))
            if tris:
                tris.sort(reverse=True)
                by_ctx_tri[ck] = tris

        if not by_ctx_tri:
            return []
        ck_weights = {ck: self._context_key_weight(ck, ctx_probs) for ck in by_ctx_tri}
        w_sum = sum(ck_weights.values())
        target_k = max(int(cfg.top_triangle_cliques), 32)
        top_cliques = []
        for ck, tris in by_ctx_tri.items():
            quota = max(12, int(round(target_k * (ck_weights[ck] / max(w_sum, 1e-12)))))
            cap_map = self._unit_cap_map(quota, k_order=3)
            top_cliques.extend(_greedy_degree_capped_select(tris, quota, cap_map, lambda x: (x[3], x[4], x[5])))
        top_cliques.sort(reverse=True)
        return top_cliques[:target_k]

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

    def _sample_fresh_k1_unit(self, ctx_idx, u_weights, labeled_k1_discrete, round_k1_discrete):
        """Pick a k=1 unit avoiding already-labeled discrete (unit, ctx) pairs so k=1 dosage sweeps stay rich."""
        m = self.manifold
        ck = self._ctx_key_from_map(ctx_idx) if ctx_idx else ()
        valid_ids = [
            u.unit_id for u in m.units
            if u.count > 0 and m.unit_allows_context(u.unit_id, ctx_idx)
        ]
        if not valid_ids:
            return None
        unseen_disc = [
            uid for uid in valid_ids
            if (not m.units[uid].is_fiber)
            and (uid, ck) not in labeled_k1_discrete
            and (uid, ck) not in round_k1_discrete
        ]
        fiber_ids = [uid for uid in valid_ids if m.units[uid].is_fiber]

        if unseen_disc and ((not fiber_ids) or (self.rng.random() < 0.45)):
            pool = unseen_disc
            is_disc_pick = True
        elif fiber_ids:
            pool = fiber_ids
            is_disc_pick = False
        else:
            pool = valid_ids
            is_disc_pick = False

        w = np.asarray([max(float(u_weights[uid]), 1e-8) for uid in pool], dtype=np.float64)
        w /= w.sum()
        uid = int(self.rng.choice(pool, p=w))
        if is_disc_pick:
            round_k1_discrete.add((uid, ck))
        return uid

    def _synthesize_sparse_streams(
        self, inputs, labeled_info, budget, unit_topos, u_maps, ctx_maps,
        u_main, u_raw, pair_score, cov_ratio, support_counts,
        top_epi_pairs, top_triangle_cliques, epi2_norm_map, ctx_probs,
    ):
        """Synthesize decoupled prevalence-faithful virtual banks for Role 1, Role 2, and Role 3."""
        m = self.manifold
        cfg = self.config
        severity = labeled_info['severity']

        max_k = min(int(m.max_order if cfg.max_order is None else cfg.max_order), max(1, len(m.valid_blocks)))
        emp_orders, temp_45, backbone_orders, epi_orders, explore_orders = self._target_order_distributions(max_k)

        labeled_k1_discrete = set()
        for i, uids in enumerate(unit_topos):
            if len(uids) == 1 and (not m.units[uids[0]].is_fiber):
                ck_i = self._ctx_key_from_map(m.context_idx_from_values(ctx_maps[i])) if (m.context_vars and ctx_maps[i]) else ()
                labeled_k1_discrete.add((int(uids[0]), ck_i))
        round_k1_discrete = set()

        n_e1 = max(16, int(cfg.epi_pair_bank))
        n_e2 = max(16, int(cfg.epi_triple_bank))
        n_a = max(16, int(cfg.recomb_bank))
        n_b = max(16, int(cfg.order_explore_bank))
        n_pure_anchor = max(16, int(round(budget * 1.15 * cfg.pure_anchor_fraction * 1.45)))
        n_spread_bank = max(48, int(round(budget * 1.15 * cfg.spread_anchor_fraction * 4.0)))

        bad_prob = np.power(np.maximum(severity, 1e-4), 1.05)
        bad_prob /= bad_prob.sum()

        # --- Stream E1 (Role 2): Degree-Capped Top-Epistasis k=2 Pairs (2x deterministic sweep + gentle varied draws) ---
        stream_e1_params = []
        if top_epi_pairs:
            def _emit_pair(ck, ui, uj, fix_one=False):
                ctx_ov = m.context_values_from_idx(self._ctx_map_from_key(ck)) if ck else None
                p_vec = m.compose_units((ui, uj), self.rng, context_overrides=ctx_ov, balanced_context=True)
                if fix_one:
                    u_fix = m.units[ui if self.rng.random() < 0.5 else uj]
                    if not u_fix.is_composite:
                        sm_fix = m.submodes[u_fix.submode_ids[0]]
                        p_vec[list(sm_fix.cols)] = sm_fix.representative()
                stream_e1_params.append(p_vec)

            # Part 1: Deterministic coverage (up to 2 realizations per top degree-capped pair: 1 boundary + 1 interior)
            n_det_pairs = min(len(top_epi_pairs), max(1, int(round(n_e1 * 0.25))))
            for idx_p in range(n_det_pairs):
                _, _, ck, ui, uj = top_epi_pairs[idx_p]
                _emit_pair(ck, ui, uj, fix_one=True)
                if len(stream_e1_params) < n_e1:
                    _emit_pair(ck, ui, uj, fix_one=False)

            rem_e1 = max(0, n_e1 - len(stream_e1_params))
            if rem_e1 > 0:
                p_scores = np.array([max(sc_adj, 1e-4) for sc_adj, _, _, _, _ in top_epi_pairs], dtype=np.float64)
                p_w = np.power(p_scores, 0.55)
                p_w /= max(p_w.sum(), 1e-12)
                for _ in range(rem_e1):
                    _, _, ck, ui, uj = top_epi_pairs[int(self.rng.choice(len(top_epi_pairs), p=p_w))]
                    _emit_pair(ck, ui, uj, fix_one=(self.rng.random() < 0.35))

        # --- Stream E2 (Role 2): Degree-Capped 0-ODE Triangle Epistasis Cliques + Exploratory Pair->Triple k=3 ---
        stream_e2_params = []
        stream_e2_boosts = []
        stream_e2_meta = []
        triangle_scores_drawn = []
        if max_k >= 3 and (top_triangle_cliques or top_epi_pairs):
            p0_prior = np.maximum(m.unit_prior, 1e-4)
            inv_cov = np.power(cov_ratio, -0.75) if len(cov_ratio) else np.ones(len(m.units), dtype=np.float64)

            def _emit_triple(ck, units_3, c3_val, prefer_boundary=False):
                ctx_ov = m.context_values_from_idx(self._ctx_map_from_key(ck)) if ck else None
                p_vec = m.compose_units(units_3, self.rng, context_overrides=ctx_ov, balanced_context=True)
                if prefer_boundary or self.rng.random() < 0.40:
                    for uid_x in units_3:
                        ux = m.units[uid_x]
                        if not ux.is_composite and ux.is_fiber:
                            smx = m.submodes[ux.submode_ids[0]]
                            if prefer_boundary or self.rng.random() < 0.50:
                                p_vec[list(smx.cols)] = smx.representative()
                stream_e2_params.append(p_vec)
                # Gentle structural clique boost (~0.0..0.30) so it guides without overriding coverage/RelPRE
                stream_e2_boosts.append(float(np.clip(0.20 * max(c3_val - 1.0, 0.0), 0.0, 0.30)))
                stream_e2_meta.append((units_3, {}, m.decompose_context(p_vec)))
                triangle_scores_drawn.append(float(c3_val))

            # Part 1: Deterministic 1x coverage of EVERY degree-capped top-C3 clique
            n_det = min(len(top_triangle_cliques), int(round(n_e2 * 0.40)))
            for idx_c in range(n_det):
                _, c3_v, ck, ua, ub, uc = top_triangle_cliques[idx_c]
                _emit_triple(ck, tuple(sorted((ua, ub, uc))), c3_v, prefer_boundary=True)

            rem_e2 = max(0, n_e2 - len(stream_e2_params))
            n_clq_var = int(round(rem_e2 * 0.72)) if top_triangle_cliques else 0
            n_pair_exp = rem_e2 - n_clq_var

            # Part 2: Dosage-varied resampling weighted by prevalence/novelty-adjusted adj_c3^1.15
            if n_clq_var > 0 and top_triangle_cliques:
                c_w = np.array([max(adj_c3, 1e-4) ** 1.15 for adj_c3, _, _, _, _, _ in top_triangle_cliques], dtype=np.float64)
                c_w /= max(c_w.sum(), 1e-12)
                for _ in range(n_clq_var):
                    _, c3_v, ck, ua, ub, uc = top_triangle_cliques[int(self.rng.choice(len(top_triangle_cliques), p=c_w))]
                    _emit_triple(ck, tuple(sorted((ua, ub, uc))), c3_v, prefer_boundary=False)

            # Part 3: Exploratory top-pair + 3rd partner rescue (catches asymmetric suppressors with 1 weak edge)
            if n_pair_exp > 0 and top_epi_pairs:
                p_scores = np.array([max(sc_adj, 1e-4) for sc_adj, _, _, _, _ in top_epi_pairs], dtype=np.float64)
                p_w = np.power(p_scores, 0.55)
                p_w /= max(p_w.sum(), 1e-12)
                pos_u = u_raw[u_raw > 0]
                u_norm = u_raw / max(float(np.mean(pos_u)) if len(pos_u) else 1.0, 1e-8)
                active_uids = [u.unit_id for u in m.units if u.count > 0]
                partner_cache = {}
                for _, _, ck, ui, uj in top_epi_pairs:
                    key_p = (ck, ui, uj)
                    if key_p in partner_cache:
                        continue
                    ctx_idx = self._ctx_map_from_key(ck) if ck else None
                    valid_uks = [
                        uk for uk in active_uids
                        if m.can_add_unit((ui, uj), uk) and m.unit_allows_context(uk, ctx_idx)
                    ]
                    if not valid_uks:
                        partner_cache[key_p] = (None, None, None)
                        continue
                    e_ij = epi2_norm_map.get((ck, min(ui, uj), max(ui, uj)), 1.0)
                    c3_vals = np.empty(len(valid_uks), dtype=np.float64)
                    w_vals = np.empty(len(valid_uks), dtype=np.float64)
                    for idx_k, uk in enumerate(valid_uks):
                        e_ik = epi2_norm_map.get((ck, min(ui, uk), max(ui, uk)), 1.0)
                        e_jk = epi2_norm_map.get((ck, min(uj, uk), max(uj, uk)), 1.0)
                        c3_k = float((e_ij * e_ik * e_jk) ** (1.0 / 3.0))
                        c3_vals[idx_k] = c3_k
                        w_vals[idx_k] = (
                            (0.35 * c3_k + 0.35 * float(u_norm[uk]) + 0.30)
                            * (float(p0_prior[uk]) ** 0.35)
                            * float(inv_cov[uk])
                        )
                    w_vals = np.maximum(w_vals, 1e-8)
                    w_vals /= w_vals.sum()
                    partner_cache[key_p] = (np.asarray(valid_uks, dtype=int), w_vals, c3_vals)

                for _ in range(n_pair_exp):
                    _, _, ck, ui, uj = top_epi_pairs[int(self.rng.choice(len(top_epi_pairs), p=p_w))]
                    valid_uks, probs_k, c3_vals = partner_cache.get((ck, ui, uj), (None, None, None))
                    if valid_uks is None:
                        continue
                    pick_i = int(self.rng.choice(len(valid_uks), p=probs_k))
                    uk = int(valid_uks[pick_i])
                    _emit_triple(ck, tuple(sorted((ui, uj, uk))), float(c3_vals[pick_i]), prefer_boundary=False)

        # --- Stream A (Role 3): Prevalence-Faithful Adaptive-Context Badcase Recombination (1 <= k <= max_k) ---
        stream_a_params = []
        stream_a_meta = []
        for _ in range(n_a):
            parent_i = int(self.rng.choice(len(inputs.params), p=bad_prob))
            cur_units = list(unit_topos[parent_i])
            p_u_map = dict(u_maps[parent_i])
            if m.context_vars:
                if self.rng.random() < 0.40 and ctx_maps[parent_i]:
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

        # --- Stream B (Role 3): Prevalence-Faithful Tempered-Order & Fiber-Aware k=1 Exploration ---
        order_candidates = sorted(explore_orders.keys())
        o_probs = np.array([explore_orders[k] for k in order_candidates], dtype=np.float64)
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
                    compat_weights.append(max(float(pair_score[i, j]), 1e-8))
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
                uid = self._sample_fresh_k1_unit(ctx_idx, u_main, labeled_k1_discrete, round_k1_discrete)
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

        # --- Role 1 (50%): Pure Causal-Motif Prior Anchors (70/30 emp/temp) & Dual-Space Spread Anchor Bank ---
        n_p_emp = int(round(n_pure_anchor * 0.70))
        pure_anchor_params = np.vstack((
            m.sample_prior_params(n_p_emp, self.rng, order_probs=emp_orders, balanced_context=True, ctx_probs_override=ctx_probs),
            m.sample_prior_params(max(1, n_pure_anchor - n_p_emp), self.rng, order_probs=temp_45, balanced_context=True, ctx_probs_override=ctx_probs),
        ))
        self.rng.shuffle(pure_anchor_params)

        n_s_emp = int(round(n_spread_bank * 0.55))
        spread_parts = [
            m.sample_prior_params(n_s_emp, self.rng, order_probs=emp_orders, balanced_context=True, ctx_probs_override=ctx_probs),
            m.sample_prior_params(max(1, n_spread_bank - n_s_emp), self.rng, order_probs=temp_45, balanced_context=True, ctx_probs_override=ctx_probs),
        ]
        n_spread_k1 = max(12, int(round(budget * 1.15 * cfg.spread_anchor_fraction * 0.14)))
        k1_topup = []
        for _ in range(n_spread_k1):
            ctx_idx = m.sample_context_state(self.rng, balanced=True, ctx_probs_override=ctx_probs) if m.context_vars else None
            ctx_ov = m.context_values_from_idx(ctx_idx) if ctx_idx else None
            uid = self._sample_fresh_k1_unit(ctx_idx, u_main, labeled_k1_discrete, round_k1_discrete)
            if uid is not None:
                k1_topup.append(m.compose_units((uid,), self.rng, context_overrides=ctx_ov, balanced_context=True))
        if k1_topup:
            spread_parts.append(np.asarray(k1_topup, dtype=np.float64))
        spread_anchor_bank = np.vstack(spread_parts)

        # --- Stream C1 Seeds (Role 2): 0-ODE 1D Continuous Fiber Sweeps ---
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

        # --- Stream C2 Seeds (Role 2): 0-ODE Discrete-Motif Counterfactual Toggle Pairs ---
        discrete_units = [u.unit_id for u in m.units if u.count > 0 and (not u.is_fiber)]
        discrete_seeds = []
        if discrete_units and cfg.discrete_cliff_count > 0:
            cand_bg = []
            for _, _, ck, ui, uj in top_epi_pairs[:cfg.discrete_cliff_count]:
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
            np.asarray(stream_e2_boosts, dtype=np.float64) if stream_e2_boosts else np.empty(0, dtype=np.float64),
            np.asarray(stream_a_params, dtype=np.float64) if stream_a_params else np.empty((0, m.param_dim)),
            np.asarray(stream_b_params, dtype=np.float64) if stream_b_params else np.empty((0, m.param_dim)),
            fiber_seeds,
            discrete_seeds,
            pure_anchor_params,
            spread_anchor_bank,
            backbone_orders,
            epi_orders,
            dict(
                unit_cov_ratio_min_max=[round(float(cov_ratio.min()), 2), round(float(cov_ratio.max()), 2)] if len(cov_ratio) else [],
                unique_labeled_topologies=int(len(support_counts)),
                triangle_cliques_mined=int(len(top_triangle_cliques)),
                triangle_clique_mean_score=round(float(np.mean(triangle_scores_drawn)), 3) if triangle_scores_drawn else 0.0,
            ),
        )

    def _sweep_sparse_cliffs(self, fiber_seeds, discrete_seeds, predictor, domain):
        """Dual 0-ODE bifurcation sweeping: (C1) 1D continuous fibers + (C2) discrete counterfactuals."""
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
                boost = max(0.0, min(1.4, (ratio - 1.0) + (0.55 if has_jump else 0.0)))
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
                    bracket_boosts.append(max(0.0, min(1.2, ratio_d - 0.8)))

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
        """Seamless fallback for dense continuous domains (e.g. LHS [0, 1]^d)."""
        cfg = self.config
        severity = labeled_info['severity']
        u_train = domain.encode(inputs.params, rng=self.rng)
        bad_prob = np.power(np.maximum(severity, 1e-4), 1.05)
        bad_prob /= bad_prob.sum()

        n_guided = max(16, min(int(cfg.recomb_bank + cfg.order_explore_bank), max(budget * 4, 32)))
        n_pure = max(16, int(round(budget * 1.15 * cfg.pure_anchor_fraction * 1.45)))
        n_spread = max(32, int(round(budget * 1.15 * cfg.spread_anchor_fraction * 4.0)))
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

    def _dedup_streams(self, streams, domain, local_seen):
        """Encode and collision-filter a list of (tag, params_mat, boost_arr) streams."""
        cands, sigs, u_chunks, tags, boosts = [], [], [], [], []
        for s_tag, p_mat, b_arr in streams:
            if not len(p_mat):
                continue
            u_raw = domain.encode(p_mat, rng=self.rng)
            start_prop_idx = int(domain.next_index)
            c_acc, s_acc, u_acc = domain.make_candidates(u_raw, tag=f'compass_{s_tag}', extra_seen=local_seen)
            if not c_acc:
                continue
            local_seen.update(s_acc)
            cands.extend(c_acc)
            sigs.extend(s_acc)
            u_chunks.append(u_acc)
            tags.extend([s_tag] * len(c_acc))
            for ci in c_acc:
                orig_row = int(ci.metadata['generation_proposal_index']) - start_prop_idx
                boosts.append(float(b_arr[orig_row]) if 0 <= orig_row < len(b_arr) else 0.0)
        u_arr = np.vstack(u_chunks) if u_chunks else np.empty((0, domain.latent_dim), dtype=np.float64)
        boost_arr = np.asarray(boosts, dtype=np.float64) if boosts else np.empty(0, dtype=np.float64)
        return cands, sigs, u_arr, tags, boost_arr

    def _select_stratified_finalists(self, pre_score, strata_keys, strata_weights, max_fin, *, topos=None):
        """Select Stage-2 finalists per (order, context) stratum with prevalence-scaled per-unit cap."""
        n = len(pre_score)
        if n <= max_fin:
            return np.arange(n, dtype=int)
        if strata_keys is None or not strata_weights:
            n_top = int(round(max_fin * 0.85))
            n_bg = max_fin - n_top
            order_pre = np.argsort(-pre_score, kind='stable')
            top_idx = order_pre[:n_top]
            rem_idx = order_pre[n_top:]
            bg_idx = self.rng.choice(rem_idx, size=min(n_bg, len(rem_idx)), replace=False) if n_bg > 0 and len(rem_idx) > 0 else np.empty(0, dtype=int)
            return np.sort(np.concatenate((top_idx, bg_idx)))

        buckets = {}
        for i, key in enumerate(strata_keys):
            buckets.setdefault(key, []).append(i)
        quotas = _allocate_strata_quotas({k: len(v) for k, v in buckets.items()}, strata_weights, max_fin)

        picked = []
        for key in sorted(buckets.keys()):
            q = int(quotas.get(key, 0))
            if q <= 0:
                continue
            b_idx = np.asarray(buckets[key], dtype=int)
            if q >= len(b_idx):
                picked.extend(b_idx.tolist())
                continue
            order_b = b_idx[np.argsort(-pre_score[b_idx], kind='stable')]
            n_top = max(1, int(round(q * 0.85)))
            n_bg = q - n_top
            if topos is not None:
                k_ord = max(1, int(key[0]))
                cap_map = self._unit_cap_map(n_top, k_order=k_ord)
                top_sel = _greedy_degree_capped_select(order_b.tolist(), n_top, cap_map, lambda idx: topos[idx])
                top_set = set(top_sel)
                rem = np.array([i for i in order_b if i not in top_set], dtype=int)
                picked.extend(top_sel)
            else:
                picked.extend(order_b[:n_top].tolist())
                rem = order_b[n_top:]
            if n_bg > 0 and len(rem) > 0:
                bg = self.rng.choice(rem, size=min(n_bg, len(rem)), replace=False)
                picked.extend(bg.tolist())
        return np.sort(np.asarray(picked, dtype=int))

    def plan_round(self, inputs, truth, predictor, domain, budget):
        """Plan an entire round via Prevalence-Faithful Dual-Space Stratified FL & Degree-Capped 0-ODE Cliques."""
        self.cycles += 1
        budget = int(budget)
        cfg = self.config
        sketch_dim = min(int(cfg.sketch_dim), 512)
        device = getattr(predictor, 'device', self.device)

        # 1. Score all currently labeled training samples + single decomposition of labeled cohort
        labeled_info = labeled_badcase_metrics(predictor, inputs, truth, sketch_dim=sketch_dim)
        labeled_summary = labeled_info['summary']
        labeled_param_mat = self._active_params(inputs.params)
        is_sparse_ready = bool(self.manifold.is_sparse and len(self.manifold.units) > 0)

        # 2. Adaptive context probs + prevalence/novelty-adjusted degree-capped 0-ODE Epistasis -> Virtual Banks
        wt_preds = delta_preds = None
        ctx_probs = {}
        epi_diag = {}
        ctx_diag = {}
        backbone_orders = {}
        epi_orders = {}
        exact_counts = Counter()
        if is_sparse_ready:
            labeled_unit_mat, unit_topos, _, u_maps, ctx_maps = self.manifold.decompose_matrix(inputs.params)
            u_main, u_raw, pair_score, cov_ratio, exact_counts, pair_counts, support_counts = (
                self._compute_unit_attributions(labeled_unit_mat, unit_topos, ctx_maps, labeled_info['severity'])
            )
            ctx_probs, ctx_diag = self._compute_adaptive_context_probs(inputs, labeled_info['severity'])
            ctx_keys, wt_preds, delta_preds = self._build_single_unit_table(predictor, domain)
            top_epi_pairs, epi2_norm_map, epi_diag = self._scan_exhaustive_2way_epistasis(
                ctx_keys, wt_preds, delta_preds, ctx_probs, cov_ratio, exact_counts, pair_counts, predictor, domain
            )
            max_k_eff = min(int(self.manifold.max_order if cfg.max_order is None else cfg.max_order), max(1, len(self.manifold.valid_blocks)))
            top_triangle_cliques = self._mine_triangle_epistasis_cliques(
                ctx_keys, epi2_norm_map, ctx_probs, cov_ratio, exact_counts, pair_counts, max_k_eff
            )
            (
                p_e1, p_e2, b_e2, p_a, p_b, fiber_seeds, discrete_seeds,
                p_pure_anc, p_spread_bank,
                backbone_orders, epi_orders, attr_diag,
            ) = self._synthesize_sparse_streams(
                inputs, labeled_info, budget, unit_topos, u_maps, ctx_maps,
                u_main, u_raw, pair_score, cov_ratio, support_counts,
                top_epi_pairs, top_triangle_cliques, epi2_norm_map, ctx_probs,
            )
            p_c, c_boost, cliff_diag = self._sweep_sparse_cliffs(fiber_seeds, discrete_seeds, predictor, domain)
            epi_streams = [
                ('epi_pair', p_e1, np.zeros(len(p_e1), dtype=np.float64)),
                ('epi_triple', p_e2, b_e2),
                ('cliff_bracket', p_c, c_boost),
            ]
            res_streams = [
                ('recomb', p_a, np.zeros(len(p_a), dtype=np.float64)),
                ('order_epistasis', p_b, np.zeros(len(p_b), dtype=np.float64)),
            ]
        else:
            labeled_unit_mat = None
            p_guided, p_pure_anc, p_spread_bank = self._synthesize_dense_streams(inputs, labeled_info, domain, budget)
            epi_streams = []
            res_streams = [('dense_guided', p_guided, np.zeros(len(p_guided), dtype=np.float64))]
            cov_ratio = np.empty(0, dtype=np.float64)
            attr_diag = {}
            cliff_diag = {}

        # 3. Decoupled role budgets (50% Backbone [24% Pure + 26% Dual-Space Spread] + 25% Epistasis/Cliff + 25% Residual)
        plan_total = int(np.ceil(budget * 1.15))
        n_pure_pick = min(plan_total, max(1, int(round(plan_total * cfg.pure_anchor_fraction))))
        n_spread_pick = min(plan_total - n_pure_pick, max(1, int(round(plan_total * cfg.spread_anchor_fraction))))
        n_epi_pick = min(plan_total - n_pure_pick - n_spread_pick, int(round(plan_total * cfg.epistasis_fraction))) if epi_streams else 0
        n_res_pick = max(0, plan_total - n_pure_pick - n_spread_pick - n_epi_pick)

        # Deduplicate Role 1, Role 2, and Role 3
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

        r2_cands, r2_sigs, r2_u, r2_tags, r2_boost = self._dedup_streams(epi_streams, domain, local_seen)
        r3_cands, r3_sigs, r3_u, r3_tags, r3_boost = self._dedup_streams(res_streams, domain, local_seen)

        # Build conditioned dual-space set L U PureAnchors
        if len(pure_p_sel) > 0:
            pure_view = self._prepare_pool_view(pure_p_sel, domain)
            _, pure_sum, _, _ = forward_latent_and_summary(predictor, pure_view, sketch_dim=sketch_dim, need_physical=False)
            cond_summary = np.vstack((labeled_summary, pure_sum)) if len(labeled_summary) else pure_sum
            cond_param_mat = np.vstack((labeled_param_mat, self._active_params(pure_p_sel))) if len(labeled_param_mat) else self._active_params(pure_p_sel)
            if is_sparse_ready and labeled_unit_mat is not None:
                cond_unit_mat = np.vstack((labeled_unit_mat, self.manifold.decompose_matrix(pure_p_sel)[0]))
            else:
                cond_unit_mat = None
        else:
            cond_summary = labeled_summary
            cond_param_mat = labeled_param_mat
            cond_unit_mat = labeled_unit_mat

        # 4. Role 1B: Prevalence-Faithful Dual-Space Stratified Submodular Facility Location Spread Anchors (26%)
        chosen_spread = []
        if len(spr_c) > 0 and n_spread_pick > 0:
            spr_p_mat = domain.decode(spr_u)
            spr_view = self._prepare_pool_view(spr_p_mat, domain)
            _, spr_sum, _, _ = forward_latent_and_summary(predictor, spr_view, sketch_dim=sketch_dim, need_physical=False)
            spr_param_mat = self._active_params(spr_p_mat)
            if is_sparse_ready:
                spr_unit_mat, spr_topos, _, _, _ = self.manifold.decompose_matrix(spr_p_mat)
                spr_strata = [(len(spr_topos[i]), self._ctx_key_from_row(spr_p_mat[i])) for i in range(len(spr_p_mat))]
                spr_weights = self._build_strata_weights(spr_strata, backbone_orders, ctx_probs)
                # Density-calibrated empirical prior weight (zero error bias) preventing FL rare-unit inversion
                spr_prev = self._prevalence_density_factor(spr_topos, exponent=0.75)
                inv_cov_spr = np.power(cov_ratio, -0.75) if len(cov_ratio) else None
                if inv_cov_spr is not None:
                    for i_s, uids in enumerate(spr_topos):
                        if uids:
                            spr_prev[i_s] *= float(np.clip(np.mean(inv_cov_spr[list(uids)]), 0.35, 2.20))
            else:
                spr_unit_mat = None
                spr_strata = None
                spr_weights = None
                spr_prev = None
            spr_sel = stratified_trajectory_diverse_select(
                spr_sum, min(n_spread_pick, len(spr_c)),
                strata_keys=spr_strata,
                strata_weights=spr_weights,
                labeled_summary=cond_summary,
                cand_unit_mat=spr_unit_mat,
                labeled_unit_mat=cond_unit_mat,
                cand_param_mat=spr_param_mat,
                labeled_param_mat=cond_param_mat,
                risk_weights=spr_prev,
                alpha=1.0,
                pca_dim=cfg.pca_dim,
                topo_weight=cfg.topo_weight,
                param_weight=cfg.param_weight,
                device=device,
            )
            chosen_spread = [(spr_c[int(i)], spr_s[int(i)], 'spread_anchor') for i in spr_sel]
            if len(spr_sel):
                cond_summary = np.vstack((cond_summary, spr_sum[spr_sel])) if len(cond_summary) else spr_sum[spr_sel]
                cond_param_mat = np.vstack((cond_param_mat, spr_param_mat[spr_sel])) if len(cond_param_mat) else spr_param_mat[spr_sel]
                if is_sparse_ready and cond_unit_mat is not None and spr_unit_mat is not None:
                    cond_unit_mat = np.vstack((cond_unit_mat, spr_unit_mat[spr_sel]))

        # 5. Single-pass 0-ODE scoring over [Role 2; Role 3] + Single RelPRE pass over [Role 2 finalists; Full Role 3]
        chosen_epi = []
        chosen_res = []
        ridge_r2 = 0.0
        phys_active = False
        stream_counts = Counter()
        n_r2 = len(r2_cands)
        n_r3 = len(r3_cands)
        n_virtual_guided = n_r2 + n_r3

        if n_virtual_guided > 0 and (n_epi_pick + n_res_pick) > 0:
            r2_p = domain.decode(r2_u) if n_r2 > 0 else np.empty((0, self.manifold.param_dim), dtype=np.float64)
            r3_p = domain.decode(r3_u) if n_r3 > 0 else np.empty((0, self.manifold.param_dim), dtype=np.float64)
            all_p = np.vstack((r2_p, r3_p)) if (n_r2 > 0 and n_r3 > 0) else (r2_p if n_r2 > 0 else r3_p)
            all_param_mat = self._active_params(all_p)

            if is_sparse_ready:
                all_unit_mat, all_topos, _, _, _ = self.manifold.decompose_matrix(all_p)
                all_ctx_keys = [self._ctx_key_from_row(row) for row in all_p]
                all_orders = np.array([len(t) for t in all_topos], dtype=int)
                all_cov_damp = np.ones(n_virtual_guided, dtype=np.float64)
                inv_cov_sel = np.power(cov_ratio, -0.75) if len(cov_ratio) else None
                for idx_g, uids in enumerate(all_topos):
                    if uids:
                        u_d = float(np.clip(np.mean(inv_cov_sel[list(uids)]), 0.35, 2.20)) if inv_cov_sel is not None else 1.0
                        # Exact-topology novelty damping on k>=2 & discrete k=1 prevents cross-round pair/clique hoarding
                        apply_topo_nov = (len(uids) >= 2) or (not self.manifold.units[uids[0]].is_fiber)
                        if apply_topo_nov:
                            ex_n = exact_counts.get((uids, all_ctx_keys[idx_g]), 0)
                            t_d = float(1.0 / ((1.0 + ex_n) ** 0.35))
                        else:
                            t_d = 1.0
                        all_cov_damp[idx_g] = u_d * t_d
            else:
                all_unit_mat = None
                all_topos = None
                all_ctx_keys = None
                all_orders = None
                all_cov_damp = np.ones(n_virtual_guided, dtype=np.float64)

            all_view = self._prepare_pool_view(all_p, domain)
            all_lat, all_sum, all_epi_raw = forward_latent_summary_and_epistasis(
                predictor, all_view,
                cand_topos=all_topos, cand_ctx_keys=all_ctx_keys,
                wt_preds=wt_preds, delta_preds=delta_preds,
                sketch_dim=sketch_dim,
            )
            all_ridge_raw, ridge_r2 = fit_and_predict_ridge_risk(
                labeled_info['latent'], labeled_info['summary'], labeled_info['severity'],
                all_lat, all_sum,
            )

            # Role 2 Stage-1 stratified finalist funnel
            if n_r2 > 0 and n_epi_pick > 0:
                r2_orders = all_orders[:n_r2] if all_orders is not None else None
                r2_ctx = all_ctx_keys[:n_r2] if all_ctx_keys is not None else None
                r2_strata = [(int(r2_orders[i]), r2_ctx[i]) for i in range(n_r2)] if is_sparse_ready else None
                r2_strata_w = self._build_strata_weights(r2_strata, epi_orders, ctx_probs) if is_sparse_ready else None

                r2_ridge_norm = _stratified_median_norm(all_ridge_raw[:n_r2], r2_orders, r2_ctx, lo=0.25, hi=4.0)
                r2_epi_norm = _stratified_median_norm(
                    all_epi_raw[:n_r2], r2_orders, r2_ctx, lo=0.40, hi=3.5, skip_orders=(0, 1)
                )
                w2_r, w2_e = float(cfg.epi_ridge_weight), float(cfg.epi_epistasis_weight)
                r2_prev = self._prevalence_density_factor(all_topos[:n_r2], exponent=0.55) if is_sparse_ready else np.ones(n_r2)
                r2_pre = (
                    np.power(np.maximum(r2_ridge_norm, 1e-3), w2_r / max(w2_r + w2_e, 1e-6))
                    * np.power(np.maximum(r2_epi_norm, 1e-3), w2_e / max(w2_r + w2_e, 1e-6))
                    * (1.0 + r2_boost)
                    * all_cov_damp[:n_r2]
                    * r2_prev
                )
                max_r2_fin = max(int(cfg.epi_finalist_pool_size), n_epi_pick * 3)
                r2_fin_idx = self._select_stratified_finalists(
                    r2_pre, r2_strata, r2_strata_w, max_r2_fin,
                    topos=(all_topos[:n_r2] if is_sparse_ready else None),
                )
            else:
                r2_fin_idx = np.empty(0, dtype=int)
                r2_ridge_norm = r2_epi_norm = r2_prev = np.empty(0, dtype=np.float64)
                r2_orders = r2_ctx = r2_strata = r2_strata_w = None

            # Role 3 uses ZERO Stage-1 truncation
            r3_active = (n_r3 > 0 and n_res_pick > 0)
            r3_global_idx = np.arange(n_r2, n_r2 + n_r3, dtype=int) if r3_active else np.empty(0, dtype=int)

            # Single combined RelPRE pass over [Role 2 finalists; Full Role 3]
            phys_global_idx = np.concatenate((r2_fin_idx, r3_global_idx))
            if len(phys_global_idx) > 0:
                phys_view = PoolInputs(
                    np.arange(len(phys_global_idx)),
                    all_view.params[phys_global_idx],
                    all_view.initial[phys_global_idx],
                )
                s_phys_all, _, phys_active = calibrate_and_score_physics(
                    predictor, inputs, phys_view, seed=self.seed + self.cycles
                )
            else:
                s_phys_all = np.empty(0, dtype=np.float64)

            n_r2_fin = len(r2_fin_idx)

            # --- Role 2 Selection: Dual-Space Stratified Facility Location over Epistasis & Cliff Finalists (25%) ---
            if n_r2_fin > 0 and n_epi_pick > 0:
                r2_fin_orders = r2_orders[r2_fin_idx] if r2_orders is not None else None
                r2_fin_ctx = [r2_ctx[int(i)] for i in r2_fin_idx] if r2_ctx is not None else None
                r2_fin_strata = [r2_strata[int(i)] for i in r2_fin_idx] if r2_strata is not None else None
                r2_phys_norm = _stratified_median_norm(s_phys_all[:n_r2_fin], r2_fin_orders, r2_fin_ctx, lo=0.25, hi=4.0)

                w2_r = float(cfg.epi_ridge_weight)
                w2_e = float(cfg.epi_epistasis_weight)
                w2_p = float(cfg.epi_physics_weight) if phys_active else 0.0
                w2_sum = max(w2_r + w2_e + w2_p, 1e-8)
                r2_risk = (
                    np.power(np.maximum(r2_ridge_norm[r2_fin_idx], 1e-3), w2_r / w2_sum)
                    * np.power(np.maximum(r2_epi_norm[r2_fin_idx], 1e-3), w2_e / w2_sum)
                    * np.power(np.maximum(r2_phys_norm, 1e-3), w2_p / w2_sum)
                    * (1.0 + r2_boost[r2_fin_idx])
                    * all_cov_damp[r2_fin_idx]
                    * r2_prev[r2_fin_idx]
                )
                r2_fin_unit = all_unit_mat[r2_fin_idx] if all_unit_mat is not None else None
                r2_fin_param = all_param_mat[r2_fin_idx]
                r2_sel_loc = stratified_trajectory_diverse_select(
                    all_sum[r2_fin_idx], min(n_epi_pick, n_r2_fin),
                    strata_keys=r2_fin_strata,
                    strata_weights=r2_strata_w,
                    labeled_summary=cond_summary,
                    cand_unit_mat=r2_fin_unit,
                    labeled_unit_mat=cond_unit_mat,
                    cand_param_mat=r2_fin_param,
                    labeled_param_mat=cond_param_mat,
                    risk_weights=r2_risk,
                    alpha=cfg.epi_risk_alpha,
                    pca_dim=cfg.pca_dim,
                    topo_weight=cfg.topo_weight,
                    param_weight=cfg.param_weight,
                    device=device,
                )
                sel_r2_orig = r2_fin_idx[r2_sel_loc]
                for orig_i in sel_r2_orig:
                    oi = int(orig_i)
                    chosen_epi.append((r2_cands[oi], r2_sigs[oi], r2_tags[oi]))
                    stream_counts[r2_tags[oi]] += 1
                if len(sel_r2_orig):
                    cond_summary = np.vstack((cond_summary, all_sum[sel_r2_orig])) if len(cond_summary) else all_sum[sel_r2_orig]
                    cond_param_mat = np.vstack((cond_param_mat, all_param_mat[sel_r2_orig])) if len(cond_param_mat) else all_param_mat[sel_r2_orig]
                    if is_sparse_ready and cond_unit_mat is not None and all_unit_mat is not None:
                        cond_unit_mat = np.vstack((cond_unit_mat, all_unit_mat[sel_r2_orig]))

            # --- Role 3 Selection: Dual-Space Stratified Facility Location over Full Residual Pool (25%) ---
            if r3_active:
                r3_orders = all_orders[n_r2:] if all_orders is not None else None
                r3_ctx = all_ctx_keys[n_r2:] if all_ctx_keys is not None else None
                r3_strata = [(int(r3_orders[i]), r3_ctx[i]) for i in range(n_r3)] if is_sparse_ready else None
                r3_strata_w = self._build_strata_weights(r3_strata, backbone_orders, ctx_probs) if is_sparse_ready else None

                r3_ridge_norm = _stratified_median_norm(all_ridge_raw[n_r2:], r3_orders, r3_ctx, lo=0.25, hi=4.0)
                r3_epi_norm = _stratified_median_norm(
                    all_epi_raw[n_r2:], r3_orders, r3_ctx, lo=0.40, hi=3.5, skip_orders=(0, 1)
                )
                r3_phys_norm = _stratified_median_norm(s_phys_all[n_r2_fin:], r3_orders, r3_ctx, lo=0.25, hi=4.0)

                w3_r = float(cfg.residual_ridge_weight)
                w3_e = float(cfg.residual_epistasis_weight) if is_sparse_ready else 0.0
                w3_p = float(cfg.residual_physics_weight) if phys_active else 0.0
                w3_sum = max(w3_r + w3_e + w3_p, 1e-8)
                r3_prev = self._prevalence_density_factor(all_topos[n_r2:], exponent=0.75) if is_sparse_ready else np.ones(n_r3)
                r3_risk = (
                    np.power(np.maximum(r3_ridge_norm, 1e-3), w3_r / w3_sum)
                    * np.power(np.maximum(r3_epi_norm, 1e-3), w3_e / w3_sum)
                    * np.power(np.maximum(r3_phys_norm, 1e-3), w3_p / w3_sum)
                    * (1.0 + r3_boost)
                    * all_cov_damp[n_r2:]
                    * r3_prev
                )
                r3_unit = all_unit_mat[n_r2:] if all_unit_mat is not None else None
                r3_param = all_param_mat[n_r2:]
                r3_budget = min(n_res_pick + max(0, n_epi_pick - len(chosen_epi)), n_r3)
                r3_sel_loc = stratified_trajectory_diverse_select(
                    all_sum[n_r2:], r3_budget,
                    strata_keys=r3_strata,
                    strata_weights=r3_strata_w,
                    labeled_summary=cond_summary,
                    cand_unit_mat=r3_unit,
                    labeled_unit_mat=cond_unit_mat,
                    cand_param_mat=r3_param,
                    labeled_param_mat=cond_param_mat,
                    risk_weights=r3_risk,
                    alpha=cfg.residual_risk_alpha,
                    pca_dim=cfg.pca_dim,
                    topo_weight=cfg.topo_weight,
                    param_weight=cfg.param_weight,
                    device=device,
                )
                for loc_i in r3_sel_loc:
                    li = int(loc_i)
                    chosen_res.append((r3_cands[li], r3_sigs[li], r3_tags[li]))
                    stream_counts[r3_tags[li]] += 1

        # 6. Deterministically interleave all 4 roles proportionally so [:budget] matches every role & stratum
        combined = _interleave_lists([
            ('pure_anchor', chosen_pure),
            ('spread_anchor', chosen_spread),
            ('epistasis_surgery', chosen_epi),
            ('residual_coverage', chosen_res),
        ])

        self.planned = combined
        l0_vals = []
        unit_orders = []
        ctx_counts = Counter()
        for cand, _, _ in combined[:budget]:
            vec = np.array([cand.overrides.get(k, self.manifold.wt[j]) for j, k in enumerate(domain.param_names)], dtype=np.float64)
            l0_vals.append(int(is_perturbed(vec, self.manifold.wt).sum()))
            if is_sparse_ready:
                sm_map, _ = self.manifold.decompose_row(vec)
                unit_orders.append(len(self.manifold.submodes_to_units(sm_map.values())))
                if self.manifold.context_vars:
                    ctx_counts[str(self._ctx_key_from_row(vec))] += 1

        self.last_diagnostics = dict(
            version='compass_v6',
            cycle=int(self.cycles),
            manifold=self.manifold.summary(),
            virtual_guided_screened=int(n_virtual_guided),
            planned_total=int(len(combined)),
            pure_anchor_planned=int(len(chosen_pure)),
            spread_anchor_planned=int(len(chosen_spread)),
            epistasis_planned=int(len(chosen_epi)),
            residual_planned=int(len(chosen_res)),
            guided_planned=int(len(chosen_epi) + len(chosen_res)),
            guided_streams=dict(stream_counts),
            planned_unit_orders=dict(sorted(Counter(unit_orders).items())) if unit_orders else {},
            planned_context_counts=dict(sorted(ctx_counts.items())) if ctx_counts else {},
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
