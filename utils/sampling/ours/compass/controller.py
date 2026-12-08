"""COMPASS v9: Minimal Pure Black-Box Active Query Synthesis on Causal Compositional Manifolds.

Zero candidate pool, zero ensemble (M=1), zero analytical ODE equations, zero domain hardcoding.

Three clean, domain-agnostic modules under matched Track-1 candidate budget (N = 8,500 / round):
1. Zero-Prior Causal Compositional Manifold Discovery (ambient context decoupling, 1D dosage fibers,
   high-lift composite atomic units, statistical conditional context support P(c, S) = P(c) P(S | c));
2. Unified Matched-Budget Virtual Pool (75% causal manifold prior + 25% 0-ODE compositional epistasis
   2-way pair & 3-edge C3 triangle clique synthesis, zero wasted forward passes);
3. Clean 2-Way Pure Black-Box Dual-Space Selection (50% Unweighted Coverage Backbone [25% prior +
   25% unweighted Dual-Space FL] + 50% Conditioned Black-Box Targeted FL using equal-weight
   Ridge * E_epi * Persistent Dynamical Activity).
"""
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np

from ...contracts import PoolInputs
from .manifold import CompositionalManifold, is_perturbed
from .scoring import (
    fit_and_predict_ridge_risk,
    forward_blackbox_signals,
    labeled_badcase_metrics,
)
from .selection import stratified_trajectory_diverse_select


@dataclass(frozen=True)
class CompassConfig:
    """Minimal configuration for pure black-box 2-way COMPASS v9 (6 core algorithm hyperparameters)."""
    candidate_pool_size: int = 8500     # Protocol-matched virtual pool size (exact parity with Track 1 shard)
    backbone_fraction: float = 0.50     # Unweighted coverage backbone (half prior, half unweighted Dual-Space FL)
    epistasis_fraction: float = 0.25    # Fraction of virtual pool from 0-ODE compositional epistasis synthesis
    strata_temper: float = 0.75         # Tempering exponent gamma for P0(k)^gamma and P0(c)^gamma * err(c)^0.5
    risk_alpha: float = 0.50            # Risk temperature in targeted Facility Location w_i = r_i^alpha
    pca_dim: int = 16                   # Compact PCA dynamical trajectory summary dimension
    topo_weight: float = 0.25           # Compositional motif-topology weight in Dual-Space Facility Location
    param_weight: float = 0.35          # Robust active-parameter geometry weight in Dual-Space Facility Location
    bandwidth_quantile: float = 0.25    # Local neighborhood quantile for RBF kernel bandwidth calibration
    sketch_dim: int = 512               # Projected latent sketch dimension for Ridge risk predictor


def _stratified_median_norm(values, orders, ctx_keys, *, lo=0.33, hi=3.0, min_bucket=12, skip_orders=()):
    """Symmetrically normalize a nonnegative risk signal by its (order, context) stratum median."""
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


def _interleave_lists(named_lists):
    """Deterministically interleave role lists proportionally so any prefix preserves exact role ratios."""
    active = [(name, items) for name, items in named_lists if len(items) > 0]
    if not active:
        return []
    pos = {name: 0 for name, _ in active}
    totals = {name: len(items) for name, items in active}
    total_out = sum(totals.values())
    lookup = {name: items for name, items in active}
    out = []
    for _ in range(total_out):
        best = min(
            (name for name, _ in active if pos[name] < totals[name]),
            key=lambda name: ((pos[name] + 0.5) / totals[name], name),
        )
        out.append(lookup[best][pos[best]])
        pos[best] += 1
    return out


class CompassController:
    """Minimal pure black-box 2-way pool-free active query synthesis controller."""

    def __init__(self, initial_params, seed=42, config=None, device='cpu'):
        self.seed = int(seed)
        self.config = config if config is not None else CompassConfig()
        self.device = str(device)
        self.rng = np.random.default_rng(self.seed + 7919)
        self.manifold = CompositionalManifold(np.asarray(initial_params, dtype=np.float64))
        self.cycles = 0
        self.planned = []
        self.last_diagnostics = {}

        p0 = np.asarray(initial_params, dtype=np.float64)
        if self.manifold.is_sparse and self.manifold.units:
            act_set = set()
            for u in self.manifold.units:
                act_set.update(u.cols)
            for cv in self.manifold.context_vars:
                act_set.add(cv.col)
            self._active_cols = np.asarray(sorted(act_set), dtype=int)
        else:
            span = p0.max(axis=0) - p0.min(axis=0)
            self._active_cols = np.flatnonzero(span > 1e-12)
            if len(self._active_cols) == 0:
                self._active_cols = np.arange(p0.shape[1], dtype=int)

    def _active_params(self, params_mat):
        arr = np.asarray(params_mat, dtype=np.float64)
        if arr.ndim != 2 or len(arr) == 0:
            return np.empty((0, len(self._active_cols)), dtype=np.float64)
        return arr[:, self._active_cols]

    def _ctx_key_from_row(self, p_vec):
        if not self.manifold.context_vars:
            return ()
        cmap = self.manifold.context_idx_from_values(self.manifold.decompose_context(p_vec))
        return tuple(int(cmap[cv.col]) for cv in self.manifold.context_vars)

    def _ctx_map_from_key(self, ck):
        return {cv.col: int(ck[i]) for i, cv in enumerate(self.manifold.context_vars)}

    def _tempered_distributions(self, labeled_params, labeled_severity):
        """Compute tempered order P0(k)^gamma and residual-aware context P0(c)^gamma * err(c)^0.5."""
        m = self.manifold
        gamma = float(self.config.strata_temper)

        max_k = max(1, int(m.max_order))
        raw_k = np.array([float(m.order_probs.get(k, 0.0)) for k in range(1, max_k + 1)], dtype=np.float64)
        if raw_k.sum() <= 0:
            raw_k = np.ones(max_k, dtype=np.float64)
        raw_k = np.maximum(raw_k / raw_k.sum(), 1e-4)
        t_k = np.power(raw_k, gamma)
        t_k = t_k / t_k.sum()
        order_probs = {k: float(t_k[k - 1]) for k in range(1, max_k + 1)}

        ctx_probs = {}
        sev = np.asarray(labeled_severity, dtype=np.float64)
        g_sev = max(float(np.mean(sev)), 1e-6) if len(sev) else 1.0
        for cv in m.context_vars:
            p0_c = np.maximum(np.asarray(cv.probs, dtype=np.float64), 1e-4)
            p0_c = p0_c / p0_c.sum()
            err_c = np.ones(len(cv.values), dtype=np.float64)
            if len(labeled_params) == len(sev) and len(sev) > 0:
                col_v = np.asarray(labeled_params[:, cv.col], dtype=np.float64)
                c_idx = np.argmin(np.abs(col_v[:, None] - cv.values[None, :]), axis=1)
                for j in range(len(cv.values)):
                    mk = (c_idx == j)
                    if int(mk.sum()) >= 16:
                        err_c[j] = float(np.clip(np.mean(sev[mk]) / g_sev, 0.5, 2.0))
            w_c = np.power(p0_c, gamma) * np.sqrt(err_c)
            ctx_probs[cv.col] = w_c / max(float(w_c.sum()), 1e-12)
        return order_probs, ctx_probs

    def _strata_weights(self, strata_keys, order_probs, ctx_probs):
        """Factorized target stratum weights q(k, c) = q(k) * q(c)."""
        out = {}
        for k, ck in set(strata_keys):
            wk = float(order_probs.get(int(k), 0.02))
            wc = 1.0
            for idx_c, cv in enumerate(self.manifold.context_vars):
                wc *= float(ctx_probs[cv.col][int(ck[idx_c])])
            out[(int(k), ck)] = max(wk * wc, 1e-6)
        return out

    def _prepare_pool_view(self, params_mat, domain):
        if not len(params_mat):
            n_vars = len(domain.backend.prepare_initial_conditions({})[1])
            return PoolInputs(
                np.empty(0, dtype=np.int64),
                np.empty((0, len(domain.param_names)), dtype=np.float32),
                np.empty((0, n_vars), dtype=np.float32),
            )
        inits = [
            domain.backend.prepare_initial_conditions(
                {k: float(row[j]) for j, k in enumerate(domain.param_names)}
            )[1]
            for row in params_mat
        ]
        return PoolInputs(
            np.arange(len(params_mat), dtype=np.int64),
            np.asarray(params_mat, dtype=np.float32),
            np.asarray(inits, dtype=np.float32),
        )

    def _build_single_unit_basis(self, predictor, domain):
        """Compute 0-ODE baseline F(c, empty) and single-unit shifts Delta F(u; c) (~140 forward passes)."""
        m = self.manifold
        if not m.is_sparse or not m.units:
            return {}, {}, 0

        ctx_keys = [()]
        if m.context_vars:
            ctx_keys = [tuple(int(x) for x in c) for c in np.ndindex(*[len(cv.values) for cv in m.context_vars])]

        rows = []
        meta = []
        for ck in ctx_keys:
            cmap = self._ctx_map_from_key(ck)
            ctx_ov = m.context_values_from_idx(cmap)
            rows.append(m.compose_units_canonical((), context_overrides=ctx_ov))
            meta.append(('wt', ck, -1))
            for u in m.units:
                if m.unit_allows_context(u.unit_id, cmap):
                    rows.append(m.compose_units_canonical((u.unit_id,), context_overrides=ctx_ov))
                    meta.append(('unit', ck, int(u.unit_id)))

        p_mat = np.asarray(rows, dtype=np.float32)
        view = self._prepare_pool_view(p_mat, domain)
        preds = []
        for _, pred_norm in predictor.batches(view):
            preds.append(pred_norm.detach().cpu().float())
        all_preds = np.concatenate([t.numpy() for t in preds], axis=0) if preds else np.empty((0, 0, 0), dtype=np.float32)

        import torch
        wt_preds = {}
        delta_preds = {}
        for i, (kind, ck, uid) in enumerate(meta):
            if kind == 'wt':
                wt_preds[ck] = torch.from_numpy(all_preds[i]).clone()
        for i, (kind, ck, uid) in enumerate(meta):
            if kind == 'unit' and ck in wt_preds:
                delta_preds[(ck, uid)] = torch.from_numpy(all_preds[i]) - wt_preds[ck]
        return wt_preds, delta_preds, len(rows)

    def _propose_epistasis_pairs(self, n_pairs, ctx_probs, labeled_pair_counts):
        """Propose diverse prevalence-calibrated, novelty-weighted k=2 pairs (part of the 8,500 pool)."""
        m = self.manifold
        if n_pairs <= 0 or len(m.units) < 2 or m.max_order < 2:
            return np.empty((0, m.param_dim), dtype=np.float64)

        p0_u = np.maximum(m.unit_prior, 1e-4)
        p0_u = p0_u / p0_u.sum()

        ctx_keys = [()]
        if m.context_vars:
            ctx_keys = [tuple(int(x) for x in c) for c in np.ndindex(*[len(cv.values) for cv in m.context_vars])]

        cand_specs = []
        cand_weights = []
        for ck in ctx_keys:
            cmap = self._ctx_map_from_key(ck)
            wc = 1.0
            for idx_c, cv in enumerate(m.context_vars):
                wc *= float(ctx_probs[cv.col][int(ck[idx_c])])
            avail = [u.unit_id for u in m.units if m.unit_allows_context(u.unit_id, cmap)]
            for ia in range(len(avail)):
                ua = avail[ia]
                for ib in range(ia + 1, len(avail)):
                    ub = avail[ib]
                    if not m.can_add_unit((ua,), ub):
                        continue
                    ex_n = labeled_pair_counts.get((ck, ua, ub), 0)
                    w = wc * float(np.sqrt(p0_u[ua] * p0_u[ub])) / float(np.sqrt(1.0 + ex_n))
                    cand_specs.append((ck, ua, ub))
                    cand_weights.append(w)

        if not cand_specs:
            return np.empty((0, m.param_dim), dtype=np.float64)

        w_arr = np.asarray(cand_weights, dtype=np.float64)
        w_arr = w_arr / max(w_arr.sum(), 1e-12)
        take = min(int(n_pairs), len(cand_specs))
        chosen_idx = self.rng.choice(len(cand_specs), size=take, replace=False, p=w_arr)

        rows = []
        for idx in chosen_idx:
            ck, ua, ub = cand_specs[int(idx)]
            ctx_ov = m.context_values_from_idx(self._ctx_map_from_key(ck))
            rows.append(m.compose_units((ua, ub), self.rng, context_overrides=ctx_ov))
        return np.asarray(rows, dtype=np.float64)

    def _propose_triangle_cliques(self, n_triples, scored_topos, scored_ctx_keys, scored_epi, scored_act, labeled_topo_counts):
        """Mine 0-ODE 3-edge C3 triangle cliques directly from already-scored k=2 candidates (ZERO extra scans)."""
        m = self.manifold
        if n_triples <= 0 or m.max_order < 3 or len(scored_topos) == 0:
            return np.empty((0, m.param_dim), dtype=np.float64), 0.0

        k2_idx = [i for i, t in enumerate(scored_topos) if len(t) == 2]
        if len(k2_idx) < 3:
            return np.empty((0, m.param_dim), dtype=np.float64), 0.0

        k2_epi = np.asarray([scored_epi[i] for i in k2_idx], dtype=np.float64)
        k2_act = np.asarray([scored_act[i] for i in k2_idx], dtype=np.float64)
        epi_med = max(float(np.median(k2_epi[k2_epi > 1e-8])) if np.any(k2_epi > 1e-8) else 1.0, 1e-8)
        act_med = max(float(np.median(k2_act[k2_act > 1e-8])) if np.any(k2_act > 1e-8) else 1.0, 1e-8)

        edge_scores = {}
        for pos, i in enumerate(k2_idx):
            ua, ub = scored_topos[i]
            ck = scored_ctx_keys[i]
            en = float(np.clip(k2_epi[pos] / epi_med, 0.25, 4.0))
            an = float(np.clip(k2_act[pos] / act_med, 0.33, 3.0))
            sc = float(np.sqrt(en * an))
            key = (ck, ua, ub)
            if key not in edge_scores or sc > edge_scores[key]:
                edge_scores[key] = sc

        by_ctx_adj = {}
        for (ck, ua, ub), sc in edge_scores.items():
            adj = by_ctx_adj.setdefault(ck, {})
            adj.setdefault(ua, {})[ub] = sc
            adj.setdefault(ub, {})[ua] = sc

        p0_u = np.maximum(m.unit_prior, 1e-4)
        p0_u = p0_u / p0_u.sum()

        cliques = []
        for ck, adj in by_ctx_adj.items():
            nodes = sorted(adj.keys())
            for ia in range(len(nodes)):
                a = nodes[ia]
                nbrs_a = adj[a]
                higher_a = sorted(b for b in nbrs_a if b > a)
                for ib in range(len(higher_a)):
                    b = higher_a[ib]
                    nbrs_b = adj.get(b, {})
                    s_ab = nbrs_a[b]
                    for ic in range(ib + 1, len(higher_a)):
                        c = higher_a[ic]
                        s_bc = nbrs_b.get(c)
                        if s_bc is None:
                            continue
                        if not (m.can_add_unit((a,), b) and m.can_add_unit((a, b), c)):
                            continue
                        c3 = float((s_ab * nbrs_a[c] * s_bc) ** (1.0 / 3.0))
                        ex_3 = labeled_topo_counts.get((ck, (a, b, c)), 0)
                        prev_w = float((p0_u[a] * p0_u[b] * p0_u[c]) ** (1.0 / 6.0))
                        score = c3 * prev_w / float(np.sqrt(1.0 + ex_3))
                        cliques.append((score, c3, ck, (a, b, c)))

        if not cliques:
            return np.empty((0, m.param_dim), dtype=np.float64), 0.0

        cliques.sort(key=lambda x: -x[0])
        top_k = cliques[:max(int(n_triples) * 2, 128)]
        mean_c3 = float(np.mean([x[1] for x in top_k[:min(len(top_k), int(n_triples))]]))

        rows = []
        n_det = min(len(top_k), int(n_triples) // 2)
        for j in range(n_det):
            _, _, ck, triple = top_k[j]
            ctx_ov = m.context_values_from_idx(self._ctx_map_from_key(ck))
            rows.append(m.compose_units(triple, self.rng, context_overrides=ctx_ov))

        rem = int(n_triples) - len(rows)
        if rem > 0:
            w = np.asarray([x[0] for x in top_k], dtype=np.float64)
            w = w / max(w.sum(), 1e-12)
            picks = self.rng.choice(len(top_k), size=rem, replace=True, p=w)
            for idx in picks:
                _, _, ck, triple = top_k[int(idx)]
                ctx_ov = m.context_values_from_idx(self._ctx_map_from_key(ck))
                rows.append(m.compose_units(triple, self.rng, context_overrides=ctx_ov))
        return np.asarray(rows, dtype=np.float64), mean_c3

    def _propose_dense_pool(self, inputs, labeled_info, domain, pool_size):
        """Clean black-box dense fallback (e.g. LHS): 75% prior + 25% local perturbation around high-error rows."""
        n_epi = int(round(pool_size * float(self.config.epistasis_fraction)))
        n_prior = max(1, int(pool_size) - n_epi)
        u_prior = domain.sample_prior_u(n_prior, rng=self.rng)
        parts = [domain.decode(u_prior)]

        if n_epi > 0 and len(inputs.params) > 0:
            u_lab = domain.encode(inputs.params, rng=self.rng)
            sev = np.asarray(labeled_info['severity'], dtype=np.float64)
            p_sev = sev / max(sev.sum(), 1e-12)
            parents = self.rng.choice(len(u_lab), size=n_epi, replace=True, p=p_sev)
            u_local = np.clip(u_lab[parents] + self.rng.normal(0.0, 0.08, size=(n_epi, u_lab.shape[1])), 0.0, 1.0)
            parts.append(domain.decode(u_local))
        return np.vstack(parts)

    def _dedup_params(self, params_mat, domain, local_seen, tag):
        """Encode, filter collisions/duplicates against domain + local_seen, and return unique candidates."""
        if len(params_mat) == 0:
            return [], [], np.empty((0, 0), dtype=np.float64)
        u_enc = domain.encode(params_mat, rng=self.rng)
        cands, sigs, u_acc = domain.make_candidates(u_enc, tag=tag, extra_seen=local_seen)
        local_seen.update(sigs)
        return cands, sigs, u_acc

    def plan_round(self, inputs, truth, predictor, domain, budget):
        """Plan one round via pure black-box 8,500-candidate synthesis + 2-Way (Backbone / Targeted) Dual-Space FL."""
        self.cycles += 1
        cfg = self.config
        budget = int(budget)
        plan_total = int(np.ceil(budget * 1.15))
        pool_target = max(int(cfg.candidate_pool_size), plan_total * 2)
        sketch_dim = int(cfg.sketch_dim)
        m = self.manifold
        is_sparse = bool(m.is_sparse and len(m.units) > 0)

        # 1. Single-pass labeled cohort feedback (100% pure black-box: zero ODE equations)
        labeled_info = labeled_badcase_metrics(predictor, inputs, truth, sketch_dim=sketch_dim)
        labeled_summary = labeled_info['summary']
        labeled_param_mat = self._active_params(inputs.params)
        labeled_unit_mat = None
        labeled_pair_counts = Counter()
        labeled_topo_counts = Counter()
        if is_sparse:
            labeled_unit_mat, lab_topos, _, _, _ = m.decompose_matrix(inputs.params)
            for i, uids in enumerate(lab_topos):
                ck = self._ctx_key_from_row(inputs.params[i])
                labeled_topo_counts[(ck, uids)] += 1
                if len(uids) >= 2:
                    for ia in range(len(uids)):
                        for ib in range(ia + 1, len(uids)):
                            labeled_pair_counts[(ck, uids[ia], uids[ib])] += 1

        # 2. Build unified N = 8,500 virtual candidate pool and evaluate ONCE with black-box FNO (M=1)
        local_seen = set()
        basis_evals = 0
        mean_c3 = 0.0
        n_prior_cands = 0
        n_pair_cands = 0
        n_triple_cands = 0
        ctx_diag = {}

        if is_sparse:
            order_probs, ctx_probs = self._tempered_distributions(inputs.params, labeled_info['severity'])
            ctx_diag = {str(col): [round(float(x), 3) for x in probs] for col, probs in ctx_probs.items()}
            wt_preds, delta_preds, basis_evals = self._build_single_unit_basis(predictor, domain)

            n_epi_budget = int(round(pool_target * float(cfg.epistasis_fraction)))
            n_prior_budget = max(plan_total, pool_target - n_epi_budget)
            n_pairs_budget = int(round(n_epi_budget * 0.45)) if m.max_order >= 2 else 0
            n_triples_budget = max(0, n_epi_budget - n_pairs_budget) if m.max_order >= 3 else 0

            # 2A. Causal Manifold Prior proposals (75%) with guaranteed fresh k=1 supply
            n_k1_extra = max(8, int(round(plan_total * order_probs.get(1, 0.025) * 2.5)))
            p_prior_main = m.sample_prior_params(
                max(1, n_prior_budget - n_k1_extra), self.rng, order_probs=order_probs,
                balanced_context=True, ctx_probs_override=ctx_probs,
            )
            p_k1 = m.sample_prior_params(
                n_k1_extra, self.rng, order_probs={1: 1.0},
                balanced_context=True, ctx_probs_override=ctx_probs,
            )
            p_prior = np.vstack((p_prior_main, p_k1))
            self.rng.shuffle(p_prior)

            # 2B1. Prevalence-calibrated 0-ODE k=2 pair proposals (part of 25% epistasis budget)
            p_pairs = self._propose_epistasis_pairs(n_pairs_budget, ctx_probs, labeled_pair_counts)

            c_pr, s_pr, u_pr = self._dedup_params(p_prior, domain, local_seen, tag='compass_prior')
            c_pa, s_pa, u_pa = self._dedup_params(p_pairs, domain, local_seen, tag='compass_epi_pair')
            n_prior_cands = len(c_pr)
            n_pair_cands = len(c_pa)

            cands_ab = c_pr + c_pa
            sigs_ab = s_pr + s_pa
            tags_ab = ['prior'] * len(c_pr) + ['epi_pair'] * len(c_pa)
            u_ab = np.vstack([u for u in (u_pr, u_pa) if len(u) > 0]) if cands_ab else np.empty((0, 0), dtype=np.float64)
            p_ab = domain.decode(u_ab) if len(u_ab) > 0 else np.empty((0, m.param_dim), dtype=np.float64)

            if len(p_ab) > 0:
                unit_ab, topos_ab, _, _, _ = m.decompose_matrix(p_ab)
                ctx_ab = [self._ctx_key_from_row(p_ab[i]) for i in range(len(p_ab))]
                view_ab = self._prepare_pool_view(p_ab, domain)
                lat_ab, sum_ab, act_ab, epi_ab = forward_blackbox_signals(
                    predictor, view_ab, cand_topos=topos_ab, cand_ctx_keys=ctx_ab,
                    wt_preds=wt_preds, delta_preds=delta_preds, sketch_dim=sketch_dim,
                )
            else:
                unit_ab = np.empty((0, len(m.units)), dtype=np.float64)
                topos_ab, ctx_ab = [], []
                lat_ab = np.empty((0, sketch_dim), dtype=np.float32)
                sum_ab = np.empty((0, labeled_summary.shape[1]), dtype=np.float32)
                act_ab = np.empty(0, dtype=np.float64)
                epi_ab = np.empty(0, dtype=np.float64)

            # 2B2. Mine 0-ODE 3-edge C3 triangles directly from already-scored k=2 pairs (ZERO extra scans!)
            rem_cap = max(0, pool_target - len(cands_ab))
            n_tri_req = min(n_triples_budget, rem_cap)
            p_tri, mean_c3 = self._propose_triangle_cliques(
                n_tri_req, topos_ab, ctx_ab, epi_ab, act_ab, labeled_topo_counts,
            )
            c_tr, s_tr, u_tr = self._dedup_params(p_tri, domain, local_seen, tag='compass_epi_triple')
            n_triple_cands = len(c_tr)

            if len(c_tr) > 0:
                p_tr = domain.decode(u_tr)
                unit_tr, topos_tr, _, _, _ = m.decompose_matrix(p_tr)
                ctx_tr = [self._ctx_key_from_row(p_tr[i]) for i in range(len(p_tr))]
                view_tr = self._prepare_pool_view(p_tr, domain)
                lat_tr, sum_tr, act_tr, epi_tr = forward_blackbox_signals(
                    predictor, view_tr, cand_topos=topos_tr, cand_ctx_keys=ctx_tr,
                    wt_preds=wt_preds, delta_preds=delta_preds, sketch_dim=sketch_dim,
                )
                all_cands = cands_ab + c_tr
                all_sigs = sigs_ab + s_tr
                all_tags = tags_ab + ['epi_triple'] * len(c_tr)
                all_p = np.vstack((p_ab, p_tr)) if len(p_ab) else p_tr
                all_unit = np.vstack((unit_ab, unit_tr)) if len(unit_ab) else unit_tr
                all_topos = topos_ab + topos_tr
                all_ctx = ctx_ab + ctx_tr
                all_lat = np.vstack((lat_ab, lat_tr)) if len(lat_ab) else lat_tr
                all_sum = np.vstack((sum_ab, sum_tr)) if len(sum_ab) else sum_tr
                all_act = np.concatenate((act_ab, act_tr)) if len(act_ab) else act_tr
                all_epi = np.concatenate((epi_ab, epi_tr)) if len(epi_ab) else epi_tr
            else:
                all_cands, all_sigs, all_tags = cands_ab, sigs_ab, tags_ab
                all_p, all_unit, all_topos, all_ctx = p_ab, unit_ab, topos_ab, ctx_ab
                all_lat, all_sum, all_act, all_epi = lat_ab, sum_ab, act_ab, epi_ab

            if len(all_cands) < plan_total:
                need = plan_total - len(all_cands) + 16
                ec, es, eu = domain.sample_prior_candidates(need, rng=self.rng, tag='compass_refill')
                keep = [i for i, si in enumerate(es) if si not in local_seen]
                if keep:
                    ep = domain.decode(eu[keep])
                    e_u, e_t, _, _, _ = m.decompose_matrix(ep)
                    e_c = [self._ctx_key_from_row(ep[i]) for i in range(len(ep))]
                    e_lat, e_sum, e_act, e_epi = forward_blackbox_signals(
                        predictor, self._prepare_pool_view(ep, domain),
                        cand_topos=e_t, cand_ctx_keys=e_c,
                        wt_preds=wt_preds, delta_preds=delta_preds, sketch_dim=sketch_dim,
                    )
                    for i in keep:
                        local_seen.add(es[i])
                        all_cands.append(ec[i])
                        all_sigs.append(es[i])
                        all_tags.append('prior')
                    all_p = np.vstack((all_p, ep)) if len(all_p) else ep
                    all_unit = np.vstack((all_unit, e_u)) if len(all_unit) else e_u
                    all_topos = all_topos + e_t
                    all_ctx = all_ctx + e_c
                    all_lat = np.vstack((all_lat, e_lat)) if len(all_lat) else e_lat
                    all_sum = np.vstack((all_sum, e_sum)) if len(all_sum) else e_sum
                    all_act = np.concatenate((all_act, e_act)) if len(all_act) else e_act
                    all_epi = np.concatenate((all_epi, e_epi)) if len(all_epi) else e_epi

            all_orders = np.asarray([len(t) for t in all_topos], dtype=int)
            strata_keys = [(int(all_orders[i]), all_ctx[i]) for i in range(len(all_cands))]
            strata_weights = self._strata_weights(strata_keys, order_probs, ctx_probs)
        else:
            p_dense = self._propose_dense_pool(inputs, labeled_info, domain, pool_target)
            all_cands, all_sigs, u_dense = self._dedup_params(p_dense, domain, local_seen, tag='compass_dense')
            if len(all_cands) < plan_total:
                ec, es, eu = domain.sample_prior_candidates(plan_total - len(all_cands) + 16, rng=self.rng, tag='compass_dense')
                keep = [i for i, si in enumerate(es) if si not in local_seen]
                if keep:
                    for i in keep:
                        local_seen.add(es[i])
                        all_cands.append(ec[i])
                        all_sigs.append(es[i])
                    u_dense = np.vstack((u_dense, eu[keep])) if len(u_dense) else eu[keep]
            all_tags = ['dense'] * len(all_cands)
            n_prior_cands = len(all_cands)
            all_p = domain.decode(u_dense) if len(u_dense) else np.empty((0, m.param_dim), dtype=np.float64)
            all_unit = None
            all_orders = None
            all_ctx = None
            strata_keys = None
            strata_weights = None
            all_lat, all_sum, all_act, all_epi = forward_blackbox_signals(
                predictor, self._prepare_pool_view(all_p, domain), sketch_dim=sketch_dim,
            )

        # 3. Unified pure black-box risk score: equal geometric fusion Ridge x E_epi x Activity
        n_pool = len(all_cands)
        all_param = self._active_params(all_p)
        ridge_raw, ridge_r2 = fit_and_predict_ridge_risk(
            labeled_info['latent'], labeled_info['summary'], labeled_info['severity'],
            all_lat, all_sum,
        )
        r_ridge = _stratified_median_norm(ridge_raw, all_orders, all_ctx, lo=0.33, hi=3.0)
        r_epi = (
            _stratified_median_norm(all_epi, all_orders, all_ctx, lo=0.33, hi=3.0, skip_orders=(0, 1))
            if is_sparse else np.ones(n_pool, dtype=np.float64)
        )
        r_act = _stratified_median_norm(all_act, all_orders, all_ctx, lo=0.33, hi=3.0)
        unified_risk = r_ridge * r_epi * r_act

        # 4. Clean 2-Way Selection inside the SAME unified 8,500 pool:
        #    - Half 1 (50%): Unweighted Coverage Backbone (25% pure prior + 25% unweighted Dual-Space FL)
        #    - Half 2 (50%): Conditioned Black-Box Targeted FL (Ridge x E_epi x Activity) on remaining pool
        target_total = min(plan_total, n_pool)
        n_back = min(target_total, int(round(target_total * float(cfg.backbone_fraction))))
        n_back_prior = min(n_back, n_prior_cands, n_back // 2)
        n_back_spread = max(0, n_back - n_back_prior)
        n_targeted = max(0, target_total - n_back_prior - n_back_spread)

        used = np.zeros(n_pool, dtype=bool)

        # 4A. Backbone Part 1 (25%): Exact prevalence-faithful causal manifold prior draws (stratified quota)
        prior_pool_idx = np.arange(n_prior_cands, dtype=np.int64)
        back_prior_idx = np.empty(0, dtype=np.int64)
        if n_back_prior > 0 and len(prior_pool_idx) > 0:
            if strata_keys is not None and strata_weights:
                # Stratified prefix draw preserving exact target order/context ratios with zero risk bias
                from .selection import _allocate_strata_quotas
                pr_buckets = {}
                for gi in prior_pool_idx:
                    pr_buckets.setdefault(strata_keys[int(gi)], []).append(int(gi))
                pr_quotas = _allocate_strata_quotas({k: len(v) for k, v in pr_buckets.items()}, strata_weights, n_back_prior)
                pr_lists = [(k, pr_buckets[k][:pr_quotas[k]]) for k in sorted(pr_quotas) if pr_quotas[k] > 0]
                back_prior_idx = np.asarray(_interleave_lists(pr_lists), dtype=np.int64)
            else:
                back_prior_idx = prior_pool_idx[:n_back_prior]
            used[back_prior_idx] = True

        # Condition labeled set L_1 = L U BackbonePrior
        def _append_cond(base_s, base_u, base_p, idxs):
            if len(idxs) == 0:
                return base_s, base_u, base_p
            ns = np.vstack((base_s, all_sum[idxs])) if len(base_s) else all_sum[idxs]
            np_ = np.vstack((base_p, all_param[idxs])) if len(base_p) else all_param[idxs]
            nu = (
                np.vstack((base_u, all_unit[idxs]))
                if (base_u is not None and all_unit is not None) else None
            )
            return ns, nu, np_

        cond_sum, cond_unit, cond_param = _append_cond(labeled_summary, labeled_unit_mat, labeled_param_mat, back_prior_idx)

        # 4B. Backbone Part 2 (25%): Unweighted Dual-Space Stratified FL over remaining prior candidates
        back_spread_idx = np.empty(0, dtype=np.int64)
        rem_prior_idx = prior_pool_idx[~used[prior_pool_idx]]
        if n_back_spread > 0 and len(rem_prior_idx) > 0:
            loc_sp = stratified_trajectory_diverse_select(
                all_sum[rem_prior_idx], min(n_back_spread, len(rem_prior_idx)),
                strata_keys=([strata_keys[int(i)] for i in rem_prior_idx] if strata_keys is not None else None),
                strata_weights=strata_weights,
                labeled_summary=cond_sum,
                cand_unit_mat=(all_unit[rem_prior_idx] if all_unit is not None else None),
                labeled_unit_mat=cond_unit,
                cand_param_mat=all_param[rem_prior_idx],
                labeled_param_mat=cond_param,
                risk_weights=None,
                pca_dim=int(cfg.pca_dim),
                topo_weight=float(cfg.topo_weight),
                param_weight=float(cfg.param_weight),
                bandwidth_quantile=float(cfg.bandwidth_quantile),
                device=self.device,
            )
            back_spread_idx = rem_prior_idx[loc_sp]
            used[back_spread_idx] = True
            cond_sum, cond_unit, cond_param = _append_cond(cond_sum, cond_unit, cond_param, back_spread_idx)

        # 4C. Targeted Half (50%): Conditioned Black-Box Risk-Weighted Dual-Space FL over all remaining candidates
        rem_all_idx = np.flatnonzero(~used)
        n_need_targeted = min(len(rem_all_idx), target_total - len(back_prior_idx) - len(back_spread_idx))
        targeted_idx = np.empty(0, dtype=np.int64)
        if n_need_targeted > 0:
            loc_tg = stratified_trajectory_diverse_select(
                all_sum[rem_all_idx], n_need_targeted,
                strata_keys=([strata_keys[int(i)] for i in rem_all_idx] if strata_keys is not None else None),
                strata_weights=strata_weights,
                labeled_summary=cond_sum,
                cand_unit_mat=(all_unit[rem_all_idx] if all_unit is not None else None),
                labeled_unit_mat=cond_unit,
                cand_param_mat=all_param[rem_all_idx],
                labeled_param_mat=cond_param,
                risk_weights=unified_risk[rem_all_idx],
                alpha=float(cfg.risk_alpha),
                pca_dim=int(cfg.pca_dim),
                topo_weight=float(cfg.topo_weight),
                param_weight=float(cfg.param_weight),
                bandwidth_quantile=float(cfg.bandwidth_quantile),
                device=self.device,
            )
            targeted_idx = rem_all_idx[loc_tg]

        # 5. Proportionally interleave Backbone (25% + 25%) and Targeted (50%) so [:budget] preserves exact 50/50 split
        list_bp = [(int(i), 'backbone_prior') for i in back_prior_idx]
        list_bs = [(int(i), 'backbone_spread') for i in back_spread_idx]
        list_tg = [(int(i), f'targeted_{all_tags[int(i)]}') for i in targeted_idx]
        interleaved = _interleave_lists([
            ('backbone_prior', list_bp),
            ('backbone_spread', list_bs),
            ('targeted', list_tg),
        ])

        self.planned = [(all_cands[gi], all_sigs[gi], role_tag) for gi, role_tag in interleaved]

        sel_prefix = [gi for gi, _ in interleaved[:min(budget, len(interleaved))]]
        tag_counts = Counter(role_tag for _, role_tag in interleaved[:min(budget, len(interleaved))])
        l0_vals = [int(is_perturbed(all_p[gi], m.wt).sum()) for gi in sel_prefix]
        unit_orders = [int(all_orders[gi]) for gi in sel_prefix] if all_orders is not None else []
        ctx_counts = Counter(str(all_ctx[gi]) for gi in sel_prefix) if all_ctx is not None else Counter()

        self.last_diagnostics = dict(
            version='compass_v9_blackbox_2way',
            cycle=int(self.cycles),
            manifold=m.summary(),
            candidate_pool_evaluated=int(n_pool),
            basis_forward_evals=int(basis_evals),
            total_forward_evals=int(n_pool + basis_evals),
            pool_breakdown=dict(prior=int(n_prior_cands), epi_pair=int(n_pair_cands), epi_triple=int(n_triple_cands)),
            planned_total=int(len(self.planned)),
            selected_prefix_tags=dict(tag_counts),
            planned_unit_orders=dict(sorted(Counter(unit_orders).items())) if unit_orders else {},
            planned_context_counts=dict(sorted(ctx_counts.items())) if ctx_counts else {},
            adaptive_context_probs=ctx_diag,
            mean_planned_l0=float(np.mean(l0_vals)) if l0_vals else 0.0,
            ridge_log_severity_r2=float(ridge_r2),
            triangle_clique_mean_score=round(float(mean_c3), 3),
            mean_selected_activity=round(float(np.mean(all_act[sel_prefix])), 4) if len(sel_prefix) else 0.0,
            mean_pool_activity=round(float(np.mean(all_act)), 4) if n_pool else 0.0,
            blackbox_ode_free=True,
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
