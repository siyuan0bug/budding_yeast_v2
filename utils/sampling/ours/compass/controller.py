"""COMPASS v2 Track 2 controller: Compositional Manifold + Context Decoupling & Coverage-Balanced Synthesis."""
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
from .volume import conditioned_risk_volume_select


@dataclass(frozen=True)
class CompassConfig:
    """Hyperparameters for COMPASS v2 (zero domain/gene/medium hardcoding)."""
    anchor_fraction: float = 0.45          # lev_ll-style unit-sphere anchor quota protecting Easycases & all regimes
    candidate_multiplier: float = 3.2      # Zero-ODE candidate bank size ~= multiplier * budget
    recomb_share: float = 0.40             # Stream A: coverage-balanced badcase sparse block recombination
    order_explore_share: float = 0.30      # Stream B: balanced low-order & under-covered high-epistasis
    cliff_fiber_count: int = 240           # Stream C: 1D fiber sweeps per round for bifurcation bracketing
    cliff_sweep_points: int = 9            # Points per 1D continuous fiber sweep
    cliff_bracket_delta: float = 0.035     # Tight left/right straddle half-width around detected cliff
    physics_weight: float = 0.60           # Log-space weight on CP-PRE modulated physics residual
    risk_alpha: float = 0.50               # Gentle risk exponent balancing badcase focus & global coverage
    volume_lmbda: float = 1e-4             # Regularizer for 512-D unit-sphere covariance
    volume_step_size: int = 10             # Cholesky update batch size in risk-volume selection
    sketch_dim: int = 512                  # Projected penultimate feature dimension
    coact_threshold: float = 0.70          # Co-activation implication threshold for P0 block discovery
    context_mode_threshold: float = 0.75   # Columns with mode_freq < 0.75 auto-decoupled as ambient context vars
    max_order: int | None = None           # None -> auto 95th-percentile sparse block order from P0
    shrinkage_main: float = 10.0           # Empirical-Bayes shrinkage for sub-mode failure attribution
    shrinkage_pair: float = 5.0            # Empirical-Bayes shrinkage for pairwise epistasis attribution


class CompassController:
    """Pool-free Track 2 active query synthesizer on data-discovered compositional + context manifolds."""

    def __init__(self, initial_params, seed=42, config=None, device='cpu'):
        self.seed = int(seed)
        self.config = config if config is not None else CompassConfig()
        self.device = device
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 2026]))
        self.manifold = CompositionalManifold(
            initial_params,
            coact_threshold=self.config.coact_threshold,
            context_mode_threshold=self.config.context_mode_threshold,
        )
        self.cycles = 0
        self.planned = []             # List of (Candidate, signature, stream_tag)
        self.last_diagnostics = {}

    def _compute_attributions(self, z_mat, topologies, severity):
        """Coverage-balanced Empirical-Bayes sub-mode & pairwise epistasis attribution."""
        global_mean = float(np.mean(severity)) if len(severity) else 1.0
        n_rows = float(max(len(z_mat), 1))
        n_s = z_mat.sum(axis=0)  # (S,)
        sum_s = z_mat.T @ severity
        k1 = float(self.config.shrinkage_main)
        u_raw = (sum_s + k1 * global_mean) / (n_s + k1)

        # Anti-runaway inverse-coverage modulation: cools over-sampled blocks, warms under-sampled blocks
        cur_freq = (n_s + 1.0) / (n_rows + 1.0)
        p0_freq = np.maximum(self.manifold.submode_freq, 1e-4)
        cov_ratio = np.clip(cur_freq / p0_freq, 0.25, 4.0)
        u_main = u_raw / np.sqrt(cov_ratio)

        pair_n = z_mat.T @ z_mat  # (S, S)
        pair_sum = (z_mat * severity[:, None]).T @ z_mat
        k2 = float(self.config.shrinkage_pair)
        prior_pair = 0.5 * (u_raw[:, None] + u_raw[None, :])
        e_pair = (pair_sum + k2 * prior_pair) / (pair_n + k2)
        pair_cov = np.sqrt(np.sqrt(cov_ratio[:, None] * cov_ratio[None, :]))
        pair_score = e_pair / np.sqrt(1.0 + pair_n / 5.0) / pair_cov
        np.fill_diagonal(pair_score, 0.0)
        support_counts = Counter(topologies)
        return u_main, pair_score, cov_ratio, support_counts

    def _pick_compatible_submode(self, existing_blocks, submode_weights, ctx_idx=None):
        valid_ids = [
            sm.submode_id for sm in self.manifold.submodes
            if self.manifold.can_add_block(existing_blocks, sm.block_id)
            and self.manifold.submode_allows_context(sm.submode_id, ctx_idx)
        ]
        if not valid_ids:
            return None
        w = np.asarray([max(float(submode_weights[sid]), 1e-8) for sid in valid_ids], dtype=np.float64)
        w /= w.sum()
        return int(self.rng.choice(valid_ids, p=w))

    def _synthesize_sparse_streams(self, inputs, labeled_info, budget):
        """Generate Stream A (coverage-balanced badcase recomb), B (order/epistasis), C (cliff seeds), D (anchors)."""
        m = self.manifold
        cfg = self.config
        severity = labeled_info['severity']
        z_mat, topologies, sub_maps, u_maps, ctx_maps = m.decompose_matrix(inputs.params)
        u_main, pair_score, cov_ratio, support_counts = self._compute_attributions(z_mat, topologies, severity)

        guided_budget = max(1, int(round(budget * (1.0 - cfg.anchor_fraction))))
        total_guided_bank = max(int(round(guided_budget * cfg.candidate_multiplier)), guided_budget * 2)
        n_stream_a = max(32, int(round(total_guided_bank * cfg.recomb_share)))
        n_stream_b = max(32, int(round(total_guided_bank * cfg.order_explore_share)))
        n_anchor_bank = max(64, int(round(budget * cfg.anchor_fraction * 3.0)))

        max_k = min(
            int(m.max_order if cfg.max_order is None else cfg.max_order),
            len(m.valid_blocks),
        )
        # Milder parent power (1.2 instead of 1.5) prevents runaway concentration on a handful of points
        bad_prob = np.power(np.maximum(severity, 1e-4), 1.2)
        bad_prob /= bad_prob.sum()

        # --- Stream A: Context-Conditioned Badcase-Anchored Sparse Block Recombination ---
        stream_a_params = []
        stream_a_topos = []
        for _ in range(n_stream_a):
            parent_i = int(self.rng.choice(len(inputs.params), p=bad_prob))
            sm_map = dict(sub_maps[parent_i])
            u_map = dict(u_maps[parent_i])
            # 70%: preserve parent's exact context regime; 30%: counterfactual balanced context test
            if m.context_vars:
                if self.rng.random() < 0.70 and ctx_maps[parent_i]:
                    ctx_idx = m.context_idx_from_values(ctx_maps[parent_i])
                else:
                    ctx_idx = m.sample_context_state(self.rng, balanced=True)
                    # Drop any inherited submode incompatible with the counterfactual context
                    for b in [b for b, sid in sm_map.items() if not m.submode_allows_context(sid, ctx_idx)]:
                        sm_map.pop(b, None)
                        u_map.pop(b, None)
                ctx_ov = m.context_values_from_idx(ctx_idx)
            else:
                ctx_idx = None
                ctx_ov = None

            if not sm_map:
                sid = self._pick_compatible_submode((), u_main, ctx_idx=ctx_idx)
                if sid is not None:
                    sm_map = {m.submodes[sid].block_id: sid}
                    u_map = {}
            op = float(self.rng.random())
            cur_blocks = list(sm_map.keys())
            cur_sids = list(sm_map.values())
            if op < 0.25 and len(cur_blocks) < max_k:
                w_add = pair_score[cur_sids].mean(axis=0) if cur_sids else u_main
                new_sid = self._pick_compatible_submode(cur_blocks, w_add, ctx_idx=ctx_idx)
                if new_sid is not None:
                    b_new = m.submodes[new_sid].block_id
                    sm_map[b_new] = new_sid
                    u_map.pop(b_new, None)
            elif op < 0.55 and len(cur_blocks) >= 1:
                drop_b = cur_blocks[int(self.rng.integers(len(cur_blocks)))]
                sm_map.pop(drop_b, None)
                u_map.pop(drop_b, None)
                rem_blocks = list(sm_map.keys())
                rem_sids = list(sm_map.values())
                w_swap = pair_score[rem_sids].mean(axis=0) if rem_sids else u_main
                new_sid = self._pick_compatible_submode(rem_blocks, w_swap, ctx_idx=ctx_idx)
                if new_sid is not None:
                    sm_map[m.submodes[new_sid].block_id] = new_sid
            elif op < 0.80 and len(cur_blocks) >= 2:
                drop_b = cur_blocks[int(self.rng.integers(len(cur_blocks)))]
                sm_map.pop(drop_b, None)
                u_map.pop(drop_b, None)
            else:
                parent_j = int(self.rng.choice(len(inputs.params), p=bad_prob))
                sm_map_b = sub_maps[parent_j]
                u_map_b = u_maps[parent_j]
                merged_sm = {}
                merged_u = {}
                take_a = max(1, len(cur_blocks) // 2)
                if cur_blocks:
                    pick_a = self.rng.choice(cur_blocks, size=min(take_a, len(cur_blocks)), replace=False)
                    for b in pick_a:
                        merged_sm[int(b)] = sm_map[int(b)]
                        if int(b) in u_map:
                            merged_u[int(b)] = u_map[int(b)]
                b_keys = list(sm_map_b.keys())
                self.rng.shuffle(b_keys)
                for b in b_keys:
                    if len(merged_sm) >= max_k:
                        break
                    sid_b = sm_map_b[int(b)]
                    if m.can_add_block(merged_sm.keys(), int(b)) and m.submode_allows_context(sid_b, ctx_idx):
                        merged_sm[int(b)] = sid_b
                        if int(b) in u_map_b:
                            merged_u[int(b)] = u_map_b[int(b)]
                if merged_sm:
                    sm_map, u_map = merged_sm, merged_u

            while len(sm_map) > max_k:
                drop_b = list(sm_map.keys())[int(self.rng.integers(len(sm_map)))]
                sm_map.pop(drop_b, None)
                u_map.pop(drop_b, None)

            jitter_u = {}
            for b, sid in sm_map.items():
                if m.submodes[sid].is_fiber:
                    if b in u_map and self.rng.random() < 0.55:
                        jitter_u[sid] = float(np.clip(u_map[b] + self.rng.normal(0.0, 0.14), 0.01, 0.99))
                    else:
                        jitter_u[sid] = float(self.rng.uniform(0.01, 0.99))
            sids_sorted = tuple(sorted(sm_map.values()))
            if sids_sorted:
                p_vec = m.compose(sids_sorted, self.rng, u_overrides=jitter_u, context_overrides=ctx_ov, balanced_context=True)
                stream_a_params.append(p_vec)
                stream_a_topos.append((sids_sorted, jitter_u, m.decompose_context(p_vec)))

        # --- Stream B: Context-First Maximum-Entropy Order (k=1..max_k) & Epistasis Exploration ---
        order_candidates = list(range(1, max_k + 1))
        o_probs = np.full(len(order_candidates), 1.0 / len(order_candidates), dtype=np.float64)

        s_cnt = len(m.submodes)
        compat_pairs = []
        compat_weights = []
        for i in range(s_cnt):
            bi = m.submodes[i].block_id
            for j in range(i + 1, s_cnt):
                bj = m.submodes[j].block_id
                if m.blocks_compatible(bi, bj):
                    compat_pairs.append((i, j))
                    compat_weights.append(max(float(pair_score[i, j]), 1e-6))
        compat_weights = np.asarray(compat_weights, dtype=np.float64)
        pair_cache = {}

        def _pairs_for_ctx(ctx_idx):
            key = tuple(sorted(ctx_idx.items())) if ctx_idx else ()
            if key not in pair_cache:
                idxs = [
                    idx for idx, (si, sj) in enumerate(compat_pairs)
                    if m.submode_allows_context(si, ctx_idx) and m.submode_allows_context(sj, ctx_idx)
                ]
                if idxs:
                    w = compat_weights[idxs].copy()
                    w /= max(w.sum(), 1e-12)
                    pair_cache[key] = ([compat_pairs[idx] for idx in idxs], w)
                else:
                    pair_cache[key] = ([], np.empty(0, dtype=np.float64))
            return pair_cache[key]

        stream_b_params = []
        stream_b_topos = []
        for _ in range(n_stream_b):
            ctx_idx = m.sample_context_state(self.rng, balanced=True) if m.context_vars else None
            ctx_ov = m.context_values_from_idx(ctx_idx) if ctx_idx else None
            k = int(self.rng.choice(order_candidates, p=o_probs))
            chosen_sids = []
            chosen_blocks = []
            ctx_pairs, ctx_pw = _pairs_for_ctx(ctx_idx)
            if k == 1 or not len(ctx_pairs):
                sid = self._pick_compatible_submode((), u_main, ctx_idx=ctx_idx)
                if sid is not None:
                    chosen_sids.append(sid)
                    chosen_blocks.append(m.submodes[sid].block_id)
            else:
                p_idx = int(self.rng.choice(len(ctx_pairs), p=ctx_pw))
                i_sid, j_sid = ctx_pairs[p_idx]
                chosen_sids.extend((i_sid, j_sid))
                chosen_blocks.extend((m.submodes[i_sid].block_id, m.submodes[j_sid].block_id))
                while len(chosen_sids) < k:
                    w_next = pair_score[chosen_sids].mean(axis=0)
                    nxt = self._pick_compatible_submode(chosen_blocks, w_next, ctx_idx=ctx_idx)
                    if nxt is None:
                        break
                    chosen_sids.append(nxt)
                    chosen_blocks.append(m.submodes[nxt].block_id)
            if chosen_sids:
                sids_sorted = tuple(sorted(chosen_sids))
                u_draw = {sid: float(self.rng.uniform(0.01, 0.99)) for sid in sids_sorted if m.submodes[sid].is_fiber}
                p_vec = m.compose(sids_sorted, self.rng, u_overrides=u_draw, context_overrides=ctx_ov, balanced_context=True)
                stream_b_params.append(p_vec)
                stream_b_topos.append((sids_sorted, u_draw, m.decompose_context(p_vec)))

        # --- Stream D: Easycase & Global-Distribution Anchors (lev_ll-style unit-sphere pool) ---
        # Mix exact empirical P0 order prior (75%) + square-root tempered low-order prior (25%)
        # with balanced compatible context variables so ALL regimes (e.g. Glucose & Galactose) stay sharp.
        n_anc_emp = int(round(n_anchor_bank * 0.75))
        n_anc_temp = n_anchor_bank - n_anc_emp
        temp_op = {k: (p ** 0.5) for k, p in m.order_probs.items() if k <= max_k}
        if not temp_op:
            temp_op = m.order_probs
        anc_emp = m.sample_prior_params(n_anc_emp, self.rng, order_probs=m.order_probs, balanced_context=True)
        anc_temp = m.sample_prior_params(n_anc_temp, self.rng, order_probs=temp_op, balanced_context=True)
        anchor_params = np.vstack((anc_emp, anc_temp)) if n_anc_temp > 0 else anc_emp

        # --- Stream C Seeds: 0-ODE 1D Fiber Sweeping (preserving exact compatible context) ---
        fiber_seeds = []
        top_bad_idx = np.argsort(-severity, kind='stable')[:min(len(severity), cfg.cliff_fiber_count * 2)]
        for idx in top_bad_idx:
            sids = tuple(sorted(sub_maps[int(idx)].values()))
            fiber_sids = [sid for sid in sids if m.submodes[sid].is_fiber]
            if fiber_sids:
                fiber_seeds.append((sids, u_maps[int(idx)], ctx_maps[int(idx)], fiber_sids))
            if len(fiber_seeds) >= cfg.cliff_fiber_count // 2:
                break
        extra_pool = stream_a_topos + stream_b_topos
        self.rng.shuffle(extra_pool)
        seen_fiber_keys = {(sids, fs[0]) for sids, _, _, fs in fiber_seeds}
        for sids, u_ov, ctx_ov in extra_pool:
            fiber_sids = [sid for sid in sids if m.submodes[sid].is_fiber]
            if not fiber_sids:
                continue
            target_f = fiber_sids[int(self.rng.integers(len(fiber_sids)))]
            key = (sids, target_f)
            if key in seen_fiber_keys:
                continue
            seen_fiber_keys.add(key)
            u_by_block = {m.submodes[sid].block_id: val for sid, val in u_ov.items()}
            fiber_seeds.append((sids, u_by_block, ctx_ov, [target_f]))
            if len(fiber_seeds) >= cfg.cliff_fiber_count:
                break

        return (
            np.asarray(stream_a_params, dtype=np.float64) if stream_a_params else np.empty((0, m.param_dim)),
            np.asarray(stream_b_params, dtype=np.float64) if stream_b_params else np.empty((0, m.param_dim)),
            fiber_seeds,
            anchor_params,
            dict(
                submode_cov_ratio_min_max=[round(float(cov_ratio.min()), 2), round(float(cov_ratio.max()), 2)] if len(cov_ratio) else [],
                unique_labeled_topologies=int(len(support_counts)),
            ),
        )

    def _sweep_sparse_cliffs(self, fiber_seeds, predictor, domain):
        """0-ODE 1D fiber sweeping -> detect sharpest trajectory/jump bifurcation cliffs & emit straddling brackets."""
        if not fiber_seeds:
            return np.empty((0, self.manifold.param_dim), dtype=np.float64), np.empty(0, dtype=np.float64), {}
        m = self.manifold
        cfg = self.config
        k_pts = max(5, int(cfg.cliff_sweep_points))
        u_grid = np.linspace(0.04, 0.96, k_pts)

        sweep_params = []
        sweep_specs = []
        for sids, u_by_block, ctx_ov, fiber_sids in fiber_seeds:
            target_f = int(fiber_sids[0])
            base_u = {}
            for sid in sids:
                if sid == target_f:
                    continue
                if m.submodes[sid].is_fiber:
                    b = m.submodes[sid].block_id
                    base_u[sid] = float(u_by_block.get(b, self.rng.uniform(0.05, 0.95)))
            base_p = m.compose(sids, self.rng, u_overrides=base_u, context_overrides=ctx_ov, balanced_context=True)
            sm = m.submodes[target_f]
            fiber_vals = sm.sweep(u_grid)
            block_cols = list(sm.cols)
            for row_v in fiber_vals:
                p_pt = base_p.copy()
                p_pt[block_cols] = row_v
                sweep_params.append(p_pt)
            sweep_specs.append((base_p, target_f))

        sweep_arr = np.asarray(sweep_params, dtype=np.float64)
        init_list = [domain.backend.prepare_initial_conditions(
            {k: float(row[j]) for j, k in enumerate(domain.param_names)}
        )[1] for row in sweep_arr]
        sweep_view = PoolInputs(np.arange(len(sweep_arr)), sweep_arr.astype(np.float32), np.asarray(init_list, dtype=np.float32))

        norm_preds = []
        for _, pn in predictor.batches(sweep_view):
            norm_preds.append(pn.cpu())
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

        bracket_params = []
        bracket_boosts = []
        delta = float(cfg.cliff_bracket_delta)
        n_jump_cliffs = 0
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
            boost = max(0.0, min(2.0, (ratio - 1.0) + (0.8 if has_jump else 0.0)))
            for row_v in pts:
                p_pt = base_p.copy()
                p_pt[cols] = row_v
                bracket_params.append(p_pt)
                bracket_boosts.append(boost)

        return (
            np.asarray(bracket_params, dtype=np.float64) if bracket_params else np.empty((0, m.param_dim)),
            np.asarray(bracket_boosts, dtype=np.float64) if bracket_boosts else np.empty(0, dtype=np.float64),
            dict(
                fibers_swept=int(len(sweep_specs)),
                jump_cliffs_detected=int(n_jump_cliffs),
                bracket_candidates=int(len(bracket_params)),
            ),
        )

    def _synthesize_dense_streams(self, inputs, labeled_info, domain, budget):
        """Seamless fallback for dense continuous domains (e.g. LHS [0, 1]^141)."""
        cfg = self.config
        severity = labeled_info['severity']
        u_train = domain.encode(inputs.params, rng=self.rng)
        bad_prob = np.power(np.maximum(severity, 1e-4), 1.2)
        bad_prob /= bad_prob.sum()

        n_guided = max(64, int(round(budget * (1.0 - cfg.anchor_fraction) * cfg.candidate_multiplier)))
        n_anchor = max(64, int(round(budget * cfg.anchor_fraction * 3.0)))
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

        u_anchor = domain.sample_prior_u(n_anchor, rng=self.rng)
        return domain.decode(u_guided), domain.decode(u_anchor)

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
        """Plan an entire round of collision-free, context-consistent, risk-volume selected COMPASS v2 queries."""
        self.cycles += 1
        budget = int(budget)
        cfg = self.config
        sketch_dim = min(int(cfg.sketch_dim), 512)
        device = getattr(predictor, 'device', self.device)

        # 1. Score all currently labeled training samples (regime-symmetric severity)
        labeled_info = labeled_badcase_metrics(predictor, inputs, truth, sketch_dim=sketch_dim)
        labeled_latent = labeled_info['latent']

        # 2. Synthesize 0-ODE on-manifold candidate pools
        if self.manifold.is_sparse and len(self.manifold.submodes) > 0:
            p_a, p_b, fiber_seeds, p_anchor, attr_diag = self._synthesize_sparse_streams(inputs, labeled_info, budget)
            p_c, c_boost, cliff_diag = self._sweep_sparse_cliffs(fiber_seeds, predictor, domain)
            guided_streams = [
                ('recomb', p_a, np.zeros(len(p_a), dtype=np.float64)),
                ('order_epistasis', p_b, np.zeros(len(p_b), dtype=np.float64)),
                ('cliff_bracket', p_c, c_boost),
            ]
        else:
            p_guided, p_anchor = self._synthesize_dense_streams(inputs, labeled_info, domain, budget)
            guided_streams = [('dense_guided', p_guided, np.zeros(len(p_guided), dtype=np.float64))]
            attr_diag = {}
            cliff_diag = {}

        # 3. Filter strictly through ContinuousBuddingDomain anti-collision guard
        plan_total = int(np.ceil(budget * 1.15))
        n_anchor_pick = min(plan_total, max(1, int(round(plan_total * cfg.anchor_fraction))))
        n_guided_pick = plan_total - n_anchor_pick

        u_anchor_raw = domain.encode(p_anchor, rng=self.rng)
        anc_cands, anc_sigs, anc_u = domain.make_candidates(u_anchor_raw, tag='compass_anchor')
        local_seen = set(anc_sigs)
        if len(anc_cands) < n_anchor_pick:
            extra_c, extra_s, extra_u = domain.sample_prior_candidates(
                n_anchor_pick - len(anc_cands) + 16, rng=self.rng, tag='compass_anchor'
            )
            for ci, si, ui in zip(extra_c, extra_s, extra_u):
                if si not in local_seen:
                    local_seen.add(si)
                    anc_cands.append(ci)
                    anc_sigs.append(si)
                    anc_u = np.vstack((anc_u, ui[None, :])) if len(anc_u) else ui[None, :]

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

        # 4. Select Anchored Easycase & Global Coverage Quota via lev_ll-style L-Conditioned Unit-Sphere Leverage
        anc_p_mat = domain.decode(anc_u) if len(anc_u) else np.empty((0, self.manifold.param_dim))
        anc_view = self._prepare_pool_view(anc_p_mat, domain)
        anc_lat, _, _, _ = forward_latent_and_summary(predictor, anc_view, sketch_dim=sketch_dim, need_physical=False)
        anc_sel = conditioned_risk_volume_select(
            anc_lat, min(n_anchor_pick, len(anc_cands)),
            labeled_features=labeled_latent,
            risk_weights=None,
            lmbda=cfg.volume_lmbda,
            step_size=cfg.volume_step_size,
            device=device,
        )
        chosen_anchors = [(anc_cands[int(i)], anc_sigs[int(i)], 'anchor') for i in anc_sel]
        conditioned_latent = np.vstack((labeled_latent, anc_lat[anc_sel])) if len(anc_sel) else labeled_latent

        # 5. Select Guided Badcase & Bifurcation Quota via Gentle Risk-Weighted Volume (alpha=0.5)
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
            if self.manifold.is_sparse and len(self.manifold.submodes) > 0:
                _, g_topos, _, _, _ = self.manifold.decompose_matrix(g_p_mat)
                g_orders = np.array([max(1, len(t)) for t in g_topos], dtype=np.float64)
                anova_reuse = np.power(float(np.mean(g_orders)) / g_orders, 0.35)
            else:
                anova_reuse = np.ones(len(g_cands), dtype=np.float64)
            combined_risk = (
                np.power(np.maximum(r_phys_norm, 1e-3), w_p)
                * np.power(np.maximum(r_ridge_norm, 1e-3), 1.0 - w_p)
                * (1.0 + g_boost_arr)
                * anova_reuse
            )
            g_sel = conditioned_risk_volume_select(
                g_lat, min(n_guided_pick, len(g_cands)),
                labeled_features=conditioned_latent,
                risk_weights=combined_risk,
                alpha=cfg.risk_alpha,
                lmbda=cfg.volume_lmbda,
                step_size=cfg.volume_step_size,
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
        for cand, _, _ in combined[:budget]:
            vec = np.array([cand.overrides.get(k, self.manifold.wt[j]) for j, k in enumerate(domain.param_names)], dtype=np.float64)
            l0_vals.append(int(is_perturbed(vec, self.manifold.wt).sum()))
        self.last_diagnostics = dict(
            version='compass_v2',
            cycle=int(self.cycles),
            manifold=self.manifold.summary(),
            planned_total=int(len(combined)),
            anchor_planned=int(len(chosen_anchors)),
            guided_planned=int(len(chosen_guided)),
            guided_streams=dict(stream_counts),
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
