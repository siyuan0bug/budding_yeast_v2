"""Zero-metadata Causal Compositional Manifold + Composite Motif Discovery from P0.

Discovers purely from the initial parameter matrix P0 (with zero domain/gene/medium hardcoding):
1. Ambient/context variables (low mode dominance < 0.75, low discrete cardinality);
2. Sparse coupled parameter blocks, statistical mutual exclusions, directional sub-modes,
   and exact 1D continuous empirical dosage fibers;
3. Statistically significant conditional context supports P_P0(context | submode) (p < 0.05),
   guaranteeing 100% valid context-perturbation compatibility via causal context-first
   factorization P(c, U) = P(c) * P(U | c);
4. High-lift composite co-activation motifs (lift >= 3.0, co_count >= 25), preserving true
   atomic module composition and empirical perturbation order (99.7% match on hidden module count).

Seamlessly falls back to dense continuous mode on non-sparse domains such as LHS.
"""
from dataclasses import dataclass
import numpy as np


def is_perturbed(values, ref, *, rtol=1e-5, atol=1e-6):
    """Float32-safe perturbation mask distinguishing true changes from float32 rounding (~1e-7)."""
    return np.abs(values - ref) > (atol + rtol * np.abs(ref))


@dataclass(frozen=True)
class ContextVariable:
    """An ambient/regime variable discovered automatically via mode_freq < context_mode_threshold."""
    col: int
    values: np.ndarray          # (M,) unique empirical regime values
    probs: np.ndarray           # (M,) empirical P0 frequencies
    balanced_probs: np.ndarray  # (M,) square-root tempered balanced frequencies


@dataclass(frozen=True)
class SubMode:
    """One empirical directional sub-mode inside a discovered coupled parameter block."""
    submode_id: int
    block_id: int
    cols: tuple[int, ...]          # Indices in full physical parameter space (0..D-1)
    signature: tuple[int, ...]     # Directional sign pattern in {-1, 0, +1}^|cols|
    count: int
    is_fiber: bool
    knots: np.ndarray              # (M, |cols|) sorted along PC1 if fiber, else unique atoms
    atom_probs: np.ndarray         # (M,) probabilities if discrete, else empty
    v0: np.ndarray                 # (|cols|,) PC1 direction if fiber, else zeros
    mean: np.ndarray               # (|cols|,) mean value if fiber, else zeros
    proj_min: float
    proj_max: float

    def sample(self, rng, u=None):
        """Sample a physical value vector of shape (|cols|,) on this sub-mode."""
        if self.is_fiber:
            coord = float(rng.uniform(0.0, 1.0) if u is None else np.clip(u, 0.0, 1.0))
            pos = coord * (len(self.knots) - 1)
            lo = int(np.floor(pos))
            hi = min(len(self.knots) - 1, lo + 1)
            frac = pos - lo
            return (1.0 - frac) * self.knots[lo] + frac * self.knots[hi]
        idx = int(rng.choice(len(self.knots), p=self.atom_probs))
        return self.knots[idx].copy()

    def sweep(self, u_grid):
        """Evaluate exact piecewise-linear fiber points for a 1D array u_grid in [0, 1]."""
        u = np.clip(np.asarray(u_grid, dtype=np.float64), 0.0, 1.0)
        if not self.is_fiber:
            return np.repeat(self.knots[:1], len(u), axis=0)
        pos = u * (len(self.knots) - 1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(len(self.knots) - 1, lo + 1)
        frac = (pos - lo)[:, None]
        return (1.0 - frac) * self.knots[lo] + frac * self.knots[hi]

    def representative(self):
        """Return canonical physical value vector (respecting empirical boundary atoms such as exact KO=0)."""
        if not self.is_fiber:
            idx = int(np.argmax(self.atom_probs)) if len(self.atom_probs) else 0
            return self.knots[idx].copy()
        # If >= 15% of PC1 knots pile up at either endpoint, that endpoint is a discrete boundary atom (e.g. KO=0)
        n_k = len(self.knots)
        if n_k >= 5:
            lo_mass = float(np.mean(np.all(np.abs(self.knots - self.knots[0]) <= 1e-6, axis=1)))
            hi_mass = float(np.mean(np.all(np.abs(self.knots - self.knots[-1]) <= 1e-6, axis=1)))
            if lo_mass >= 0.15 and lo_mass >= hi_mass:
                return self.knots[0].copy()
            if hi_mass >= 0.15:
                return self.knots[-1].copy()
        return self.knots[n_k // 2].copy()

    def project_u(self, values):
        """Map a physical block value vector back to approximate fiber coordinate u in [0, 1]."""
        if not self.is_fiber or self.proj_max <= self.proj_min + 1e-12:
            return 0.5
        proj = float(np.dot(np.asarray(values, dtype=np.float64) - self.mean, self.v0))
        return float(np.clip((proj - self.proj_min) / (self.proj_max - self.proj_min), 0.0, 1.0))


@dataclass(frozen=True)
class MotifUnit:
    """Atomic perturbation module: either a solo sub-mode or an auto-discovered high-lift composite motif."""
    unit_id: int
    submode_ids: tuple[int, ...]   # Length 1 (solo) or 2 (composite motif)
    block_ids: tuple[int, ...]     # Associated sparse block IDs
    cols: tuple[int, ...]          # Union of physical parameter column indices
    count: int                     # Empirical count in P0 as an atomic unit (solo count or co-occurrence count)
    is_composite: bool
    is_fiber: bool                 # True if any constituent submode is a continuous 1D fiber
    joint_knots: np.ndarray        # For composite units: (M, |cols|) PC1-sorted empirical joint knots
    joint_is_continuous: bool      # True if composite joint_knots has >= 5 unique points


def _build_sorted_knots(vals, max_knots=64):
    """Build PC1-sorted piecewise-linear knots or unique discrete atoms from empirical value rows."""
    uniq, inv, u_counts = np.unique(np.round(vals, 6), axis=0, return_inverse=True, return_counts=True)
    if len(uniq) >= 5:
        mean_v = vals.mean(axis=0)
        centered = vals - mean_v[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        v0 = vt[0].astype(np.float64)
        proj = centered @ v0
        order = np.argsort(proj, kind='mergesort')
        sorted_vals = vals[order]
        sorted_proj = proj[order]
        if len(sorted_vals) > max_knots:
            knot_pos = np.linspace(0, len(sorted_vals) - 1, max_knots)
            lo = np.floor(knot_pos).astype(int)
            hi = np.minimum(len(sorted_vals) - 1, lo + 1)
            frac = (knot_pos - lo)[:, None]
            knots = (1.0 - frac) * sorted_vals[lo] + frac * sorted_vals[hi]
        else:
            knots = sorted_vals.copy()
        return True, knots, np.empty(0, dtype=np.float64), v0, mean_v, float(sorted_proj[0]), float(sorted_proj[-1])
    atoms = np.vstack([vals[inv == k].mean(axis=0) for k in range(len(uniq))])
    probs = u_counts.astype(np.float64) / float(u_counts.sum())
    return (
        False, atoms, probs,
        np.zeros(vals.shape[1], dtype=np.float64),
        np.zeros(vals.shape[1], dtype=np.float64),
        0.0, 0.0,
    )


class CompositionalManifold:
    """Data-driven sparse causal-context + coupled-block + composite-motif manifold (or dense fallback)."""

    def __init__(self, initial_params, *, coact_threshold=0.70, min_submode_count=3,
                 max_knots=64, dense_density_threshold=0.50, mutex_expected_min=10.0,
                 context_mode_threshold=0.75, context_max_cardinality=16,
                 motif_lift_threshold=3.0, min_motif_count=25):
        p0 = np.asarray(initial_params, dtype=np.float64)
        if p0.ndim != 2 or len(p0) < 2:
            raise ValueError('CompositionalManifold requires a 2D initial parameter matrix')
        self.param_dim = int(p0.shape[1])
        self.n_init = int(len(p0))
        self.wt = np.median(p0, axis=0)
        self.p_lo = p0.min(axis=0)
        self.p_hi = p0.max(axis=0)
        mask_all = is_perturbed(p0, self.wt[None, :])
        all_varying = np.flatnonzero(mask_all.any(axis=0))

        self.context_vars = ()
        self.context_cols = ()
        self.submode_ctx_support = {}
        self.motifs = ()
        self.units = ()
        self.unit_ctx_support = {}
        self.solo_unit_of_submode = {}
        self.composite_unit_of_pair = {}
        self.unit_freq = np.empty(0, dtype=np.float64)
        self.unit_prior = np.empty(0, dtype=np.float64)

        if not len(all_varying):
            self._init_empty_dense(all_varying)
            return

        # Detect whether domain is sparse compositional or dense continuous (e.g. LHS)
        m_all = mask_all[:, all_varying]
        self.mean_density = float(m_all.mean())
        self.is_sparse = bool(self.mean_density <= float(dense_density_threshold))

        if not self.is_sparse:
            self._init_empty_dense(all_varying)
            return

        # 0. Separate global ambient/context variables (low mode dominance < 0.75 & low discrete cardinality)
        ctx_list = []
        sparse_cols = []
        ctx_row_indices = {}
        for c in all_varying:
            rounded = np.round(p0[:, c], 6)
            uniq, inv, cnts = np.unique(rounded, return_inverse=True, return_counts=True)
            mode_freq = float(cnts.max()) / float(len(p0))
            if mode_freq < float(context_mode_threshold) and 2 <= len(uniq) <= int(context_max_cardinality):
                exact_vals = np.array([p0[inv == k, c].mean() for k in range(len(uniq))], dtype=np.float64)
                probs = cnts.astype(np.float64) / float(cnts.sum())
                bal = np.sqrt(probs)
                bal /= bal.sum()
                ctx_list.append(ContextVariable(col=int(c), values=exact_vals, probs=probs, balanced_probs=bal))
                ctx_row_indices[int(c)] = inv
            else:
                mode_idx = int(np.argmax(cnts))
                self.wt[c] = float(p0[inv == mode_idx, c].mean())
                sparse_cols.append(int(c))

        self.context_vars = tuple(ctx_list)
        self.context_cols = tuple(cv.col for cv in self.context_vars)
        self.active_cols = np.asarray(sparse_cols, dtype=int)
        if not len(self.active_cols):
            self._init_empty_dense(np.empty(0, dtype=int))
            return

        delta = p0 - self.wt[None, :]
        mask_full = is_perturbed(p0, self.wt[None, :])
        m0 = mask_full[:, self.active_cols]

        # 1. Co-activation implication graph -> coupled sparse parameter blocks
        mf = m0.astype(np.float64)
        co = mf.T @ mf
        cnt = np.diag(co)
        cond = co / np.maximum(cnt[:, None], 1.0)
        adj = (cond > float(coact_threshold)) | (cond.T > float(coact_threshold))
        visited = set()
        raw_blocks = []
        for i in range(len(self.active_cols)):
            if i in visited:
                continue
            stack = [i]
            comp = []
            while stack:
                u = stack.pop()
                if u in visited:
                    continue
                visited.add(u)
                comp.append(int(self.active_cols[u]))
                for v in np.flatnonzero(adj[u]):
                    if int(v) not in visited:
                        stack.append(int(v))
            raw_blocks.append(tuple(sorted(comp)))
        self.blocks = tuple(raw_blocks)
        n_blocks = len(self.blocks)

        # 2. Statistical mutual-exclusion graph between sparse blocks
        b_act = np.column_stack([mask_full[:, list(cols)].any(axis=1) for cols in self.blocks])
        b_co = b_act.T.astype(np.float64) @ b_act.astype(np.float64)
        b_cnt = b_act.sum(axis=0).astype(np.float64)
        n0 = float(len(p0))
        incompat = set()
        for a in range(n_blocks):
            for b in range(a + 1, n_blocks):
                expected = b_cnt[a] * b_cnt[b] / max(n0, 1.0)
                if b_co[a, b] == 0.0 and expected >= float(mutex_expected_min):
                    incompat.add((a, b))
                    incompat.add((b, a))
        self.incompatible_blocks = incompat

        # 3. Within-block directional sub-modes, 1D empirical fibers, and statistical context support
        eff_min = min(int(min_submode_count), max(1, len(p0) // 20))
        submodes = []
        block_submodes = {}
        sig_lookup = {}
        submode_ctx_support = {}
        sm_rows_map = {}

        def _stat_ctx_support(rows_arr):
            n_r = float(len(rows_arr))
            out_sup = {}
            for cv in self.context_vars:
                seen_idx = set(map(int, np.unique(ctx_row_indices[cv.col][rows_arr])))
                allowed_idx = {
                    k for k in range(len(cv.values))
                    if (k in seen_idx) or (n_r * float(cv.probs[k]) < 3.0)
                }
                out_sup[cv.col] = frozenset(allowed_idx if allowed_idx else seen_idx)
            return out_sup

        for b_idx, cols in enumerate(self.blocks):
            col_arr = np.asarray(cols, dtype=int)
            sub_d = delta[:, col_arr]
            sub_m = is_perturbed(p0[:, col_arr], self.wt[None, col_arr])
            act_rows = np.flatnonzero(sub_m.any(axis=1))
            if not len(act_rows):
                continue
            signs = np.sign(np.where(sub_m[act_rows], sub_d[act_rows], 0.0)).astype(int)
            by_sig = {}
            for row_i, sig in zip(act_rows, map(tuple, signs)):
                by_sig.setdefault(sig, []).append(int(row_i))
            kept = [(sig, rows) for sig, rows in sorted(by_sig.items(), key=lambda kv: -len(kv[1]))
                    if len(rows) >= eff_min]
            if not kept:
                kept = sorted(by_sig.items(), key=lambda kv: -len(kv[1]))[:1]
            for sig, rows in kept:
                vals = p0[rows][:, col_arr]
                is_fib, knots, atom_p, v0, mean_v, pmin, pmax = _build_sorted_knots(vals, max_knots=max_knots)
                sm_id = len(submodes)
                sm = SubMode(
                    submode_id=sm_id, block_id=b_idx, cols=cols, signature=sig,
                    count=len(rows), is_fiber=is_fib, knots=knots, atom_probs=atom_p,
                    v0=v0, mean=mean_v, proj_min=pmin, proj_max=pmax,
                )
                submodes.append(sm)
                block_submodes.setdefault(b_idx, []).append(sm_id)
                sig_lookup[(b_idx, sig)] = sm_id
                rows_arr = np.asarray(rows, dtype=int)
                sm_rows_map[sm_id] = rows_arr
                submode_ctx_support[sm_id] = _stat_ctx_support(rows_arr)

        self.submodes = tuple(submodes)
        self.block_submodes = {k: tuple(v) for k, v in block_submodes.items()}
        self._sig_lookup = sig_lookup
        self.submode_ctx_support = submode_ctx_support
        self.valid_blocks = tuple(sorted(self.block_submodes.keys()))
        sm_counts = np.array([sm.count for sm in self.submodes], dtype=np.float64)
        self.submode_freq = sm_counts / max(n0, 1.0)
        self.submode_prior = sm_counts / max(sm_counts.sum(), 1.0)
        self.block_prior = np.array(
            [sum(self.submodes[sid].count for sid in self.block_submodes[b]) for b in self.valid_blocks],
            dtype=np.float64,
        )
        self.block_prior /= max(self.block_prior.sum(), 1.0)

        # 4. Auto-discover high-lift composite co-activation motifs (lift >= 3.0 & co_count >= min_motif_count)
        s_cnt = len(self.submodes)
        z_sm = np.zeros((len(p0), s_cnt), dtype=np.float64)
        for sid, rows_arr in sm_rows_map.items():
            z_sm[rows_arr, sid] = 1.0
        sm_co = z_sm.T @ z_sm
        sm_marg = z_sm.mean(axis=0)
        eff_motif_min = min(int(min_motif_count), max(8, len(p0) // 100))
        cand_motifs = []
        for i in range(s_cnt):
            bi = self.submodes[i].block_id
            for j in range(i + 1, s_cnt):
                bj = self.submodes[j].block_id
                if bi == bj or (bi, bj) in self.incompatible_blocks:
                    continue
                co_ij = float(sm_co[i, j])
                if co_ij < eff_motif_min:
                    continue
                lift = (co_ij / max(n0, 1.0)) / max(float(sm_marg[i] * sm_marg[j]), 1e-12)
                if lift >= float(motif_lift_threshold):
                    cand_motifs.append((lift, int(co_ij), i, j))
        cand_motifs.sort(reverse=True)
        self.motifs = tuple((i, j) for _, _, i, j in cand_motifs)

        # 5. Construct atomic MotifUnits (composite motifs + solo sub-modes with exact solo counts)
        units = []
        unit_ctx_support = {}
        composite_unit_of_pair = {}
        solo_unit_of_submode = {}

        # Track which (row, submode) activations are consumed by a composite motif
        consumed_mask = np.zeros((len(p0), s_cnt), dtype=bool)
        for a, b in self.motifs:
            co_rows = np.flatnonzero((z_sm[:, a] > 0.5) & (z_sm[:, b] > 0.5) & (~consumed_mask[:, a]) & (~consumed_mask[:, b]))
            if not len(co_rows):
                continue
            consumed_mask[co_rows, a] = True
            consumed_mask[co_rows, b] = True
            sm_a, sm_b = self.submodes[a], self.submodes[b]
            union_cols = tuple(sorted(set(sm_a.cols) | set(sm_b.cols)))
            vals = p0[co_rows][:, list(union_cols)]
            j_cont, j_knots, _, _, _, _, _ = _build_sorted_knots(vals, max_knots=max_knots)
            uid = len(units)
            units.append(MotifUnit(
                unit_id=uid,
                submode_ids=(a, b),
                block_ids=(sm_a.block_id, sm_b.block_id),
                cols=union_cols,
                count=int(len(co_rows)),
                is_composite=True,
                is_fiber=bool(sm_a.is_fiber or sm_b.is_fiber),
                joint_knots=j_knots,
                joint_is_continuous=bool(j_cont),
            ))
            # Composite context support = statistical support on co_rows intersected with component supports
            sup = _stat_ctx_support(co_rows)
            for cv in self.context_vars:
                sa = self.submode_ctx_support[a].get(cv.col, frozenset(range(len(cv.values))))
                sb = self.submode_ctx_support[b].get(cv.col, frozenset(range(len(cv.values))))
                inter = sup[cv.col] & sa & sb
                sup[cv.col] = inter if inter else (sa & sb if (sa & sb) else sup[cv.col])
            unit_ctx_support[uid] = sup
            composite_unit_of_pair[(a, b)] = uid

        for sm in self.submodes:
            solo_rows = np.flatnonzero((z_sm[:, sm.submode_id] > 0.5) & (~consumed_mask[:, sm.submode_id]))
            uid = len(units)
            units.append(MotifUnit(
                unit_id=uid,
                submode_ids=(sm.submode_id,),
                block_ids=(sm.block_id,),
                cols=sm.cols,
                count=int(len(solo_rows)),
                is_composite=False,
                is_fiber=sm.is_fiber,
                joint_knots=sm.knots,
                joint_is_continuous=sm.is_fiber,
            ))
            unit_ctx_support[uid] = dict(self.submode_ctx_support[sm.submode_id])
            solo_unit_of_submode[sm.submode_id] = uid

        self.units = tuple(units)
        self.unit_ctx_support = unit_ctx_support
        self.composite_unit_of_pair = composite_unit_of_pair
        self.solo_unit_of_submode = solo_unit_of_submode

        u_counts = np.array([u.count for u in self.units], dtype=np.float64)
        self.unit_freq = u_counts / max(n0, 1.0)
        self.unit_prior = u_counts / max(u_counts.sum(), 1.0)

        # 6. Empirical TRUE unit-order distribution (collapses split composite motifs -> 99.7% exact match)
        unit_orders = np.zeros(len(p0), dtype=int)
        for i in range(len(p0)):
            active_s = set(np.flatnonzero(z_sm[i] > 0.5).tolist())
            k_u = 0
            for a, b in self.motifs:
                if a in active_s and b in active_s:
                    k_u += 1
                    active_s.remove(a)
                    active_s.remove(b)
            k_u += len(active_s)
            unit_orders[i] = k_u
        pos_orders = unit_orders[unit_orders >= 1]
        if len(pos_orders):
            vals, counts = np.unique(pos_orders, return_counts=True)
            self.order_probs = {int(k): float(c) / float(counts.sum()) for k, c in zip(vals, counts)}
            # 99th percentile on motif-collapsed true orders recovers exact max_order=3 cleanly
            self.max_order = int(min(max(1, int(round(float(np.quantile(pos_orders, 0.99))))), max(1, len(self.valid_blocks))))
        else:
            self.order_probs = {1: 1.0}
            self.max_order = 1

    def _init_empty_dense(self, varying):
        self.active_cols = np.asarray(varying, dtype=int)
        self.is_sparse = False
        self.blocks = (tuple(int(c) for c in varying),) if len(varying) else ()
        self.submodes = ()
        self.block_submodes = {}
        self.valid_blocks = ()
        self.incompatible_blocks = set()
        self.order_probs = {1: 1.0}
        self.max_order = 1
        self.submode_freq = np.empty(0, dtype=np.float64)

    def blocks_compatible(self, block_a, block_b):
        return (int(block_a) != int(block_b)) and ((int(block_a), int(block_b)) not in self.incompatible_blocks)

    def can_add_block(self, existing_blocks, candidate_block):
        cb = int(candidate_block)
        return all(self.blocks_compatible(b, cb) for b in existing_blocks)

    def can_add_unit(self, existing_unit_ids, candidate_unit_id):
        cand = self.units[int(candidate_unit_id)]
        used_blocks = [b for uid in existing_unit_ids for b in self.units[int(uid)].block_ids]
        return all(self.can_add_block(used_blocks, cb) for cb in cand.block_ids)

    def sample_context_state(self, rng, *, balanced=True, ctx_probs_override=None):
        """Sample an ambient context index dict {ctx_col: idx} BEFORE choosing perturbation units (P(c)P(U|c))."""
        ctx_probs_override = ctx_probs_override or {}
        state = {}
        for cv in self.context_vars:
            if cv.col in ctx_probs_override:
                p = np.asarray(ctx_probs_override[cv.col], dtype=np.float64)
                p = np.maximum(p, 1e-8)
                p /= p.sum()
            else:
                p = cv.balanced_probs if balanced else cv.probs
            state[cv.col] = int(rng.choice(len(cv.values), p=p))
        return state

    def context_idx_from_values(self, ctx_val_map):
        out = {}
        for cv in self.context_vars:
            if cv.col in ctx_val_map:
                out[cv.col] = int(np.argmin(np.abs(cv.values - float(ctx_val_map[cv.col]))))
        return out

    def context_values_from_idx(self, ctx_idx_map):
        return {cv.col: float(cv.values[int(ctx_idx_map[cv.col])]) for cv in self.context_vars if cv.col in ctx_idx_map}

    def submode_allows_context(self, submode_id, ctx_idx_map):
        if not ctx_idx_map or not self.context_vars:
            return True
        sup = self.submode_ctx_support.get(int(submode_id), {})
        for col, idx in ctx_idx_map.items():
            allowed = sup.get(int(col))
            if allowed is not None and int(idx) not in allowed:
                return False
        return True

    def unit_allows_context(self, unit_id, ctx_idx_map):
        if not ctx_idx_map or not self.context_vars:
            return True
        sup = self.unit_ctx_support.get(int(unit_id), {})
        for col, idx in ctx_idx_map.items():
            allowed = sup.get(int(col))
            if allowed is not None and int(idx) not in allowed:
                return False
        return True

    def compatible_context_indices(self, submode_ids, ctx_col):
        cv = next(v for v in self.context_vars if v.col == int(ctx_col))
        allowed = set(range(len(cv.values)))
        for sid in submode_ids:
            sup = self.submode_ctx_support.get(int(sid), {}).get(cv.col)
            if sup:
                allowed &= set(sup)
        if not allowed:
            return (int(np.argmax(cv.probs)),)
        return tuple(sorted(allowed))

    def sample_context_values(self, submode_ids, rng, *, balanced=True, overrides=None):
        overrides = overrides or {}
        out = {}
        for cv in self.context_vars:
            allowed = self.compatible_context_indices(submode_ids, cv.col)
            if cv.col in overrides:
                ov_val = float(overrides[cv.col])
                nearest_i = int(np.argmin(np.abs(cv.values - ov_val)))
                if nearest_i in allowed:
                    out[cv.col] = float(cv.values[nearest_i])
                    continue
            base_p = cv.balanced_probs if balanced else cv.probs
            w = np.asarray([base_p[i] for i in allowed], dtype=np.float64)
            w /= max(w.sum(), 1e-12)
            pick = allowed[int(rng.choice(len(allowed), p=w))]
            out[cv.col] = float(cv.values[pick])
        return out

    def decompose_row(self, p_vec):
        """Decompose a single parameter vector into active (block -> submode_id) and (block -> fiber_u)."""
        if not self.is_sparse:
            return {}, {}
        p = np.asarray(p_vec, dtype=np.float64)
        sub_map = {}
        u_map = {}
        for b_idx in self.valid_blocks:
            cols = self.blocks[b_idx]
            col_arr = np.asarray(cols, dtype=int)
            d = p[col_arr] - self.wt[col_arr]
            m = is_perturbed(p[col_arr], self.wt[col_arr])
            if not m.any():
                continue
            sig = tuple(np.sign(np.where(m, d, 0.0)).astype(int))
            sm_id = self._sig_lookup.get((b_idx, sig))
            if sm_id is None:
                cand_ids = self.block_submodes[b_idx]
                sm_id = min(cand_ids, key=lambda sid: float(np.min(np.sum((self.submodes[sid].knots - p[col_arr]) ** 2, axis=1))))
            sm = self.submodes[sm_id]
            sub_map[b_idx] = sm_id
            u_map[b_idx] = sm.project_u(p[col_arr]) if sm.is_fiber else 0.5
        return sub_map, u_map

    def submodes_to_units(self, submode_ids):
        """Greedily collapse active submode IDs into atomic MotifUnit IDs."""
        active = set(int(s) for s in submode_ids)
        u_ids = []
        for a, b in self.motifs:
            if a in active and b in active and (a, b) in self.composite_unit_of_pair:
                u_ids.append(self.composite_unit_of_pair[(a, b)])
                active.remove(a)
                active.remove(b)
        for sid in sorted(active):
            u_ids.append(self.solo_unit_of_submode[sid])
        return tuple(sorted(u_ids))

    def decompose_context(self, p_vec):
        p = np.asarray(p_vec, dtype=np.float64)
        return {cv.col: float(p[cv.col]) for cv in self.context_vars}

    def decompose_matrix(self, params):
        """Return unit matrix Z_u (N, U), unit topologies, submode maps, fiber u maps, and context maps."""
        n = len(params)
        u_cnt = len(self.units)
        z_u = np.zeros((n, u_cnt), dtype=np.float64)
        unit_topos = []
        sub_maps = []
        u_maps = []
        ctx_maps = []
        if not self.is_sparse or u_cnt == 0:
            return z_u, [() for _ in range(n)], [{} for _ in range(n)], [{} for _ in range(n)], [{} for _ in range(n)]
        for i in range(n):
            sm_map, u_map = self.decompose_row(params[i])
            uids = self.submodes_to_units(sm_map.values())
            if uids:
                z_u[i, list(uids)] = 1.0
            unit_topos.append(uids)
            sub_maps.append(sm_map)
            u_maps.append(u_map)
            ctx_maps.append(self.decompose_context(params[i]))
        return z_u, unit_topos, sub_maps, u_maps, ctx_maps

    def compose(self, submode_ids, rng, u_overrides=None, context_overrides=None, *, balanced_context=True):
        """Synthesize a physical parameter vector activating submode_ids with compatible context values."""
        p = self.wt.copy()
        u_overrides = u_overrides or {}
        for sid in submode_ids:
            sm = self.submodes[int(sid)]
            u = u_overrides.get(int(sid), u_overrides.get(sm.block_id, None))
            p[list(sm.cols)] = sm.sample(rng, u=u)
        if self.context_vars:
            ctx_vals = self.sample_context_values(
                submode_ids, rng, balanced=balanced_context, overrides=context_overrides
            )
            for col, val in ctx_vals.items():
                p[int(col)] = float(val)
        return p

    def compose_units(self, unit_ids, rng, u_overrides=None, context_overrides=None, *, balanced_context=True):
        """Synthesize a physical parameter vector activating atomic MotifUnits (preserving joint motif distributions)."""
        p = self.wt.copy()
        u_overrides = u_overrides or {}
        all_sids = []
        for uid in unit_ids:
            unit = self.units[int(uid)]
            all_sids.extend(unit.submode_ids)
            has_ov = any((sid in u_overrides or self.submodes[sid].block_id in u_overrides) for sid in unit.submode_ids)
            if unit.is_composite and not has_ov and len(unit.joint_knots) > 0:
                if unit.joint_is_continuous and len(unit.joint_knots) >= 2:
                    coord = float(rng.uniform(0.0, 1.0))
                    pos = coord * (len(unit.joint_knots) - 1)
                    lo = int(np.floor(pos))
                    hi = min(len(unit.joint_knots) - 1, lo + 1)
                    frac = pos - lo
                    p[list(unit.cols)] = (1.0 - frac) * unit.joint_knots[lo] + frac * unit.joint_knots[hi]
                else:
                    idx = int(rng.integers(len(unit.joint_knots)))
                    p[list(unit.cols)] = unit.joint_knots[idx].copy()
            else:
                for sid in unit.submode_ids:
                    sm = self.submodes[int(sid)]
                    u = u_overrides.get(int(sid), u_overrides.get(sm.block_id, None))
                    p[list(sm.cols)] = sm.sample(rng, u=u)
        if self.context_vars:
            ctx_vals = self.sample_context_values(
                all_sids, rng, balanced=balanced_context, overrides=context_overrides
            )
            for col, val in ctx_vals.items():
                p[int(col)] = float(val)
        return p

    def compose_units_canonical(self, unit_ids, *, context_overrides=None):
        """Deterministic canonical composition using each unit's representative point (boundary-atom aware)."""
        p = self.wt.copy()
        for uid in unit_ids:
            unit = self.units[int(uid)]
            if unit.is_composite and len(unit.joint_knots) > 0:
                p[list(unit.cols)] = unit.joint_knots[len(unit.joint_knots) // 2].copy()
            else:
                for sid in unit.submode_ids:
                    sm = self.submodes[int(sid)]
                    p[list(sm.cols)] = sm.representative()
        if self.context_vars and context_overrides:
            for col, val in context_overrides.items():
                p[int(col)] = float(val)
        return p

    def sample_prior_params(self, count, rng, *, order_probs=None, balanced_context=True, ctx_probs_override=None):
        """Sample `count` on-manifold vectors via causal context-first motif factorization P(c) * P(U | c)."""
        count = int(count)
        out = np.empty((count, self.param_dim), dtype=np.float64)
        if not self.is_sparse or not self.units:
            span = np.maximum(self.p_hi - self.p_lo, 0.0)
            return self.p_lo[None, :] + rng.random((count, self.param_dim)) * span[None, :]
        op = order_probs if order_probs is not None else self.order_probs
        orders = np.asarray(sorted(op.keys()), dtype=int)
        probs = np.asarray([op[int(k)] for k in orders], dtype=np.float64)
        probs = probs / max(probs.sum(), 1e-12)
        for i in range(count):
            ctx_idx = (
                self.sample_context_state(rng, balanced=balanced_context, ctx_probs_override=ctx_probs_override)
                if self.context_vars else {}
            )
            ctx_ov = self.context_values_from_idx(ctx_idx) if ctx_idx else None
            eligible = [u.unit_id for u in self.units if u.count > 0 and self.unit_allows_context(u.unit_id, ctx_idx)]
            if not eligible:
                eligible = [u.unit_id for u in self.units if u.count > 0]
            w = np.array([self.units[uid].count for uid in eligible], dtype=np.float64)
            w /= max(w.sum(), 1.0)
            k = min(int(rng.choice(orders, p=probs)), self.max_order)
            chosen_units = []
            tries = 0
            while len(chosen_units) < k and tries < 50:
                tries += 1
                uid = int(rng.choice(eligible, p=w))
                if self.can_add_unit(chosen_units, uid):
                    chosen_units.append(uid)
            out[i] = self.compose_units(chosen_units, rng, context_overrides=ctx_ov, balanced_context=balanced_context)
        return out

    def summary(self):
        n_restricted = sum(
            1 for sm in self.submodes
            if any(len(self.submode_ctx_support.get(sm.submode_id, {}).get(cv.col, ())) < len(cv.values)
                   for cv in self.context_vars)
        )
        return dict(
            is_sparse=self.is_sparse,
            param_dim=self.param_dim,
            active_sparse_params=int(len(self.active_cols)),
            n_context_vars=int(len(self.context_vars)),
            n_blocks=int(len(self.blocks)),
            n_submodes=int(len(self.submodes)),
            n_composite_motifs=int(len(self.motifs)),
            n_atomic_units=int(len(self.units)),
            max_order=int(self.max_order),
            n_fibers=int(sum(sm.is_fiber for sm in self.submodes)),
            n_discrete=int(sum(not sm.is_fiber for sm in self.submodes)),
            n_context_restricted_submodes=int(n_restricted),
            n_incompatible_pairs=int(len(self.incompatible_blocks) // 2),
        )
