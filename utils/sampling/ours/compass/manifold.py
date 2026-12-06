"""Zero-metadata sparse compositional manifold + ambient context discovery from P0.

Discovers:
1. Global ambient/context variables (low mode dominance < 0.75, e.g. growth medium,
   temperature, boundary regime) independently of sparse perturbation blocks;
2. Coupled sparse perturbation blocks, statistical mutual exclusions, directional
   sub-modes, and exact 1D empirical dosage fibers directly from P0;
3. Per-submode empirical conditional context support P_P0(context | submode), so
   context-restricted perturbations (e.g. GAL-inducible promoters requiring Galactose)
   stay 100% biologically/physically valid with zero hardcoded domain rules.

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

    def project_u(self, values):
        """Map a physical block value vector back to approximate fiber coordinate u in [0, 1]."""
        if not self.is_fiber or self.proj_max <= self.proj_min + 1e-12:
            return 0.5
        proj = float(np.dot(np.asarray(values, dtype=np.float64) - self.mean, self.v0))
        return float(np.clip((proj - self.proj_min) / (self.proj_max - self.proj_min), 0.0, 1.0))


class CompositionalManifold:
    """Data-driven sparse coupled-block + ambient-context manifold (or dense continuous fallback)."""

    def __init__(self, initial_params, *, coact_threshold=0.70, min_submode_count=3,
                 max_knots=64, dense_density_threshold=0.50, mutex_expected_min=10.0,
                 context_mode_threshold=0.75, context_max_cardinality=16):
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

        if not len(all_varying):
            self.active_cols = np.empty(0, dtype=int)
            self.is_sparse = False
            self.blocks = ()
            self.submodes = ()
            self.block_submodes = {}
            self.valid_blocks = ()
            self.incompatible_blocks = set()
            self.order_probs = {1: 1.0}
            self.max_order = 1
            self.submode_freq = np.empty(0, dtype=np.float64)
            return

        # Detect whether domain is sparse compositional or dense continuous (e.g. LHS)
        m_all = mask_all[:, all_varying]
        self.mean_density = float(m_all.mean())
        self.is_sparse = bool(self.mean_density <= float(dense_density_threshold))

        if not self.is_sparse:
            self.active_cols = all_varying
            self.blocks = (tuple(int(c) for c in all_varying),)
            self.submodes = ()
            self.block_submodes = {}
            self.valid_blocks = ()
            self.incompatible_blocks = set()
            self.order_probs = {1: 1.0}
            self.max_order = 1
            self.submode_freq = np.empty(0, dtype=np.float64)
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
                # Set wt to exact empirical mode value for true sparse perturbation columns
                mode_idx = int(np.argmax(cnts))
                self.wt[c] = float(p0[inv == mode_idx, c].mean())
                sparse_cols.append(int(c))

        self.context_vars = tuple(ctx_list)
        self.context_cols = tuple(cv.col for cv in self.context_vars)
        self.active_cols = np.asarray(sparse_cols, dtype=int)
        if not len(self.active_cols):
            self.is_sparse = False
            self.blocks = ()
            self.submodes = ()
            self.block_submodes = {}
            self.valid_blocks = ()
            self.incompatible_blocks = set()
            self.order_probs = {1: 1.0}
            self.max_order = 1
            self.submode_freq = np.empty(0, dtype=np.float64)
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

        # Empirical sparse block-order distribution (for prior anchor sampling)
        orders = b_act.sum(axis=1).astype(int)
        pos_orders = orders[orders >= 1]
        if len(pos_orders):
            vals, counts = np.unique(pos_orders, return_counts=True)
            self.order_probs = {int(k): float(c) / float(counts.sum()) for k, c in zip(vals, counts)}
            self.max_order = int(min(max(1, int(round(float(np.quantile(pos_orders, 0.95))))), n_blocks))
        else:
            self.order_probs = {1: 1.0}
            self.max_order = 1

        # 3. Within-block directional sub-mode, 1D empirical fiber, and conditional context support
        eff_min = min(int(min_submode_count), max(1, len(p0) // 20))
        submodes = []
        block_submodes = {}
        sig_lookup = {}
        submode_ctx_support = {}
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
                uniq, inv, u_counts = np.unique(np.round(vals, 6), axis=0, return_inverse=True, return_counts=True)
                sm_id = len(submodes)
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
                    sm = SubMode(
                        submode_id=sm_id, block_id=b_idx, cols=cols, signature=sig,
                        count=len(rows), is_fiber=True, knots=knots,
                        atom_probs=np.empty(0, dtype=np.float64),
                        v0=v0, mean=mean_v,
                        proj_min=float(sorted_proj[0]), proj_max=float(sorted_proj[-1]),
                    )
                else:
                    atoms = np.vstack([vals[inv == k].mean(axis=0) for k in range(len(uniq))])
                    probs = u_counts.astype(np.float64) / float(u_counts.sum())
                    sm = SubMode(
                        submode_id=sm_id, block_id=b_idx, cols=cols, signature=sig,
                        count=len(rows), is_fiber=False, knots=atoms,
                        atom_probs=probs,
                        v0=np.zeros(len(cols), dtype=np.float64),
                        mean=np.zeros(len(cols), dtype=np.float64),
                        proj_min=0.0, proj_max=0.0,
                    )
                submodes.append(sm)
                block_submodes.setdefault(b_idx, []).append(sm_id)
                sig_lookup[(b_idx, sig)] = sm_id
                # Record statistically significant conditional context support for this submode:
                # exclude a context value k only when unseen AND expected_count >= 3.0 (p < 0.05).
                rows_arr = np.asarray(rows, dtype=int)
                n_sm = float(len(rows_arr))
                ctx_sup = {}
                for cv in self.context_vars:
                    seen_idx = set(map(int, np.unique(ctx_row_indices[cv.col][rows_arr])))
                    allowed_idx = {
                        k for k in range(len(cv.values))
                        if (k in seen_idx) or (n_sm * float(cv.probs[k]) < 3.0)
                    }
                    ctx_sup[cv.col] = frozenset(allowed_idx if allowed_idx else seen_idx)
                submode_ctx_support[sm_id] = ctx_sup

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

    def blocks_compatible(self, block_a, block_b):
        return (int(block_a) != int(block_b)) and ((int(block_a), int(block_b)) not in self.incompatible_blocks)

    def can_add_block(self, existing_blocks, candidate_block):
        cb = int(candidate_block)
        return all(self.blocks_compatible(b, cb) for b in existing_blocks)

    def sample_context_state(self, rng, *, balanced=True):
        """Sample an ambient context index dict {ctx_col: idx} BEFORE choosing sparse submodes (P(c)P(S|c))."""
        state = {}
        for cv in self.context_vars:
            p = cv.balanced_probs if balanced else cv.probs
            state[cv.col] = int(rng.choice(len(cv.values), p=p))
        return state

    def context_idx_from_values(self, ctx_val_map):
        """Map physical context value dict {col: val} to nearest discrete context index dict {col: idx}."""
        out = {}
        for cv in self.context_vars:
            if cv.col in ctx_val_map:
                out[cv.col] = int(np.argmin(np.abs(cv.values - float(ctx_val_map[cv.col]))))
        return out

    def context_values_from_idx(self, ctx_idx_map):
        """Map discrete context index dict {col: idx} back to physical context values {col: val}."""
        return {cv.col: float(cv.values[int(ctx_idx_map[cv.col])]) for cv in self.context_vars if cv.col in ctx_idx_map}

    def submode_allows_context(self, submode_id, ctx_idx_map):
        """Return True iff submode_id is empirically compatible with every context index in ctx_idx_map."""
        if not ctx_idx_map or not self.context_vars:
            return True
        sup = self.submode_ctx_support.get(int(submode_id), {})
        for col, idx in ctx_idx_map.items():
            allowed = sup.get(int(col))
            if allowed is not None and int(idx) not in allowed:
                return False
        return True

    def compatible_context_indices(self, submode_ids, ctx_col):
        """Intersection of empirically compatible context value indices for a set of active submodes."""
        cv = next(v for v in self.context_vars if v.col == int(ctx_col))
        allowed = set(range(len(cv.values)))
        for sid in submode_ids:
            sup = self.submode_ctx_support.get(int(sid), {}).get(cv.col)
            if sup:
                allowed &= set(sup)
        if not allowed:
            # Fallback to mode index if a novel combination has disjoint empirical context support
            return (int(np.argmax(cv.probs)),)
        return tuple(sorted(allowed))

    def sample_context_values(self, submode_ids, rng, *, balanced=True, overrides=None):
        """Sample compatible ambient context values conditioned on active submode_ids."""
        overrides = overrides or {}
        out = {}
        for cv in self.context_vars:
            allowed = self.compatible_context_indices(submode_ids, cv.col)
            if cv.col in overrides:
                # Preserve parent context if compatible with the new submode set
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
        """Decompose a single parameter vector into active (submode_id, fiber_u) pairs."""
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

    def decompose_context(self, p_vec):
        p = np.asarray(p_vec, dtype=np.float64)
        return {cv.col: float(p[cv.col]) for cv in self.context_vars}

    def decompose_matrix(self, params):
        """Return binary sub-mode matrix Z (N, S), topology keys, block maps, fiber u maps, and context maps."""
        n = len(params)
        s_cnt = len(self.submodes)
        z = np.zeros((n, s_cnt), dtype=np.float64)
        topologies = []
        sub_maps = []
        u_maps = []
        ctx_maps = []
        if not self.is_sparse or s_cnt == 0:
            return z, [() for _ in range(n)], [{} for _ in range(n)], [{} for _ in range(n)], [{} for _ in range(n)]
        for i in range(n):
            sm_map, u_map = self.decompose_row(params[i])
            sids = tuple(sorted(sm_map.values()))
            if sids:
                z[i, list(sids)] = 1.0
            topologies.append(sids)
            sub_maps.append(sm_map)
            u_maps.append(u_map)
            ctx_maps.append(self.decompose_context(params[i]))
        return z, topologies, sub_maps, u_maps, ctx_maps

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

    def sample_prior_params(self, count, rng, *, order_probs=None, balanced_context=True):
        """Sample `count` on-manifold parameter vectors via causal context-first factorization P(c) * P(S | c)."""
        count = int(count)
        out = np.empty((count, self.param_dim), dtype=np.float64)
        if not self.is_sparse or not self.valid_blocks:
            span = np.maximum(self.p_hi - self.p_lo, 0.0)
            return self.p_lo[None, :] + rng.random((count, self.param_dim)) * span[None, :]
        op = order_probs if order_probs is not None else self.order_probs
        orders = np.asarray(sorted(op.keys()), dtype=int)
        probs = np.asarray([op[int(k)] for k in orders], dtype=np.float64)
        probs = probs / max(probs.sum(), 1e-12)
        for i in range(count):
            # Sample ambient context FIRST so multi-block draws never suffer combinatorial context collapse
            ctx_idx = self.sample_context_state(rng, balanced=balanced_context) if self.context_vars else {}
            ctx_ov = self.context_values_from_idx(ctx_idx) if ctx_idx else None
            eligible_block_sids = {}
            for b in self.valid_blocks:
                cands = [s for s in self.block_submodes[b] if self.submode_allows_context(s, ctx_idx)]
                if cands:
                    eligible_block_sids[b] = cands
            avail_blocks = list(eligible_block_sids.keys())
            if not avail_blocks:
                avail_blocks = list(self.valid_blocks)
                eligible_block_sids = {b: list(self.block_submodes[b]) for b in avail_blocks}
            b_weights = np.array(
                [sum(self.submodes[s].count for s in eligible_block_sids[b]) for b in avail_blocks],
                dtype=np.float64,
            )
            b_weights /= max(b_weights.sum(), 1.0)
            k = min(int(rng.choice(orders, p=probs)), len(avail_blocks))
            chosen_blocks = []
            tries = 0
            while len(chosen_blocks) < k and tries < 40:
                tries += 1
                b = int(rng.choice(avail_blocks, p=b_weights))
                if self.can_add_block(chosen_blocks, b):
                    chosen_blocks.append(b)
            sids = []
            for b in chosen_blocks:
                cand_sids = eligible_block_sids[b]
                w = np.array([self.submodes[s].count for s in cand_sids], dtype=np.float64)
                w /= max(w.sum(), 1.0)
                sids.append(int(rng.choice(cand_sids, p=w)))
            out[i] = self.compose(sids, rng, context_overrides=ctx_ov, balanced_context=balanced_context)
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
            n_fibers=int(sum(sm.is_fiber for sm in self.submodes)),
            n_discrete=int(sum(not sm.is_fiber for sm in self.submodes)),
            n_context_restricted_submodes=int(n_restricted),
            n_incompatible_pairs=int(len(self.incompatible_blocks) // 2),
        )
