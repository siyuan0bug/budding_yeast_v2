"""Pool-free continuous parameter space adapter for Track 2 query synthesis.

- On 'lhs': maps unit quantiles (49 for LHS-51, 141 for legacy LHS) (with the two
  canonical coupled coordinates enforced) and exact legal LHS parameters via
  mixture_cdf / mixture_ppf.
- On 'mutation': maps active varying parameters (fitted strictly on the shared
  initial training cohort to prevent any pool/holdout leakage) to [0, 1]^d_active,
  keeping constant wild-type parameters fixed at their defaults and always deriving
  initial conditions canonically via prepare_initial_conditions().
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from budding_yeast_v2.data.systems.contracts import Candidate
from budding_yeast_v2.data.systems.budding.lhs import mixture_atoms, mixture_cdf, mixture_ppf
from budding_yeast_v2.data.systems.budding.offline_pool import source_hashes
from budding_yeast_v2.data.systems.budding.real_mutants import effective_inputs, proposal_visible_key
from budding_yeast_v2.data.systems.budding.specification import BuddingSystem, SPEC
from ..generation.domain import FrozenBuddingDomain

LHS_COUPLED_PAIRS = (('init_CDH1T', 'init_CDH1'), ('BUB2_active', 'init_BUB2'))


class ContinuousBuddingDomain:
    """Continuous pool-free parameter domain with canonical IC preparation and holdout guards."""

    def __init__(self, kind, seed, directory, *, initial_params, lhs_config=None,
                 forbidden=(), seen=(), next_index=0):
        if kind not in ('mutation', 'lhs'):
            raise ValueError('Unknown continuous proposal family')
        self.kind = kind
        self.seed = int(seed)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Delegate canonical source verification, LHS spec validation, and mutation prior draws.
        self.prior_domain = FrozenBuddingDomain(
            kind, self.seed, self.directory / 'prior', lhs_config=lhs_config,
            forbidden=forbidden, seen=seen, next_index=0,
        )
        self.sources = source_hashes()
        self.forbidden = set(forbidden)
        self.seen = set(seen)
        self.next_index = int(next_index)
        self.counts = Counter()
        self.backend = BuddingSystem()
        self.defaults = self.backend.defaults()
        self.pending_visible = {}
        self.param_names = list(SPEC.param_names)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 909]))

        init_p = np.asarray(initial_params, dtype=np.float64)
        if init_p.ndim != 2 or init_p.shape[1] != len(self.param_names):
            raise ValueError('Initial parameter matrix shape disagrees with BuddingSystem')

        if kind == 'lhs':
            self.lhs_spec = json.loads(Path(lhs_config).read_text())
            self._coupled = [(self.param_names.index(s), self.param_names.index(t)) for s, t in LHS_COUPLED_PAIRS]
            self.quantile_names = self.param_names
            if self.lhs_spec.get('version') == 'lhs_matched_51_v1':
                aliases = dict((dst, src) for src, dst in LHS_COUPLED_PAIRS)
                self.quantile_names = [k for k in self.lhs_spec['design_names'] if k not in aliases]
                self._coupled = []
            self.latent_dim = len(self.quantile_names)
            self.p_lo = None
            self.p_hi = None
            self.active = None
            self.span = None
        else:
            self.lhs_spec = None
            self._coupled = []
            self.p_lo = init_p.min(axis=0).copy()
            self.p_hi = init_p.max(axis=0).copy()
            self.active = np.flatnonzero(self.p_hi > self.p_lo)
            if not len(self.active):
                raise ValueError('Initial mutation parameters have zero varying dimensions')
            self.span = self.p_hi[self.active] - self.p_lo[self.active]
            self.latent_dim = int(len(self.active))

    def verify(self):
        if source_hashes() != self.sources:
            raise RuntimeError('Canonical biology/generation sources changed during run')

    def collides(self, vector, key=None):
        return self.prior_domain.proposals.collides(vector, key)

    def _tie_coupled(self, u):
        for src, dst in self._coupled:
            u[:, dst] = u[:, src]
        return u

    def encode(self, params, rng=None):
        p = np.asarray(params, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != len(self.param_names):
            raise ValueError('Invalid physical parameter shape for continuous encoding')
        if self.kind == 'mutation':
            return np.clip((p[:, self.active] - self.p_lo[self.active]) / self.span, 0.0, 1.0)
        local_rng = rng if rng is not None else np.random.default_rng(self.seed + len(p))
        u = np.empty((len(p), self.latent_dim))
        for j, name in enumerate(self.quantile_names):
            parts = self.lhs_spec['marginals'][name]
            x = p[:, self.param_names.index(name)]
            hi_cdf = mixture_cdf(x, parts)
            lo_cdf = hi_cdf.copy()
            for val, mass in mixture_atoms(parts):
                mask = np.isclose(x, val, rtol=0.0, atol=1e-12)
                if mask.any():
                    lo_cdf[mask] = np.maximum(0.0, hi_cdf[mask] - mass)
            u[:, j] = lo_cdf + local_rng.random(len(x)) * (hi_cdf - lo_cdf)
        return np.clip(self._tie_coupled(u), 0.0, 1.0)

    def decode(self, u):
        arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        if arr.ndim != 2 or arr.shape[1] != self.latent_dim:
            raise ValueError(f'Expected latent shape (*, {self.latent_dim}), got {arr.shape}')
        if self.kind == 'mutation':
            out = np.broadcast_to(self.p_lo, (len(arr), len(self.param_names))).copy()
            out[:, self.active] = self.p_lo[self.active] + arr * self.span
            return out
        tied = self._tie_coupled(arr.copy())
        out = np.empty((len(tied), len(self.param_names)))
        fixed = self.lhs_spec.get('fixed_wt', {})
        aliases = {dst: src for src, dst in LHS_COUPLED_PAIRS}
        for j, name in enumerate(self.param_names):
            if name in fixed:
                out[:, j] = fixed[name]
            else:
                i = self.quantile_names.index(aliases.get(name, name))
                out[:, j] = mixture_ppf(tied[:, i], self.lhs_spec['marginals'][name])
        return out

    def sample_prior_u(self, count, rng=None):
        """Sample zero-ODE reference vectors in latent space matching the domain prior."""
        count = int(count)
        local_rng = rng if rng is not None else self.rng
        if self.kind == 'lhs':
            return self._tie_coupled(local_rng.random((count, self.latent_dim)))
        # Sync seen set before drawing canonical mutation prior samples (read-only reference).
        self.prior_domain.seen = set(self.seen)
        _, _, view = self.prior_domain.bank(count)
        return self.encode(view.params, rng=local_rng)

    def sample_prior_candidates(self, count, rng=None, *, tag='prior', extra_seen=()):
        """Sample collision-free, unseen candidate proposals directly from the domain prior."""
        count = int(count)
        local_rng = rng if rng is not None else self.rng
        local_seen = self._expand_keys(extra_seen)
        if self.kind == 'mutation':
            self.prior_domain.seen = self.seen | local_seen
            cands, sigs, view = self.prior_domain.bank(count)
            self.pending_visible.update(self.prior_domain.pending_visible)
            self.counts['prior_proposals'] += count
            return cands, sigs, self.encode(view.params, rng=local_rng)
        cands, sigs, latents = [], [], []
        attempts = 0
        while len(cands) < count and attempts < max(20, count * 20):
            need = max(count - len(cands), 16)
            u_batch = self._tie_coupled(local_rng.random((need, self.latent_dim)))
            c, s, u_ok = self.make_candidates(u_batch, tag=tag, extra_seen=local_seen)
            for ci, si, ui in zip(c, s, u_ok):
                if len(cands) == count:
                    break
                cands.append(ci)
                sigs.append(si)
                latents.append(ui)
                local_seen.add(si)
            attempts += need
        if len(cands) != count:
            raise RuntimeError(f'Prior LHS continuous proposals exhausted: {len(cands)}/{count}')
        return cands, sigs, np.asarray(latents, dtype=np.float64)

    def _expand_keys(self, signatures):
        keys = set(signatures)
        keys.update(self.pending_visible[s] for s in tuple(keys) if s in self.pending_visible)
        return keys

    def make_candidates(self, u_batch, *, tag='continuous', extra_seen=()):
        """Decode latent points into canonical-IC, holdout/real-collision-free Candidates."""
        self.verify()
        u_arr = np.clip(np.asarray(u_batch, dtype=np.float64), 0.0, 1.0)
        if not len(u_arr):
            return [], [], np.empty((0, self.latent_dim), dtype=np.float64)
        params_mat = self.decode(u_arr)
        candidates, signatures, accepted_u = [], [], []
        local = self._expand_keys(extra_seen)
        for row_u, row_p in zip(u_arr, params_mat):
            index = self.next_index
            self.next_index += 1
            self.counts['proposals'] += 1
            overrides = dict(zip(self.param_names, map(float, row_p)))
            vector = effective_inputs(overrides, self.defaults)
            key = proposal_visible_key(overrides, self.defaults, vector)
            if self.collides(vector, key):
                self.counts['real_collision'] += 1
                continue
            signature = hashlib.sha256(vector.astype('<f8').tobytes()).hexdigest()
            if signature in self.forbidden or key in self.forbidden:
                self.counts['holdout_collision'] += 1
                continue
            if signature in self.seen or signature in local or key in self.seen or key in local:
                self.counts['duplicate_proposal'] += 1
                continue
            local.update((signature, key))
            self.pending_visible[signature] = key
            candidate = Candidate(
                sample_id=index + 1,
                name=f'Generated-{self.kind}-{index:09d}',
                overrides=overrides,
                level=-1,
                metadata=dict(
                    description=f'{tag}_{self.kind}',
                    pairs=[],
                    module_names=[],
                    module_count=-1,
                    requested_level=-1,
                    generation_proposal_index=index,
                    source_candidate_id=1_000_000_000 + index,
                    sampling_paradigm=f'continuous_{tag}_{self.kind}',
                    continuous_pool_free=True,
                    model_input_key=key,
                ),
            )
            candidates.append(candidate)
            signatures.append(signature)
            accepted_u.append(row_u)
        return candidates, signatures, (np.asarray(accepted_u, dtype=np.float64)
                                        if accepted_u else np.empty((0, self.latent_dim), dtype=np.float64))

    def consume(self, signature):
        if signature not in self.pending_visible:
            raise ValueError('Unknown or already consumed continuous query')
        keys = {signature, self.pending_visible[signature]}
        if not keys.isdisjoint(self.seen) or not keys.isdisjoint(self.forbidden):
            raise ValueError('Duplicate/forbidden continuous query')
        del self.pending_visible[signature]
        self.seen.update(keys)
        self.prior_domain.seen.update(keys)

    def state(self):
        return dict(
            next_index=self.next_index,
            prior_next_index=self.prior_domain.next_index,
            seen=sorted(self.seen),
            counts=dict(self.counts),
            prior_counts=dict(self.prior_domain.counts),
            sources=self.sources,
            rng=self.rng.bit_generator.state,
        )

    def load_state(self, state):
        if state['sources'] != self.sources:
            raise ValueError('Continuous domain biological sources changed')
        self.next_index = int(state['next_index'])
        self.prior_domain.next_index = int(state.get('prior_next_index', 0))
        self.seen = set(state['seen'])
        self.prior_domain.seen = set(self.seen)
        self.counts = Counter(state['counts'])
        self.prior_domain.counts = Counter(state.get('prior_counts', {}))
        if 'rng' in state:
            self.rng.bit_generator.state = state['rng']
