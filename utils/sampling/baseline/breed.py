"""Independent Breed (Dymchenko et al. 2024 / OGAS App. B.5) loss-guided Gaussian mutation sampler."""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class BreedConfig:
    sigma: float = 0.1  # Author _sigma_init: covariance diagonal on the unit box.
    oob_factor: float = 0.3
    max_oob_count: int = 2
    exploration: float = 0.3  # Uniform prior fraction after linear warmup (matches OGAS).
    warmup_cycles: int = 2  # mixed_nrmse: three linspace points, two increments.
    capacity: int = 450  # mixed_nrmse, 1.5% of 30k trajectories without ZMQ overhead.

    def validate(self):
        if not 0 < self.oob_factor < 1 or self.max_oob_count < 1:
            raise ValueError('Invalid Breed boundary policy')
        if self.capacity < 1 or self.warmup_cycles < 0:
            raise ValueError('Invalid Breed buffer/warmup settings')
        if not np.isfinite((self.sigma, self.exploration)).all() or self.sigma <= 0 or not 0 <= self.exploration < 1:
            raise ValueError('Invalid Breed sigma/exploration settings')
        return self


class BreedController:
    """Loss-weighted Gaussian mixture proposal in normalized [0, 1]^d parameter space."""

    def __init__(self, initial_inputs, seed=42, config=BreedConfig()):
        self.config = config.validate()
        x = np.asarray(initial_inputs, dtype=np.float64)
        if x.ndim != 2 or len(x) < 1 or not np.isfinite(x).all():
            raise ValueError('Need finite initial Breed inputs')
        self.dimension = x.shape[1]
        self.rng = np.random.default_rng(int(seed))
        self.inputs = np.empty((0, self.dimension), dtype=np.float64)
        self.signals = np.empty(0, dtype=np.float64)
        self.delta_sums = np.zeros(len(x), dtype=np.float64)
        self.delta_counts = np.zeros(len(x), dtype=np.int64)
        self.cycles = 0
        self.row_ids = np.empty(0, dtype=np.int64)
        self.variances = np.full(x.shape, self.config.sigma)
        self.parent_attempts = self.oob_retries = self.parent_fallbacks = 0

    def observe(self, inputs, difficulty, *, row_ids=None):
        x = np.asarray(inputs, dtype=np.float64)
        s = np.asarray(difficulty, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError('Invalid Breed inputs')
        if s.shape != (len(x),) or not np.isfinite(s).all() or (s < 0).any():
            raise ValueError('Invalid Breed difficulty signals')
        if not len(x):
            return
        rows = np.arange(len(x)) if row_ids is None else np.asarray(row_ids, dtype=np.int64)
        if rows.shape != s.shape or rows.min() < 0 or rows.max() >= len(self.variances):
            raise ValueError('Breed parent rows are not aligned with committed inputs')
        if len(np.unique(rows)) != len(rows):
            raise ValueError('Breed parent window must contain distinct rows')
        take = slice(-self.config.capacity, None)
        self.row_ids, self.inputs, self.signals = rows[take], x[take], s[take]
        self.cycles += 1

    def update_fitness(self, encoded, sums, counts, last):
        """Cumulative per-ID means, restricted to the most recently visited unique IDs."""
        if len(encoded) != len(self.variances):
            raise ValueError('Breed feedback and parent state disagree')
        self.delta_sums += sums
        self.delta_counts += counts
        visited = np.flatnonzero(last)
        previous = self.row_ids[last[self.row_ids] == 0]
        rows = np.r_[previous, visited[np.argsort(last[visited])]][-self.config.capacity:]
        self.observe(encoded[rows], self.delta_sums[rows] / self.delta_counts[rows], row_ids=rows)

    def guided_fraction(self):
        if self.cycles <= 1:
            return 0.0
        if self.config.warmup_cycles <= 0:
            return 1.0 - self.config.exploration
        ramp = min(self.config.warmup_cycles, self.cycles - 1) / self.config.warmup_cycles
        return float(ramp * (1.0 - self.config.exploration))

    def parent_probabilities(self):
        weights = self.signals - self.signals.min()
        total = float(weights.sum())
        return weights / total if total else np.full(len(weights), 1. / len(weights))

    def _child(self, index):
        row = self.row_ids[index]
        variance = self.variances[row]
        self.parent_attempts += 1
        for _ in range(self.config.max_oob_count):
            child = self.rng.normal(self.inputs[index], np.sqrt(variance))
            outside = (child <= 0.) | (child >= 1.)
            if not outside.any():
                return child, (int(row), variance.copy())
            # At machine resolution shrinking further can pin a boundary parent forever.
            variance[outside] = np.maximum(variance[outside] * self.config.oob_factor,
                                           np.finfo(float).eps ** 2)
            self.oob_retries += 1
        # The author's fallback is an exact duplicate. Redraw a parent instead.
        self.parent_fallbacks += 1
        return None

    def sample_targets(self, count):
        if count < 1 or not len(self.inputs):
            raise ValueError('Breed requires observed feedback before sampling')
        probs = self.parent_probabilities()
        children, lineage = [], []
        # With many coordinates most initial joint draws can fail. Persist
        # per-parent shrinkage and bound retries independently of ODE attempts.
        limit = 64 * (len(probs) + count)
        attempts = 0
        while len(children) < count and attempts < limit:
            size = min(limit - attempts, max(32, count - len(children)))
            for index in self.rng.choice(len(probs), size=size, p=probs):
                attempts += 1
                result = self._child(index)
                if result is None:
                    continue
                child, info = result
                children.append(child)
                lineage.append(info)
                if len(children) == count:
                    break
        if len(children) != count:
            raise RuntimeError('Breed exhausted bounded parent resampling')
        return np.stack(children), lineage

    def record_children(self, variances):
        if variances:
            added = np.stack([np.full(self.dimension, self.config.sigma) if v is None else v
                              for v in variances])
            self.variances = np.concatenate((self.variances, added))
            self.delta_sums = np.pad(self.delta_sums, (0, len(added)))
            self.delta_counts = np.pad(self.delta_counts, (0, len(added)))

    def state_dict(self):
        return dict(
            config=asdict(self.config),
            dimension=self.dimension,
            delta_sums=self.delta_sums, delta_counts=self.delta_counts,
            row_ids=self.row_ids, variances=self.variances,
            parent_attempts=self.parent_attempts, parent_fallbacks=self.parent_fallbacks,
            oob_retries=self.oob_retries,
            inputs=self.inputs,
            signals=self.signals,
            cycles=self.cycles,
            rng=self.rng.bit_generator.state,
        )

    def load_state_dict(self, state):
        if state['config'] != asdict(self.config) or int(state['dimension']) != self.dimension:
            raise ValueError('Breed configuration changed')
        self.inputs = np.asarray(state['inputs'], dtype=np.float64).copy()
        self.signals = np.asarray(state['signals'], dtype=np.float64).copy()
        self.row_ids = np.asarray(state['row_ids'], dtype=np.int64).copy()
        self.variances = np.asarray(state['variances'], dtype=np.float64).copy()
        self.delta_sums = np.asarray(state['delta_sums'], dtype=np.float64).copy()
        self.delta_counts = np.asarray(state['delta_counts'], dtype=np.int64).copy()
        if (self.delta_sums.shape != (len(self.variances),) or self.delta_counts.shape != self.delta_sums.shape
                or (self.delta_counts < 0).any() or not np.isfinite(self.delta_sums).all()):
            raise ValueError('Invalid Breed history state')
        for key in ('parent_attempts', 'parent_fallbacks', 'oob_retries'):
            setattr(self, key, int(state[key]))
        self.cycles = int(state['cycles'])
        self.rng.bit_generator.state = state['rng']
