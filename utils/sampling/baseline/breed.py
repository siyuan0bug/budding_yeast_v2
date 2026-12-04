"""Independent Breed (Dymchenko et al. 2024 / OGAS App. B.5) loss-guided Gaussian mutation sampler."""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class BreedConfig:
    sigma: float = 0.1  # Relative to [0, 1] normalized parameter range (OGAS App. B.5).
    exploration: float = 0.3  # Uniform prior fraction after linear warmup (matches OGAS).
    warmup_cycles: int = 3  # Linear warmup from 0 to (1 - exploration) over 3 cycles.
    capacity: int = 6000  # Rolling buffer capacity (matches OGASConfig.capacity).

    def validate(self):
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
        self.cycles = 0

    def observe(self, inputs, difficulty):
        x = np.asarray(inputs, dtype=np.float64)
        s = np.asarray(difficulty, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError('Invalid Breed inputs')
        if s.shape != (len(x),) or not np.isfinite(s).all() or (s < 0).any():
            raise ValueError('Invalid Breed difficulty signals')
        if not len(x):
            return
        self.inputs = np.concatenate((self.inputs, x))[-self.config.capacity:]
        self.signals = np.concatenate((self.signals, s))[-self.config.capacity:]
        self.cycles += 1

    def guided_fraction(self):
        if self.cycles <= 1:
            return 0.0
        if self.config.warmup_cycles <= 0:
            return 1.0 - self.config.exploration
        ramp = min(self.config.warmup_cycles, self.cycles - 1) / self.config.warmup_cycles
        return float(ramp * (1.0 - self.config.exploration))

    def sample_targets(self, count):
        if count < 1 or not len(self.inputs):
            raise ValueError('Breed requires observed feedback before sampling')
        weights = np.maximum(self.signals, 0.0)
        total = float(weights.sum())
        probs = (weights / total) if total > 0.0 else np.full(len(weights), 1.0 / len(weights))
        parents = self.rng.choice(len(self.inputs), size=int(count), replace=True, p=probs)
        noise = self.rng.normal(0.0, self.config.sigma, size=(int(count), self.dimension))
        targets = np.clip(self.inputs[parents] + noise, 0.0, 1.0)
        return targets, dict(
            cycle=self.cycles,
            sigma=self.config.sigma,
            buffer_rows=len(self.inputs),
            parent_mean_signal=float(self.signals[parents].mean()),
            rule='Breed loss-weighted Gaussian mutation (OGAS App. B.5)',
        )

    def state_dict(self):
        return dict(
            config=asdict(self.config),
            dimension=self.dimension,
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
        self.cycles = int(state['cycles'])
        self.rng.bit_generator.state = state['rng']
