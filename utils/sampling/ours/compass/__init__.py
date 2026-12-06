"""COMPASS v3: Causal Compositional Motif Manifold Discovery & Dual Bifurcation Active Synthesis."""
from .controller import CompassConfig, CompassController
from .manifold import CompositionalManifold, ContextVariable, MotifUnit, SubMode
from .selection import trajectory_response_diverse_select

__all__ = [
    'CompassConfig',
    'CompassController',
    'CompositionalManifold',
    'ContextVariable',
    'MotifUnit',
    'SubMode',
    'trajectory_response_diverse_select',
]
