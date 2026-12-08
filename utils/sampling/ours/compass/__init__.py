"""COMPASS-Clean (8.5k): Pure Black-Box 50/50 Dual-Space FL & Exhaustive 0-ODE Epistasis (<= 8,500 fwd/round)."""
from .controller import CompassConfig, CompassController
from .manifold import CompositionalManifold, ContextVariable, MotifUnit, SubMode
from .selection import stratified_trajectory_diverse_select, trajectory_response_diverse_select

__all__ = [
    'CompassConfig',
    'CompassController',
    'CompositionalManifold',
    'ContextVariable',
    'MotifUnit',
    'SubMode',
    'stratified_trajectory_diverse_select',
    'trajectory_response_diverse_select',
]
