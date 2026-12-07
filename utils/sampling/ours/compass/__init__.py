"""COMPASS v6: Prevalence-Faithful Dual-Space Stratified FL & Degree-Capped 0-ODE Triangle Epistasis."""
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
