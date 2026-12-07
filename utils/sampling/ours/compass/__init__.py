"""COMPASS v7: Prevalence-Faithful Dual-Space Backbone + Unshackled Sharp 0-ODE C3 Epistasis Surgery."""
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
