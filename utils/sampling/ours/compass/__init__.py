"""COMPASS v9: Minimal Pure Black-Box 2-Way (Backbone + Epistasis/Activity Surgery) Active Synthesis."""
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
