"""COMPASS: Compositional Manifold Discovery & Physics-Guided Bifurcation Synthesis."""
from .controller import CompassConfig, CompassController
from .manifold import CompositionalManifold, ContextVariable, SubMode
from .volume import conditioned_risk_volume_select

__all__ = [
    'CompassConfig',
    'CompassController',
    'CompositionalManifold',
    'ContextVariable',
    'SubMode',
    'conditioned_risk_volume_select',
]
