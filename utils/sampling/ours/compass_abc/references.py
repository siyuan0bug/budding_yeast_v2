"""Temporary model inputs only. Never route these through the label acquisition API."""
from dataclasses import dataclass

import numpy as np

from budding_yeast_v2.data.systems.budding.catalog import touch_set
from budding_yeast_v2.data.systems.budding.parameters import PARAM_KEYS, _defaults
from budding_yeast_v2.data.systems.budding.real_mutants import effective_inputs
from .proposal import units


@dataclass(frozen=True)
class InferencePanel:
    """Rows are background, single terms, joint. No IDs, oracle or target data."""
    params: np.ndarray
    initial: np.ndarray


def build_panel(pairs, overrides, params, initial):
    """Return (panel, reason) for a previously admitted input, independent of split membership."""
    groups = units(pairs)
    if len(groups) < 2:
        return None, 'single'
    background = {'mdt': float(params[PARAM_KEYS.index('mdt')])}
    used = set()
    singles = []
    for family, modes in groups:
        names = set().union(*(touch_set(family, mode) for mode in modes)) - {'mdt'}
        if used & names:
            return None, 'overlap'
        used.update(names)
        singles.append({**background, **{k: overrides[k] for k in names if k in overrides}})
    joint = {**overrides, **background}
    rows = [background, *singles, joint]
    state = np.stack([effective_inputs(row, _defaults) for row in rows])
    reconstructed = {k: v for row in singles for k, v in row.items()}
    if not np.array_equal(effective_inputs(reconstructed, _defaults), state[-1]):
        return None, 'reconstruction'
    p = np.array([[row.get(k, _defaults[k]) for k in PARAM_KEYS] for row in rows],
                 dtype=np.float32)
    y = state[:, -41:-2].astype(np.float32)
    if not all(np.isfinite(x).all() for x in (p, y, state)):
        return None, 'nonfinite'
    if not (np.array_equal(p[-1], np.asarray(params, dtype=np.float32))
            and np.array_equal(y[-1], np.asarray(initial, dtype=np.float32))):
        return None, 'mismatch'
    if not np.all(y == y[0]):
        return None, 'initial'
    if not np.all(state[:, -2:] == state[0, -2:]):
        return None, 'controls'
    if np.unique(p, axis=0).shape[0] != len(rows):
        return None, 'degenerate'
    p.setflags(write=False)
    y.setflags(write=False)
    return InferencePanel(p, y), 'ok'
