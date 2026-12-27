"""Interaction contrasts on matched, physically decoded trajectories."""
import numpy as np


def contrast(panel):
    """[batch, background + k singles + joint, channel, time], k >= 2."""
    a = np.asarray(panel, dtype=np.float64)
    if a.ndim != 4 or a.shape[1] < 4 or not np.isfinite(a).all():
        raise ValueError("Invalid matched panel")
    return a[:, -1] - a[:, 1:-1].sum(1) + (a.shape[1] - 3) * a[:, 0]


def score(kind, current, scales, *, peer=None, previous=None):
    """A magnitude, B independent-model disagreement, C temporal change.

    Use the same ordered inputs, background, doses and grid for each panel.
    scales are frozen physical channel scales from initial training only.
    """
    if kind not in ("A", "B", "C"):
        raise ValueError(kind)
    if (peer is not None) != (kind == "B") or (previous is not None) != (kind == "C"):
        raise ValueError("A requires one panel, B a peer, C a previous snapshot")
    diff = contrast(current)
    other = peer if kind == "B" else previous
    if other is not None:
        if np.shape(other) != np.shape(current):
            raise ValueError("Mismatched panel shapes")
        diff -= contrast(other)
    s = np.asarray(scales, dtype=float)
    if s.shape != (diff.shape[1],) or not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError("Invalid training scales")
    result = np.sqrt(np.mean((diff / s[None, :, None]) ** 2, axis=(1, 2)))
    if not np.isfinite(result).all():
        raise FloatingPointError("Interaction score overflow")
    return result
