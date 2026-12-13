"""Deterministic mirror-symmetric maneuver partition of a unit shape.

Six classes: straight, gentle left/right, sharp left/right, S-curve/reversal.
The partition is computed from the unwrapped heading of ``U`` and is exactly
mirror-equivariant, which is what makes left-right augmentation consistent.
"""

from __future__ import annotations

import numpy as np

MANEUVER_FLIP = np.asarray([0, 2, 1, 4, 3, 5], dtype=np.int64)
N_MANEUVERS = 6


def classify_maneuver_from_u(U: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``U [..., 16, 3]`` -> (maneuver id, net heading, total turn)."""
    psi = np.asarray(U[..., 2], dtype=np.float64)
    zeros = np.zeros(psi.shape[:-1] + (1,), dtype=np.float64)
    unw = np.unwrap(np.concatenate([zeros, psi], axis=-1), axis=-1)
    net = unw[..., -1]
    tot = np.abs(np.diff(unw, axis=-1)).sum(axis=-1)

    m = np.zeros(net.shape, dtype=np.int64)
    m[(net >= 0.35) & (net < 1.0)] = 1
    m[(net <= -0.35) & (net > -1.0)] = 2
    m[net >= 1.0] = 3
    m[net <= -1.0] = 4
    m[(np.abs(net) < 0.35) & (tot >= 0.8)] = 5
    return m, net.astype(np.float32), tot.astype(np.float32)
