"""The locked decoder and the two comparison modes.

The paper reports score **levels** only under one readout: argmax maneuver,
argmax sub-mode within it, the median of the 49-bin relative-length
distribution, and argmax step count.  Counterfactual comparisons use one of two
explicitly named modes:

``FULL``
    every model is decoded with its own predictions (complete-model comparison),
``LENGTH_ONLY``
    shape and step count are held fixed across the compared variants and only
    the predicted length changes (isolates length adaptation).

Mixing the two inside one contrast is a bug; :func:`assert_comparable` checks it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from rcmg.config import DL_MAX, DL_MIN, DL_STEP, N_LENGTH_BINS, SAFE_STEP
from rcmg.data.lcvn import global_to_local


class Mode(str, Enum):
    FULL = "full"
    LENGTH_ONLY = "length_only"


@dataclass(frozen=True)
class Readout:
    """One deterministic decoding of the four heads for one episode."""

    maneuver: int
    sub_mode: int
    delta_log2_length: float
    steps: int

    def length_metres(self, anchor_log2: float) -> float:
        return float(2.0 ** (anchor_log2 + self.delta_log2_length))


def bin_edges() -> np.ndarray:
    """Cell edges of the 49 length bins (50 edges, centred on the bin centres)."""
    return np.linspace(DL_MIN - 0.5 * DL_STEP, DL_MAX + 0.5 * DL_STEP, N_LENGTH_BINS + 1)


def quantiles(dl_logits: np.ndarray, qs: tuple[float, ...]) -> np.ndarray:
    """Exact linear-interpolation CDF quantiles of a 49-bin categorical distribution."""
    z = np.asarray(dl_logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    cdf = np.cumsum(p, axis=-1)
    edges = bin_edges()
    flat = cdf.reshape(-1, N_LENGTH_BINS)
    out = np.empty((flat.shape[0], len(qs)), dtype=np.float64)
    for i in range(flat.shape[0]):
        c = np.concatenate([[0.0], flat[i]])
        c[-1] = 1.0
        out[i] = np.interp(qs, c, edges)
    return out.reshape(np.asarray(dl_logits).shape[:-1] + (len(qs),))


def locked_readout(m_logits: np.ndarray, sub_logits: np.ndarray, dl_logits: np.ndarray,
                   t_logits: np.ndarray) -> Readout:
    """The single readout used for every score level in the paper."""
    m = int(np.argmax(m_logits))
    j = int(np.argmax(np.asarray(sub_logits)[m]))
    delta = float(quantiles(np.asarray(dl_logits)[m, j], (0.5,))[0])
    steps = int(np.argmax(t_logits)) + 1
    return Readout(maneuver=m, sub_mode=j, delta_log2_length=delta, steps=steps)


def actions_from_poses(poses: np.ndarray, max_step: float = SAFE_STEP) -> np.ndarray:
    """Start-frame poses -> local actions, with every step clamped to ``max_step``."""
    full = np.vstack([np.zeros((1, 3)), np.asarray(poses, dtype=np.float64)])
    actions = global_to_local(full[:, :2], full[:, 2])
    step = np.hypot(actions[:, 0], actions[:, 1])
    scale = np.minimum(1.0, max_step / np.maximum(step, 1e-12))
    actions[:, :2] *= scale[:, None]
    return actions


def decode_curve(U: np.ndarray, log2_length: float, steps: int,
                 safe_step: float = SAFE_STEP) -> np.ndarray:
    """Unit shape + log2 length + step count -> local actions.

    The shape is resampled to ``max(steps, ceil(L / safe_step), 1)`` waypoints so
    that no decoded step exceeds the benchmark clamp.
    """
    length = float(2.0 ** log2_length)
    pts = np.vstack([np.zeros((1, 3)), np.asarray(U, dtype=np.float64)])
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    ell = float(cum[-1])
    if ell < 1e-9:  # degenerate shape: a straight line along the start heading
        pts[:, 0] = np.arange(len(pts)) / (len(pts) - 1)
        pts[:, 1] = 0.0
        seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        ell = float(cum[-1])
    n = int(max(int(steps), math.ceil(length / safe_step), 1))
    u = np.arange(1, n + 1) / n * ell
    poses = np.stack([
        np.interp(u, cum, pts[:, 0]) * (length / ell),
        np.interp(u, cum, pts[:, 1]) * (length / ell),
        np.interp(u, cum, pts[:, 2]),
    ], axis=1)
    return actions_from_poses(poses, max_step=safe_step)


def assert_comparable(mode: Mode, shape_a: np.ndarray, steps_a: int,
                      shape_b: np.ndarray, steps_b: int) -> None:
    """LENGTH_ONLY contrasts must share shape and step count; FULL contrasts need not."""
    if mode is not Mode.LENGTH_ONLY:
        return
    if int(steps_a) != int(steps_b):
        raise AssertionError(f"length-only contrast changed the step count: {steps_a} vs {steps_b}")
    if not np.allclose(np.asarray(shape_a), np.asarray(shape_b)):
        raise AssertionError("length-only contrast changed the trajectory shape")
