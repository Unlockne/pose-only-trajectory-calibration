"""Trajectory geometry: metric length, step count, and the (U, L, T) factorization.

A trajectory is a start-frame pose sequence ``P[1..T]`` in metres and radians,
with the origin ``(0, 0, 0)`` prepended before any measurement.  The three
factors used throughout the paper are

* ``T``: number of steps (poses after the origin),
* ``L``: exact planar polyline length in metres,
* ``U``: the unit-length shape, resampled at 16 equal arc-length stations.

Uniform spatial rescaling multiplies ``L`` by the factor and leaves ``U`` and
``T`` unchanged.  Every length in the paper comes from :func:`arc_length`; no
other module re-implements it.
"""

from __future__ import annotations

import numpy as np

from rcmg.config import MIN_LENGTH_M, N_STATIONS


def _with_origin(poses: np.ndarray) -> np.ndarray:
    return np.vstack([np.zeros((1, 3), dtype=np.float64),
                      np.asarray(poses, dtype=np.float64).reshape(-1, 3)])


def arc_length(poses: np.ndarray) -> float:
    """Exact planar polyline length in metres (origin included, zero-length steps dropped)."""
    full = _with_origin(poses)
    seg = np.linalg.norm(np.diff(full[:, :2], axis=0), axis=1)
    return float(seg.sum())


def step_count(poses: np.ndarray) -> int:
    """Number of recorded steps (poses excluding the prepended origin)."""
    return int(np.asarray(poses).reshape(-1, 3).shape[0])


def resample_shape(poses: np.ndarray, n: int = N_STATIONS) -> tuple[np.ndarray, float]:
    """Start-frame poses -> unit shape ``U [n, 3]`` and length ``L`` (metres).

    ``U = [x(s_k)/L, y(s_k)/L, psi(s_k)]`` at ``s_k = k/n * L``.  Headings are
    interpolated but not divided by ``L``.  Degenerate input (``L < 1e-6``)
    returns a zero shape and ``L = 0``.
    """
    full = _with_origin(poses)
    seg = np.linalg.norm(np.diff(full[:, :2], axis=0), axis=1)
    keep = np.r_[True, seg > 1e-9]
    full, cum = full[keep], np.concatenate([[0.0], np.cumsum(seg)])[keep]
    length = float(cum[-1])
    if length < 1e-6:
        return np.tile(np.array([[0.0, 0.0, full[-1, 2]]], dtype=np.float32), (n, 1)), 0.0
    u = np.arange(1, n + 1) / n * length
    out = np.stack([
        np.interp(u, cum, full[:, 0]) / length,
        np.interp(u, cum, full[:, 1]) / length,
        np.interp(u, cum, full[:, 2]),
    ], axis=1)
    return out.astype(np.float32), length


def factorise(poses: np.ndarray, n: int = N_STATIONS) -> tuple[np.ndarray, float, int]:
    """``tau -> (U, L, T)``, the representation of Eq. (1) of the paper."""
    U, L = resample_shape(poses, n=n)
    return U, L, step_count(poses)


def poses_from_shape(U: np.ndarray, length: float) -> np.ndarray:
    """Inverse of :func:`resample_shape` for a dense sequence: ``U * L`` (headings kept)."""
    U = np.asarray(U, dtype=np.float64)
    return np.c_[U[:, 0] * length, U[:, 1] * length, U[:, 2]]


def is_scored(length: float, min_length_m: float = MIN_LENGTH_M) -> bool:
    """Whether an episode enters the symmetric length metric (``L >= 0.10 m``)."""
    return bool(length >= min_length_m)


def anchor_of(lengths: np.ndarray) -> float:
    """Robot anchor ``mu = median log2 L`` over a set of trajectories."""
    arr = np.asarray(lengths, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("anchor of an empty set is undefined")
    return float(np.median(np.log2(np.maximum(arr, 1e-3))))
