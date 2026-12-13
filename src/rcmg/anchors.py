"""Robot-scale anchors: the parameter-free pose-only anchor and the metadata anchor.

Two estimators of the same quantity are provided so that the comparison between
them is explicit:

* :func:`pose_anchor`   - median ``log2 L`` over task-unlabelled pose logs,
* :func:`metadata_anchor` - ``log2(c * mean_step)`` from a declared per-robot
  step size, where ``c`` is fitted **on training robots only**.

The metadata arm can be evaluated with the full support pool (its strongest
instantiation) or with the canonical earliest-5% support (equal information
budget).  Both go through the same function; the budget is the caller's choice.
"""

from __future__ import annotations

import numpy as np

from rcmg.data.lengths import anchor_of


def pose_anchor(lengths_m: np.ndarray) -> float:
    """``mu_r = median log2 L`` over the target robot's pose-only support."""
    return anchor_of(lengths_m)


def mean_step(lengths_m: np.ndarray, steps: np.ndarray) -> float:
    """Pooled mean step size: total path length divided by total number of steps."""
    steps = np.asarray(steps, dtype=np.float64)
    lengths_m = np.asarray(lengths_m, dtype=np.float64)
    if steps.sum() <= 0:
        raise ValueError("no steps in the support pool")
    return float(lengths_m.sum() / steps.sum())


def fit_metadata_offset(train_lengths_m: np.ndarray, train_steps: np.ndarray,
                        train_robot_of: np.ndarray, robots: list[str]) -> float:
    """Fit the scalar ``c`` of ``mu = log2(c * mean_step_r)`` on training robots.

    ``c`` is the median over training trajectories of ``log2 L - log2 mean_step``,
    i.e. the offset that turns a declared step size into a length anchor.
    """
    lengths_m = np.asarray(train_lengths_m, dtype=np.float64)
    steps = np.asarray(train_steps, dtype=np.float64)
    robot_of = np.asarray(train_robot_of)
    per_robot_step = {
        r: mean_step(lengths_m[robot_of == r], steps[robot_of == r])
        for r in robots if np.any(robot_of == r)
    }
    if not per_robot_step:
        raise ValueError("no training robots supplied to fit the metadata offset")
    step_of_sample = np.asarray([per_robot_step[r] for r in robot_of], dtype=np.float64)
    return float(np.median(np.log2(np.maximum(lengths_m, 1e-3)) - np.log2(step_of_sample)))


def metadata_anchor(lengths_m: np.ndarray, steps: np.ndarray, offset_c: float) -> float:
    """``mu_meta = log2(c * mean_step)`` for one robot, from its declared/estimated step."""
    return float(np.log2(mean_step(lengths_m, steps)) + offset_c)
