"""Metrics: symmetric log-length error, the official LCVN score, and aggregation.

One implementation of each.  ``official.py`` is the benchmark's scorer, copied
verbatim from the LCVN / CodaBench release so that the numbers stay comparable
with the leaderboard definitions.
"""

from __future__ import annotations

import numpy as np

from rcmg.config import MIN_LENGTH_M
from rcmg.data.lcvn import integrate_local, load_traj, parse_episode_id
from rcmg.evaluation import official


def symmetric_log_length_error(pred_lengths_m, true_lengths_m,
                               min_length_m: float = MIN_LENGTH_M) -> float:
    """Mean ``|log2 L_hat - log2 L|`` in octaves over episodes with ``L >= min_length_m``.

    ``2x`` overshoot and ``0.5x`` undershoot count equally.  Episodes below the
    threshold are excluded, not clamped.
    """
    pred = np.asarray(pred_lengths_m, dtype=np.float64)
    true = np.asarray(true_lengths_m, dtype=np.float64)
    if pred.shape != true.shape:
        raise ValueError("prediction and reference must have the same shape")
    mask = true >= min_length_m
    if not np.any(mask):
        return float("nan")
    return float(np.abs(np.log2(pred[mask]) - np.log2(true[mask])).mean())


def composite_score(success: float, ate: float, rpe: float,
                    route_fidelity: float, turn_fidelity: float) -> float:
    """Official per-episode score term, already scaled by 100."""
    return 100.0 * route_fidelity * (1.0 + turn_fidelity) / 2.0 * (
        0.70 + 0.10 * success + 0.10 / (1.0 + ate) + 0.10 / (1.0 + rpe))


def score_actions(position, yaw, actions: np.ndarray, episode_id: str = "") -> dict:
    """Official metrics of local ``actions`` against a global reference trajectory."""
    ref_xy = np.asarray(position, dtype=np.float64)
    ref_yaw = np.asarray(yaw, dtype=np.float64)
    if len(ref_xy) < 2:
        raise ValueError(f"{episode_id}: reference has fewer than 2 poses")
    pred_xy, pred_yaw = integrate_local(ref_xy[0], ref_yaw[0], actions)
    ref_xy_list = [(float(x), float(y)) for x, y in ref_xy]
    ref_yaw_list = [float(v) for v in ref_yaw]
    avg_step = float(np.linalg.norm(np.diff(ref_xy, axis=0), axis=1).mean())

    success = official.success_rate(pred_xy, ref_xy_list[-1], avg_step)
    ate = official.absolute_trajectory_error(pred_xy, ref_xy_list)
    rpe = official.relative_pose_error(pred_xy, ref_xy_list)
    route = official.full_route_fidelity(pred_xy, ref_xy_list)
    turn = official.heading_and_turn_fidelity(pred_xy, pred_yaw, ref_xy_list, ref_yaw_list)
    traj_id, _ = parse_episode_id(episode_id)
    return {
        "episode_id": episode_id,
        "trajectory_id": traj_id,
        "score": float(composite_score(success, ate, rpe, route, turn)),
        "success": int(success),
        "ate": float(ate),
        "rpe": float(rpe),
        "route_fidelity": float(route),
        "turn_fidelity": float(turn),
        "n_actions": int(len(actions)),
        "n_reference": int(len(ref_xy)),
    }


def score_episode(data_root, split: str, episode_id: str, actions: np.ndarray) -> dict:
    """Score one episode by id, reading its reference trajectory from ``data_root``."""
    meta = load_traj(f"{data_root}/{split}/{episode_id}/traj_data.pkl")
    return score_actions(meta["position"], meta["yaw"], actions, episode_id)


# --------------------------------------------------------------------------- aggregation
def macro(values_by_robot: dict[str, float]) -> float:
    """Equal weight per robot (the paper's primary aggregation)."""
    if not values_by_robot:
        raise ValueError("empty aggregation")
    return float(np.mean(list(values_by_robot.values())))


def pooled(values_by_robot: dict[str, float], weights: dict[str, int]) -> float:
    """Episode-weighted aggregation (the paper's secondary aggregation)."""
    total = sum(weights[r] for r in values_by_robot)
    return float(sum(values_by_robot[r] * weights[r] for r in values_by_robot) / total)


def summarise_per_robot(per_episode: dict[str, float]) -> dict[str, float]:
    """Group ``{episode_id: value}`` by robot, returning per-robot means."""
    raise NotImplementedError("robot grouping is done by the caller from the manifest")
