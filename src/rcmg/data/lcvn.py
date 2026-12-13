"""LCVN data primitives: split conventions, frame conversion, trajectory loading.

The released ``traj_data.pkl`` stores ``position`` (global XY, metres) and
``yaw`` (global heading, radians), plus the raw ``delta`` and the instruction.
The official scorer consumes **local** actions ``(dx, dy, dyaw)``; every
consumer goes through :func:`global_to_local` / :func:`integrate_local` so that
one conversion exists in the codebase.
"""

from __future__ import annotations

import math
import pickle
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SPLITS: tuple[str, ...] = ("train", "val_seen", "val_unseen", "test")
_MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
_EPISODE_RE = re.compile(r"^(?P<traj>.+)_(?P<style>[0-2])$")


def parse_episode_id(episode_id: str) -> tuple[str, int | None]:
    """Split ``<trajectory>_<style>``; ids without a style suffix keep ``None``."""
    m = _EPISODE_RE.match(episode_id)
    if not m:
        return episode_id, None
    return m.group("traj"), int(m.group("style"))


def source_of(traj_id: str) -> str:
    """Robot key of a trajectory id, following LCVN's release-code conventions."""
    if traj_id.startswith("jackal_"):
        return "recon"
    if traj_id.startswith("random_mdps_"):
        return "scand"
    if re.match(rf"^({_MONTHS})-", traj_id):
        return "sacson"
    if traj_id.startswith(("no", "sim")):
        return "stanford"
    if re.match(r"^20\d{6}_", traj_id):
        return "tartandrive"
    return "other"


def wrap_angle(x):
    """Wrap radians to ``[-pi, pi)``, the range the official scorer uses."""
    return np.mod(np.asarray(x, dtype=np.float64) + math.pi, 2.0 * math.pi) - math.pi


def _as_yaw_1d(yaw: Iterable[Any]) -> np.ndarray:
    arr = np.asarray(yaw, dtype=np.float64)
    return arr.reshape(-1) if arr.ndim > 1 else arr


def global_to_local(position, yaw) -> np.ndarray:
    """Global ``position[T+1, 2]`` / ``yaw[T+1]`` -> local actions ``[T, 3]``."""
    pos = np.asarray(position, dtype=np.float64)
    yaw = _as_yaw_1d(yaw)
    if pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError(f"position must be (T+1, 2), got {pos.shape}")
    if yaw.shape != (pos.shape[0],):
        raise ValueError(f"yaw must be ({pos.shape[0]},), got {yaw.shape}")
    if len(pos) < 2:
        return np.zeros((0, 3), dtype=np.float64)
    d = np.diff(pos, axis=0)
    psi = yaw[:-1]
    c, s = np.cos(psi), np.sin(psi)
    dx = c * d[:, 0] + s * d[:, 1]
    dy = -s * d[:, 0] + c * d[:, 1]
    return np.stack([dx, dy, wrap_angle(yaw[1:] - yaw[:-1])], axis=1)


def integrate_local(start_xy, start_yaw: float, actions) -> tuple[list[tuple[float, float]], list[float]]:
    """Integrate local ``(dx, dy, dyaw)`` into a global pose sequence."""
    x, y = float(start_xy[0]), float(start_xy[1])
    yaw = float(start_yaw)
    xy: list[tuple[float, float]] = [(x, y)]
    yaws: list[float] = [yaw]
    for a in actions:
        dx, dy = float(a[0]), float(a[1])
        dyaw = (float(a[2]) + math.pi) % (2.0 * math.pi) - math.pi
        c, s = math.cos(yaw), math.sin(yaw)
        x += dx * c - dy * s
        y += dx * s + dy * c
        yaw += dyaw
        xy.append((x, y))
        yaws.append(yaw)
    return xy, yaws


def poses_from_global(position, yaw) -> np.ndarray:
    """Global poses -> start-frame poses ``[T, 3]`` (origin prepended internally)."""
    local = global_to_local(position, yaw)
    xy, yaws = integrate_local((0.0, 0.0), 0.0, local)
    return np.c_[np.asarray(xy, dtype=np.float64), np.asarray(yaws, dtype=np.float64)][1:]


def load_traj(pkl_path: str | Path) -> dict[str, Any]:
    """Load one ``traj_data.pkl`` and validate its required keys."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    for key in ("position", "yaw", "delta", "instruction"):
        if key not in data:
            raise KeyError(f"{pkl_path}: missing key {key!r}")
    data["yaw"] = _as_yaw_1d(data["yaw"])
    return data


def frame_path(episode_dir: str | Path, index: int = 0) -> Path:
    """Start frame of an episode (``0.jpg`` for train/val_seen, ``0000.jpg`` for val_unseen)."""
    episode_dir = Path(episode_dir)
    for name in (f"{index}.jpg", f"{index:04d}.jpg"):
        p = episode_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no frame {index} in {episode_dir}")
