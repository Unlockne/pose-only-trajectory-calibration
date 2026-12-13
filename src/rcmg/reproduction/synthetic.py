"""A tiny synthetic benchmark with LCVN's file layout.

It exists so that the *data path* (manifest -> folds -> support -> lengths ->
anchor -> decode -> score -> bootstrap -> table) can be exercised end to end
without the licensed dataset and without a GPU.  It is **not** a substitute for
LCVN and its numbers are meaningless for the paper.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

#: Median step length per synthetic robot, matching the paper's measured range.
STEPS = {"stanford": 0.138, "sacson": 0.235, "recon": 0.260, "scand": 0.370,
         "tartandrive": 0.524}
SPLIT = {"tartandrive": "val_unseen"}
INSTRUCTIONS = ("walk forward and stop at the end",
                "proceed straight down the corridor and halt by the door",
                "follow the path past the pillar and stop at the exit")


def _trajectory(rng: np.random.Generator, step: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Global position/yaw of a smooth random path with roughly ``n_steps`` steps."""
    turns = rng.normal(0.0, 0.25, size=n_steps)
    turns[0] = rng.normal(0.0, 0.5)
    yaw = np.cumsum(turns)
    yaw = np.mod(yaw + np.pi, 2 * np.pi) - np.pi
    d = np.stack([step * np.cos(yaw), step * np.sin(yaw)], axis=1)
    pos = np.vstack([np.zeros(2), np.cumsum(d, axis=0)])
    return pos, np.concatenate([[yaw[0]], yaw])


def make_synthetic_dataset(root: Path, *, n_trajectories: int = 40, seed: int = 0) -> Path:
    """Write ``root/{train,val_unseen}/<episode>/traj_data.pkl`` and ``0.jpg``."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    for robot, step in STEPS.items():
        split = SPLIT.get(robot, "train")
        prefix = {"tartandrive": "20240101_", "sacson": "Jan-",
                  "scand": "random_mdps_", "stanford": "no_", "recon": "jackal_"}[robot]
        for i in range(n_trajectories):
            traj_id = f"{prefix}{i:04d}"
            n_steps = int(rng.integers(14, 21))
            pos, yaw = _trajectory(rng, step, n_steps)
            for style in range(3):
                ep = f"{traj_id}_{style}"
                d = root / split / ep
                d.mkdir(parents=True, exist_ok=True)
                delta = np.diff(np.c_[pos, yaw], axis=0)
                with open(d / "traj_data.pkl", "wb") as f:
                    pickle.dump({"position": pos, "yaw": yaw, "delta": delta,
                                 "instruction": INSTRUCTIONS[style]}, f)
                (d / "0.jpg").write_bytes(b"")
                del style
    return root
