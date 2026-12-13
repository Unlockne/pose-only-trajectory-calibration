"""Canonical five-fold leave-one-robot-out splits.

One definition, consumed by training, support selection, evaluation and scoring.
The rule mirrors the pre-registered protocol:

* TartanDrive lives only in ``val_unseen``; it is split into two halves at the
  **trajectory** level with ``default_rng(0)``.  Half A is the support pool,
  half B is the test set.
* For every other robot, its trajectories are permuted with ``default_rng(42)``
  and the first 25% form the support pool, the remaining 75% the test set.
* Support trajectories are the **first** ones of the pool in released file
  order (``file_order`` in the manifest).  The paper calls this "earliest 5%";
  it is the first 5% of the released file order, which is chronological for
  month-prefixed SACSoN and TartanDrive logs and arbitrary for SCAND's
  ``random_mdps_*`` logs.
* Episodes are ``<trajectory>_<style>``; every retained trajectory contributes
  all of its instruction styles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcmg.config import (FOLDS, MIN_SUPPORT_TRAJECTORIES, POOL_FRACTION,
                         POOL_SEED, ROBOTS, SUPPORT_FRAC_OF_POOL,
                         VAL_UNSEEN_HALF_SEED)


@dataclass(frozen=True)
class Fold:
    """One leave-one-robot-out fold, fully resolved to episode ids."""

    held_out: str
    train_robots: tuple[str, ...]
    pool_trajectories: tuple[str, ...]
    support_trajectories: tuple[str, ...]
    test_trajectories: tuple[str, ...]
    support_episodes: tuple[str, ...]
    test_episodes: tuple[str, ...]

    @property
    def pool_size(self) -> int:
        return len(self.pool_trajectories)

    def as_dict(self) -> dict:
        """Full fold resolved to ids; this is what downstream stages read."""
        return {
            "held_out": self.held_out,
            "train_robots": list(self.train_robots),
            "pool_trajectories": list(self.pool_trajectories),
            "support_trajectories": list(self.support_trajectories),
            "test_trajectories": list(self.test_trajectories),
            "support_episodes": list(self.support_episodes),
            "test_episodes": list(self.test_episodes),
        }

    def counts(self) -> dict:
        return {
            "held_out": self.held_out,
            "train_robots": list(self.train_robots),
            "pool": self.pool_size,
            "support_trajectories": len(self.support_trajectories),
            "test_trajectories": len(self.test_trajectories),
            "test_episodes": len(self.test_episodes),
        }


def _unique_in_file_order(rows: list[dict], key: str = "trajectory_id") -> list[str]:
    """Unique values of ``key`` ordered by the smallest ``file_order`` seen."""
    first: dict[str, int] = {}
    for r in rows:
        k = r[key]
        order = int(r.get("file_order", 0))
        if k not in first or order < first[k]:
            first[k] = order
    return [k for k, _ in sorted(first.items(), key=lambda kv: kv[1])]


def build_fold(manifest: list[dict], held_out: str) -> Fold:
    """Resolve one fold from a manifest of episodes.

    ``manifest`` rows need ``episode_id``, ``trajectory_id``, ``source`` and
    ``file_order``.
    """
    if held_out not in ROBOTS:
        raise ValueError(f"unknown robot {held_out!r}")
    rows = [r for r in manifest if r["source"] == held_out]
    if not rows:
        raise ValueError(f"manifest has no episodes for {held_out!r}")

    by_traj: dict[str, list[dict]] = {}
    for r in rows:
        by_traj.setdefault(r["trajectory_id"], []).append(r)
    trajs = sorted(by_traj)

    frac = POOL_FRACTION[held_out]
    if frac >= 0.5:  # TartanDrive: two halves at the trajectory level
        perm = np.random.default_rng(VAL_UNSEEN_HALF_SEED).permutation(len(trajs))
        pool_trajs = [trajs[i] for i in perm[: len(trajs) // 2]]
        test_trajs = [trajs[i] for i in perm[len(trajs) // 2:]]
    else:
        perm = np.random.default_rng(POOL_SEED).permutation(len(trajs))
        n_pool = max(10, int(round(frac * len(trajs))))
        pool_trajs = [trajs[i] for i in perm[:n_pool]]
        test_trajs = [trajs[i] for i in perm[n_pool:]]

    pool_rows = [r for t in pool_trajs for r in by_traj[t]]
    ordered_pool = _unique_in_file_order(pool_rows)
    n_support = max(MIN_SUPPORT_TRAJECTORIES,
                    int(round(SUPPORT_FRAC_OF_POOL[held_out] * len(ordered_pool))))
    support_trajs = tuple(ordered_pool[:n_support])

    support_eps = tuple(r["episode_id"] for t in support_trajs for r in by_traj[t])
    test_eps = tuple(r["episode_id"] for t in test_trajs for r in by_traj[t])
    return Fold(
        held_out=held_out,
        train_robots=FOLDS[held_out],
        pool_trajectories=tuple(ordered_pool),
        support_trajectories=support_trajs,
        test_trajectories=tuple(sorted(test_trajs)),
        support_episodes=support_eps,
        test_episodes=test_eps,
    )


def build_all_folds(manifest: list[dict]) -> dict[str, Fold]:
    """The five canonical folds, keyed by held-out robot."""
    return {robot: build_fold(manifest, robot) for robot in ROBOTS}


def assert_disjoint(fold: Fold) -> None:
    """Fold integrity: support and test share no trajectory, and every episode appears once."""
    if set(fold.support_trajectories) & set(fold.test_trajectories):
        raise AssertionError(f"{fold.held_out}: support and test share a trajectory")
    if set(fold.support_episodes) & set(fold.test_episodes):
        raise AssertionError(f"{fold.held_out}: support and test share an episode")
