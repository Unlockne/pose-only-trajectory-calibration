"""Support-set selection: the canonical earliest-5% protocol and its robustness variants.

The canonical protocol takes the first ``SUPPORT_FRACTION`` of the held-out
robot's support pool in released file order.  The variants below are robustness
checks, never alternative primary protocols:

* :func:`random_support`      - uniform draws from the same pool,
* :func:`disjoint_partition`  - draws that share no recording (or session) with
  the test set.

All three return **trajectory** ids; episodes are expanded by the caller so that
every retained trajectory keeps all of its instruction styles.
"""

from __future__ import annotations

import numpy as np

from rcmg.config import MIN_SUPPORT_TRAJECTORIES, SUPPORT_FRACTION


def earliest_support(pool_in_file_order: list[str], fraction: float = SUPPORT_FRACTION,
                     min_n: int = MIN_SUPPORT_TRAJECTORIES) -> list[str]:
    """First ``fraction`` of a pool already sorted by released file order."""
    if not pool_in_file_order:
        raise ValueError("empty support pool")
    n = max(min_n, int(round(fraction * len(pool_in_file_order))))
    return list(pool_in_file_order[: min(n, len(pool_in_file_order))])


def random_support(pool: list[str], fraction: float = SUPPORT_FRACTION,
                   min_n: int = MIN_SUPPORT_TRAJECTORIES,
                   rng: np.random.Generator | None = None) -> list[str]:
    """Uniform draw without replacement from the support pool."""
    rng = np.random.default_rng(0) if rng is None else rng
    n = max(min_n, int(round(fraction * len(pool))))
    n = min(n, len(pool))
    idx = rng.choice(len(pool), size=n, replace=False)
    return [pool[i] for i in sorted(idx)]


def disjoint_partition(trajectories: list[str], group: dict[str, str], *,
                       fraction: float = SUPPORT_FRACTION,
                       rng: np.random.Generator | None = None) -> tuple[list[str], list[str]]:
    """Split trajectories so that support and test share no ``group`` value.

    ``group`` maps trajectory id -> recording id (or session id).  Returns
    ``(support, test)``; the split is at the group level, so a support
    trajectory never shares a recording with a test trajectory.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    groups: dict[str, list[str]] = {}
    for t in trajectories:
        if t not in group:
            raise KeyError(f"no group key for trajectory {t!r}")
        groups.setdefault(group[t], []).append(t)
    keys = sorted(groups)
    perm = rng.permutation(len(keys))
    n_support = max(1, int(round(fraction * len(trajectories))))
    support: list[str] = []
    for i in perm:
        if len(support) >= n_support:
            break
        support.extend(groups[keys[i]])
    chosen = set(support)
    test = [t for t in trajectories if t not in chosen]
    if not test:
        raise ValueError("disjoint split left no test trajectories")
    shared = {group[t] for t in support} & {group[t] for t in test}
    if shared:
        raise AssertionError("disjoint split leaked a recording into the test set")
    return sorted(support), test


def expand_episodes(trajectories: list[str], episodes_by_trajectory: dict[str, list[str]]) -> list[str]:
    """Expand trajectory ids into all their ``<trajectory>_<style>`` episodes."""
    out: list[str] = []
    for t in trajectories:
        out.extend(episodes_by_trajectory[t])
    return out
