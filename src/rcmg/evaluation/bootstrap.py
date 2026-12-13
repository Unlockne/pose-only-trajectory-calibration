"""Paired two-level cluster bootstrap.

Resampling hierarchy, as pre-registered:

1. **seeds** (training runs) - one draw of the three seeds per bootstrap sample,
   shared across robots so that the pairing is preserved;
2. **clusters** (trajectories) within each robot - resampled with replacement.

The statistic is the mean over the drawn seeds of the cluster-mean difference,
aggregated across robots either with equal robot weight (Macro-5) or with
episode weight (Pooled).  Intervals are percentile intervals and are **not**
adjusted for multiplicity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcmg.config import BOOTSTRAP_SEED, CI_LEVEL, N_BOOTSTRAP


@dataclass(frozen=True)
class Interval:
    estimate: float
    lo: float
    hi: float
    n_boot: int
    seed: int

    def as_dict(self) -> dict:
        return {"estimate": self.estimate, "ci_lo": self.lo, "ci_hi": self.hi,
                "n_boot": self.n_boot, "seed": self.seed}


def _cluster_index(clusters: np.ndarray) -> tuple[np.ndarray, int]:
    _, inv = np.unique(clusters, return_inverse=True)
    return inv, int(inv.max()) + 1


def _per_seed_sums(values: np.ndarray, inv: np.ndarray, n_clusters: int) -> np.ndarray:
    """Cluster sums for every seed: shape ``[n_seeds, n_clusters]``."""
    d = np.atleast_2d(np.asarray(values, dtype=np.float64))
    return np.stack([np.bincount(inv, weights=d[s], minlength=n_clusters)
                     for s in range(d.shape[0])])


def two_level_interval(diffs_by_seed: np.ndarray, trajectory_ids: np.ndarray, *,
                       n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED,
                       ci: float = CI_LEVEL) -> Interval:
    """Paired interval for one robot.

    ``diffs_by_seed`` has shape ``[n_seeds, n_episodes]``; entry ``[s, i]`` is the
    per-episode difference of seed ``s`` on episode ``i``.
    """
    d = np.atleast_2d(np.asarray(diffs_by_seed, dtype=np.float64))
    n_seeds, n_eps = d.shape
    if len(trajectory_ids) != n_eps:
        raise ValueError("trajectory_ids must have one entry per episode")
    rng = np.random.default_rng(seed)
    inv, n_clusters = _cluster_index(np.asarray(trajectory_ids))
    sums = _per_seed_sums(d, inv, n_clusters)
    counts = np.bincount(inv).astype(np.float64)

    estimate = float(d.mean())
    draws = np.empty(n_boot)
    for b in range(n_boot):
        si = rng.integers(0, n_seeds, size=n_seeds)
        ti = rng.integers(0, n_clusters, size=n_clusters)
        num = sums[np.ix_(si, ti)].mean(axis=0).sum()
        den = counts[ti].sum()
        draws[b] = num / den
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha])
    return Interval(estimate=estimate, lo=float(lo), hi=float(hi), n_boot=n_boot, seed=seed)


def macro_pooled(diffs_by_robot: dict[str, np.ndarray],
                 trajectories_by_robot: dict[str, np.ndarray], *,
                 n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED,
                 ci: float = CI_LEVEL) -> dict[str, Interval]:
    """Macro-5 and Pooled intervals, sharing one seed draw per bootstrap sample."""
    robots = list(diffs_by_robot)
    stats = {}
    for r in robots:
        inv, k = _cluster_index(np.asarray(trajectories_by_robot[r]))
        stats[r] = (_per_seed_sums(np.atleast_2d(diffs_by_robot[r]), inv, k),
                    np.bincount(inv).astype(np.float64))
    n_seeds = np.atleast_2d(diffs_by_robot[robots[0]]).shape[0]
    rng = np.random.default_rng(seed)
    macro = np.empty(n_boot)
    pooled = np.empty(n_boot)
    n_eps = {r: np.atleast_2d(diffs_by_robot[r]).shape[1] for r in robots}
    for b in range(n_boot):
        si = rng.integers(0, n_seeds, size=n_seeds)
        per_robot, num, den = [], 0.0, 0.0
        for r in robots:
            sums, counts = stats[r]
            ti = rng.integers(0, sums.shape[1], size=sums.shape[1])
            n = sums[np.ix_(si, ti)].mean(axis=0).sum()
            d = counts[ti].sum()
            per_robot.append(n / d)
            num += (n / d) * n_eps[r]
            den += n_eps[r]
        macro[b] = float(np.mean(per_robot))
        pooled[b] = num / den
    alpha = (1.0 - ci) / 2.0
    est_macro = float(np.mean([np.atleast_2d(v).mean() for v in diffs_by_robot.values()]))
    est_pooled = float(sum(np.atleast_2d(v).mean() * n_eps[r] for r, v in diffs_by_robot.items())
                       / sum(n_eps.values()))
    lo_m, hi_m = np.quantile(macro, [alpha, 1.0 - alpha])
    lo_p, hi_p = np.quantile(pooled, [alpha, 1.0 - alpha])
    return {
        "macro": Interval(est_macro, float(lo_m), float(hi_m), n_boot, seed),
        "pooled": Interval(est_pooled, float(lo_p), float(hi_p), n_boot, seed),
    }


def per_seed_means(diffs_by_seed: np.ndarray) -> list[float]:
    """Per-seed point estimates, reported so that seed variability is visible."""
    return [float(np.atleast_1d(d).mean()) for d in np.atleast_2d(diffs_by_seed)]
