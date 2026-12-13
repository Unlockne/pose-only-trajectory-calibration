"""Canonical experimental protocol for the RCMG paper.

This module is the single source of truth for every constant that appears in the
paper's protocol.  Nothing in ``src/rcmg`` may hard-code a fold, a fraction, a
seed, a bin edge or a clamp: it imports it from here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------- robots
#: Canonical robot order.  The string is the internal key used by the dataset
#: loader (it follows LCVN's release-code naming, ``sacson`` = HuRoN platform).
ROBOTS: tuple[str, ...] = ("tartandrive", "scand", "stanford", "recon", "sacson")

#: Display names used in the paper.
DISPLAY: dict[str, str] = {
    "tartandrive": "TartanDrive",
    "scand": "SCAND",
    "stanford": "GoStanford",
    "recon": "RECON",
    "sacson": "SACSoN",
}

#: LCVN split in which each robot's trajectories live.
SPLIT_OF: dict[str, str] = {
    "tartandrive": "val_unseen",
    "scand": "train",
    "stanford": "train",
    "recon": "train",
    "sacson": "train",
}

# --------------------------------------------------------------------------- folds
#: TartanDrive is never a training robot: Fold 1 trains on the four ``train``
#: platforms, Folds 2-5 on the remaining three.
FOLDS: dict[str, tuple[str, ...]] = {
    "tartandrive": ("stanford", "sacson", "recon", "scand"),
    "scand": ("stanford", "sacson", "recon"),
    "stanford": ("scand", "sacson", "recon"),
    "recon": ("scand", "stanford", "sacson"),
    "sacson": ("scand", "stanford", "recon"),
}

#: Curated in-domain development sets, excluded from training so that they can
#: serve as the positive control of the residual analysis.
DEV_SPLITS: tuple[str, ...] = ("dev_core", "dev_tail")

# --------------------------------------------------------------------------- support
#: Canonical protocol: the first 5% of the robot's trajectories, taken from the
#: support pool.  For the four ``train`` robots the pool is 25% of the robot, so
#: 5% of the robot is 20% of the pool; TartanDrive's pool is half of
#: ``val_unseen``, so 5% of the pool is 2.5% of the split (38 of 750).
SUPPORT_FRACTION: float = 0.05
SUPPORT_FRAC_OF_POOL: dict[str, float] = {
    "tartandrive": 0.05,
    "scand": 0.20,
    "stanford": 0.20,
    "recon": 0.20,
    "sacson": 0.20,
}
#: The support pool is a disjoint quarter of the held-out robot (half for
#: TartanDrive, which only has ``val_unseen``).  The canonical 5% is taken from
#: inside this pool, hence 20% of it for the four ``train`` robots.
POOL_FRACTION: dict[str, float] = {
    "tartandrive": 0.50,
    "scand": 0.25,
    "stanford": 0.25,
    "recon": 0.25,
    "sacson": 0.25,
}
POOL_SEED: int = 42          # folds 2-5
VAL_UNSEEN_HALF_SEED: int = 0  # TartanDrive A/B halves
MIN_SUPPORT_TRAJECTORIES: int = 8

#: Robustness analyses (secondary; never presented as the primary protocol).
RANDOM_SUPPORT_DRAWS: int = 200
DISJOINT_SPLITS: int = 20
DISJOINT_DRAWS: int = 50

# --------------------------------------------------------------------------- target
#: Shape resampling: 16 equal arc-length stations.
N_STATIONS: int = 16
#: Length bins for the learned relative residual.
N_LENGTH_BINS: int = 49
DL_MIN: float = -3.0
DL_MAX: float = 3.0
#: Step-count head range.
MAX_STEPS: int = 40
#: LCVN's CodaBench step clamp (metres per step).
SAFE_STEP: float = 2.40
#: Episodes shorter than this are excluded from the symmetric length metric.
MIN_LENGTH_M: float = 0.10

# --------------------------------------------------------------------------- training
SEEDS: tuple[int, ...] = (0, 1, 2)
EPOCHS: int = 12
BATCH_SIZE: int = 128
LR_TEXT: float = 5e-5
LR_HEAD: float = 1e-3
WEIGHT_DECAY: float = 0.01
GRAD_CLIP: float = 1.0
FLIP_PROB: float = 0.5
N_MANEUVERS: int = 6
K_SUB: int = 2

# --------------------------------------------------------------------------- stats
N_BOOTSTRAP: int = 2000
CI_LEVEL: float = 0.95
BOOTSTRAP_SEED: int = 2026


@dataclass(frozen=True)
class Protocol:
    """Immutable snapshot of the canonical protocol, written to every run."""

    support_fraction: float = SUPPORT_FRACTION
    pool_fraction: dict[str, float] = field(default_factory=lambda: dict(POOL_FRACTION))
    seeds: tuple[int, ...] = SEEDS
    n_stations: int = N_STATIONS
    n_length_bins: int = N_LENGTH_BINS
    safe_step: float = SAFE_STEP
    min_length_m: float = MIN_LENGTH_M
    n_bootstrap: int = N_BOOTSTRAP

    def as_dict(self) -> dict:
        return {
            "support_fraction": self.support_fraction,
            "pool_fraction": self.pool_fraction,
            "seeds": list(self.seeds),
            "n_stations": self.n_stations,
            "n_length_bins": self.n_length_bins,
            "safe_step": self.safe_step,
            "min_length_m": self.min_length_m,
            "n_bootstrap": self.n_bootstrap,
            "folds": {k: list(v) for k, v in FOLDS.items()},
        }


def length_bins() -> list[float]:
    """Bin centres of the 49 length bins (metres, log2)."""
    step = (DL_MAX - DL_MIN) / (N_LENGTH_BINS - 1)
    return [DL_MIN + i * step for i in range(N_LENGTH_BINS)]


DL_STEP: float = (DL_MAX - DL_MIN) / (N_LENGTH_BINS - 1)  # 0.125
