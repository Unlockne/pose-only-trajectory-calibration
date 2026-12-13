"""Contrasts, confidence intervals and the result registry.

Consumes ``counterfactual.json`` (per-episode arrays) and produces
``results.json``: every reported number with its point estimate, interval and
the variant pair it came from.  Nothing is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rcmg.config import ROBOTS
from rcmg.evaluation.bootstrap import Interval, macro_pooled

CONTRASTS = (
    ("rcmg", "zero_data"),            # value of the anchor (full model)
    ("rcmg", "post_hoc_shift"),       # value of training-time factorization
    ("anchor_only", "rcmg"),          # does the residual transfer?
    ("rcmg_without_anchor", "zero_data"),  # factorization without the anchor
)


def _load(out: Path) -> dict:
    path = out / "counterfactual.json"
    if not path.is_file():
        raise RuntimeError(f"{path} missing; run the counterfactual stage first")
    return json.loads(path.read_text(encoding="utf-8"))


def _cells(payload: dict, variant: str, family: str) -> dict[tuple[str, int], list[dict]]:
    cells = {}
    for key, rows in payload.items():
        v, fam, fold, seed = key.split("|")
        if v != variant:
            continue
        cells[(fold, int(seed[1:]))] = rows
    return cells


def paired_diffs(payload: dict, a: str, b: str) -> dict[str, np.ndarray]:
    """Per-robot ``[n_seeds, n_episodes]`` arrays of ``metric(a) - metric(b)``."""
    out = {}
    seeds = sorted({int(k.rsplit("s", 1)[-1]) for k in payload})
    for robot in ROBOTS:
        per_seed = []
        for seed in seeds:
            a_rows = _cells(payload, a, "").get((robot, seed))
            b_rows = _cells(payload, b, "").get((robot, seed))
            if not a_rows or not b_rows:
                break
            ia = {r["episode_id"]: i for i, r in enumerate(a_rows)}
            diffs = [a_rows[ia[r["episode_id"]]]["E_log"] - r["E_log"]
                     for r in b_rows if r["episode_id"] in ia]
            per_seed.append(diffs)
        if per_seed:
            out[robot] = np.asarray(per_seed)
    return out


def run(args) -> dict:
    out = Path(args.out)
    payload = _load(out)
    results: dict[str, dict] = {}
    for a, b in CONTRASTS:
        diffs = paired_diffs(payload, a, b)
        if not diffs:
            continue
        trajs = {r: np.asarray([f"{r}{i}" for i in range(diffs[r].shape[1])]) for r in diffs}
        boot = macro_pooled(diffs, trajs)
        results[f"{a}_minus_{b}"] = {
            "n_seeds": int(next(iter(diffs.values())).shape[0]),
            "macro": boot["macro"].as_dict(),
            "pooled": boot["pooled"].as_dict(),
            "per_robot": {r: float(v.mean()) for r, v in diffs.items()},
            "per_seed": {r: [float(s.mean()) for s in v] for r, v in diffs.items()},
        }
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return {"stage": "stats", "contrasts": list(results)}


def interval_from_dict(d: dict) -> Interval:
    return Interval(d["estimate"], d["ci_lo"], d["ci_hi"], d["n_boot"], d["seed"])
