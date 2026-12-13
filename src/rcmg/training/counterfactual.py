"""Counterfactual variants built from saved predictions (no retraining, no re-scoring of shapes).

Two comparison modes, as defined in :mod:`rcmg.evaluation.decode`:

``LENGTH_ONLY``
    within a model family the shape and step count are held fixed, so a contrast
    isolates the predicted length;
``FULL``
    cross-family contrasts let each model use its own decode.

Every variant below is a *definition*; the numbers are produced by
:mod:`rcmg.reproduction.stats`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rcmg.evaluation.decode import Mode, decode_curve
from rcmg.evaluation.metrics import score_actions, symmetric_log_length_error

VARIANTS = ("zero_data", "rcmg_without_anchor", "post_hoc_shift", "anchor_only",
            "privileged_recenter", "rcmg")


@dataclass
class EpisodeRecord:
    episode_id: str
    position: np.ndarray
    yaw: np.ndarray
    true_length: float
    split: str


def _load_reference(data_root: Path, manifest: list[dict]) -> dict[str, EpisodeRecord]:
    from rcmg.data.lcvn import load_traj  # noqa: PLC0415

    out = {}
    for r in manifest:
        meta = load_traj(data_root / r["split"] / r["episode_id"] / "traj_data.pkl")
        out[r["episode_id"]] = EpisodeRecord(r["episode_id"], np.asarray(meta["position"]),
                                             np.asarray(meta["yaw"]), r["path_len_m"], r["split"])
    return out


def build_variant(name: str, *, delta: np.ndarray, U: np.ndarray, steps: np.ndarray,
                  mu_r: float, mu_glob: float, recenter: float = 0.0) -> np.ndarray:
    """Log2 length of one variant, episode by episode."""
    if name == "zero_data":
        return mu_glob + delta
    if name == "rcmg_without_anchor":
        return mu_glob + delta
    if name == "post_hoc_shift":
        return mu_r + delta
    if name == "anchor_only":
        return np.full_like(delta, mu_r)
    if name == "privileged_recenter":
        return mu_r + delta - recenter
    if name == "rcmg":
        return mu_r + delta
    raise ValueError(f"unknown variant {name!r}")


def run(args) -> dict:
    """Score every variant on every held-out episode and save per-episode arrays."""
    out = Path(args.out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    refs = _load_reference(Path(args.data), manifest)
    rows = {}
    for path in sorted((out / "predictions").glob("*.npz")):
        arm, fold_name, seed = path.stem.split("_")
        seed = int(seed.lstrip("s"))
        if arm not in ("none", "rcmg"):
            continue
        z = np.load(path)
        eps = [str(e) for e in z["episode_ids"]]
        mu_pose = float(z["mu_pose"]) if "mu_pose" in z.files else float(z["mu_r"])
        mu_r, mu_glob = mu_pose, float(z["mu_glob"])
        delta, U, steps = z["delta_log2"], z["U_pick"], z["T_hat"]
        recenter = float(np.median(delta)) if arm == "none" else 0.0
        family = "rcmg" if arm == "rcmg" else "zero_data"
        for variant in VARIANTS:
            if variant == "post_hoc_shift" and arm != "none":
                continue
            if variant in ("rcmg", "rcmg_without_anchor") and arm != "rcmg":
                continue
            if variant in ("zero_data", "anchor_only", "privileged_recenter") and arm != "none":
                continue
            log2_len = build_variant(variant, delta=delta, U=U, steps=steps,
                                     mu_r=mu_r, mu_glob=mu_glob, recenter=recenter)
            for ep, l2, u, t in zip(eps, log2_len, U, steps):
                ref = refs[ep]
                actions = decode_curve(u, float(l2), int(t))
                sc = score_actions(ref.position, ref.yaw, actions, ep)
                rows.setdefault((variant, family, fold_name, seed), []).append(
                    {"episode_id": ep, "E_log": symmetric_log_length_error([2.0 ** l2], [ref.true_length]),
                     "score": sc["score"], "trajectory_id": sc["trajectory_id"]})
    payload = {f"{v}|{f}|{fold}|s{seed}": r for (v, f, fold, seed), r in rows.items()}
    (out / "counterfactual.json").write_text(json.dumps(payload), encoding="utf-8")
    return {"stage": "counterfactual", "cells": len(payload)}
