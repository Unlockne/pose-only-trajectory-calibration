"""Stage runner: every stage either produces verified artefacts or refuses to run.

The pipeline is linear and explicit.  A stage that needs the dataset, the GPU or
the pretrained weights calls the doctor first and raises ``Blocked`` with the
exact unmet prerequisite instead of producing a partial or fabricated output.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from rcmg.anchors import metadata_anchor, pose_anchor
from rcmg.config import MIN_LENGTH_M, N_STATIONS, ROBOTS, SEEDS, Protocol
from rcmg.data.folds import assert_disjoint, build_all_folds
from rcmg.data.lengths import factorise
from rcmg.data.maneuvers import classify_maneuver_from_u
from rcmg.data.lcvn import load_traj, poses_from_global
from rcmg.data.manifest import build_manifest, load_manifest, write_manifest
from rcmg.evaluation.bootstrap import macro_pooled, per_seed_means
from rcmg.evaluation.decode import decode_curve
from rcmg.evaluation.metrics import score_actions, symmetric_log_length_error
from rcmg.reproduction import doctor
from rcmg.reproduction.synthetic import make_synthetic_dataset


class Blocked(RuntimeError):
    """A stage cannot run because a documented prerequisite is missing."""


def _require(checks, stage: str) -> None:
    bad = [c for c in checks if c.status != doctor.OK]
    if bad:
        raise Blocked(f"stage {stage!r} blocked by {len(bad)} unmet prerequisite(s):\n"
                      + doctor.format_report(bad))


# --------------------------------------------------------------------------- data stages
def stage_doctor(args) -> dict:
    checks = doctor.run_doctor(args.data, args.out, require_gpu=not args.cpu_ok)
    print(doctor.format_report(checks))
    return {"stage": "doctor",
            "blocked": any(c.status != doctor.OK for c in checks),
            "checks": [c.as_dict() for c in checks]}


def stage_manifest(args) -> dict:
    _require(doctor.check_dataset(args.data), "manifest")
    rows = build_manifest(args.data, workers=getattr(args, "workers", 1))
    out = write_manifest(rows, args.out / "manifest.json")
    per_robot = {r: sum(1 for x in rows if x["source"] == r) for r in ROBOTS}
    print(f"[manifest] {len(rows)} episodes -> {out}")
    print(f"[manifest] per robot: {per_robot}")
    return {"stage": "manifest", "n_episodes": len(rows), "per_robot": per_robot, "path": str(out)}


def _target_task(task: tuple[str, dict]) -> dict:
    meta = load_traj(Path(task[0]))
    U, L, T = factorise(poses_from_global(meta["position"], meta["yaw"]), n=N_STATIONS)
    r = task[1]
    return {"episode_id": r["episode_id"], "L_m": L, "T": T, "U": U.tolist(),
            "source": r["source"], "split": r["split"],
            "instruction": str(meta["instruction"]),
            "maneuver": int(classify_maneuver_from_u(U)[0])}


def stage_targets(args) -> dict:
    """Per-episode (U, L, T) in metres: the only geometric input to training."""
    manifest = load_manifest(args.out / "manifest.json")
    tasks = [(str(args.data / r["split"] / r["episode_id"] / "traj_data.pkl"), r) for r in manifest]
    workers = max(1, getattr(args, "workers", 1))
    if workers == 1:
        rows = [_target_task(t) for t in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415

        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_target_task, tasks, chunksize=max(1, len(tasks) // (workers * 8))))
    below = sum(1 for r in rows if r["L_m"] < MIN_LENGTH_M)
    out = args.out / "targets.json"
    out.write_text(json.dumps(rows), encoding="utf-8")
    print(f"[targets] {len(rows)} episodes ({below} below {MIN_LENGTH_M} m) -> {out}")
    return {"stage": "targets", "n": len(rows), "below_min_length": below}


def stage_folds(args) -> dict:
    manifest = load_manifest(args.out / "manifest.json")
    folds = build_all_folds(manifest)
    for f in folds.values():
        assert_disjoint(f)
    counts = {k: v.counts() for k, v in folds.items()}
    (args.out / "folds.json").write_text(
        json.dumps({k: v.as_dict() for k, v in folds.items()}), encoding="utf-8")
    (args.out / "fold_counts.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    for k, v in counts.items():
        print(f"[folds] {k:<12} train={len(v['train_robots'])} support={v['support_trajectories']:4d} "
              f"test={v['test_trajectories']:5d} eps={v['test_episodes']:6d}")
    return {"stage": "folds", "folds": counts}


# --------------------------------------------------------------------------- compute stages
def stage_tokens(args) -> dict:
    from rcmg.reproduction import tokens  # noqa: PLC0415

    return tokens.run(args)


def stage_cache(args) -> dict:
    from rcmg.reproduction import cache  # noqa: PLC0415

    return cache.run(args)


def stage_train(args) -> dict:
    _require(doctor.run_doctor(args.data, args.out, require_gpu=True), "train")
    from rcmg.training import train  # noqa: PLC0415  (imports torch)

    return train.run(args)


def stage_evaluate(args) -> dict:
    from rcmg.training import evaluate  # noqa: PLC0415

    return evaluate.run(args)


def stage_counterfactual(args) -> dict:
    from rcmg.training import counterfactual  # noqa: PLC0415

    return counterfactual.run(args)


def stage_stats(args) -> dict:
    from rcmg.reproduction import stats  # noqa: PLC0415

    return stats.run(args)


def stage_tables(args) -> dict:
    from rcmg.reproduction import tables  # noqa: PLC0415

    return tables.run(args)


# --------------------------------------------------------------------------- smoke
def _straight_shape(n: int = N_STATIONS) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)
    return np.stack([s, np.zeros(n), np.zeros(n)], axis=1).astype(np.float32)


def stage_smoke(args) -> dict:
    """End-to-end check of the scientific machinery on a synthetic LCVN-shaped tree.

    Exercises manifest -> folds -> support -> anchors -> decode -> official score
    -> symmetric error -> paired bootstrap -> CSV.  The predictor is anchor-only
    (no network), so this verifies the *pipeline*, not any paper number.
    """
    root = args.out / "synthetic"
    make_synthetic_dataset(root, n_trajectories=args.smoke_trajectories, seed=0)
    manifest = build_manifest(root)
    folds = build_all_folds(manifest)
    for f in folds.values():
        assert_disjoint(f)
    by_ep = {r["episode_id"]: r for r in manifest}
    by_traj = {r["trajectory_id"]: r for r in manifest}
    shape = _straight_shape()

    diffs, trajs, table = {}, {}, []
    for robot, fold in folds.items():
        sup = np.array([by_traj[t]["path_len_m"] for t in fold.support_trajectories])
        mu_pose = pose_anchor(sup)
        train_rows = [r for r in manifest if r["source"] in fold.train_robots]
        tr_len = np.array([r["path_len_m"] for r in train_rows])
        tr_steps = np.array([r["t_actions"] for r in train_rows])
        mu_global = pose_anchor(tr_len)  # zero-data analogue: one global anchor
        mu_meta = metadata_anchor(tr_len, tr_steps, offset_c=float(np.median(np.log2(tr_len))))

        d, tids, elog_pose, elog_zero, score_pose, n_scored = [], [], [], [], [], 0
        for ep in fold.test_episodes:
            row = by_ep[ep]
            if row["path_len_m"] < MIN_LENGTH_M:
                continue
            meta = load_traj(root / row["split"] / ep / "traj_data.pkl")
            true_len = row["path_len_m"]
            for name, anchor in (("pose", mu_pose), ("global", mu_global)):
                actions = decode_curve(shape, anchor, int(row["t_actions"]))
                sc = score_actions(meta["position"], meta["yaw"], actions, ep)["score"]
                if name == "pose":
                    e_pose = symmetric_log_length_error([2.0 ** anchor], [true_len])
                    score_pose.append(sc)
                else:
                    e_zero = symmetric_log_length_error([2.0 ** anchor], [true_len])
            d.append(e_zero - e_pose)   # positive: the pose anchor has lower error
            tids.append(row["trajectory_id"])
            elog_pose.append(e_pose)
            elog_zero.append(e_zero)
            n_scored += 1
        diffs[robot] = np.asarray(d)[None, :]
        trajs[robot] = np.asarray(tids)
        table.append({
            "robot": robot,
            "n_support": len(fold.support_trajectories),
            "n_scored": n_scored,
            "mu_pose": round(mu_pose, 4),
            "mu_global": round(mu_global, 4),
            "mu_metadata": round(mu_meta, 4),
            "E_log_anchor_only": round(float(np.mean(elog_pose)), 4),
            "E_log_global_anchor": round(float(np.mean(elog_zero)), 4),
            "mean_score_anchor_only": round(float(np.mean(score_pose)), 3),
        })

    boot = macro_pooled(diffs, trajs)
    out_csv = args.out / "smoke_table.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    summary = {
        "stage": "smoke",
        "status": "pipeline verified end-to-end on synthetic data",
        "note": "verifies code paths only; not a reproduction of any paper number",
        "table": str(out_csv),
        "macro": boot["macro"].as_dict(),
        "pooled": boot["pooled"].as_dict(),
        "per_robot_delta": {r: float(v.mean()) for r, v in diffs.items()},
    }
    (args.out / "smoke_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[smoke] wrote {out_csv}")
    print(f"[smoke] macro delta (E_zero - E_pose) = {boot['macro'].estimate:+.4f} "
          f"[{boot['macro'].lo:+.4f}, {boot['macro'].hi:+.4f}]")
    return summary


STAGES = {
    "doctor": stage_doctor,
    "manifest": stage_manifest,
    "targets": stage_targets,
    "folds": stage_folds,
    "tokens": stage_tokens,
    "cache": stage_cache,
    "train": stage_train,
    "evaluate": stage_evaluate,
    "counterfactual": stage_counterfactual,
    "stats": stage_stats,
    "tables": stage_tables,
    "smoke": stage_smoke,
}

ORDER = ("doctor", "manifest", "targets", "folds", "tokens", "cache", "train", "evaluate",
         "counterfactual", "stats", "tables")


def run(stage: str, args) -> dict:
    if stage != "all":
        return STAGES[stage](args)
    results = {}
    for name in ORDER:
        print(f"\n=== stage {name} ===")
        results[name] = STAGES[name](args)
    return results


def write_run_record(args, payload: dict) -> Path:
    record = {
        "protocol": Protocol().as_dict(),
        "seeds": list(SEEDS),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "result": payload,
    }
    path = args.out / "run_record.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return path
