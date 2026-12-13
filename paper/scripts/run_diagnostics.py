#!/usr/bin/env python3
"""Offline CPU Diagnostics and Mechanism Analysis Script.

Executes six reproducible checks from saved prediction archives and target pose logs
without test-set leakage:
  1. Prediction archive integrity & anchor recomputation parity (45 files)
  2. Deterministic qualitative trajectory selection & RGB frame export (3 cases)
  3. Residual error analysis across target, maneuver, length-tercile, and style strata
  4. Support-budget sensitivity sweep (1% to 100% of support pool, 200 draws)
  5. Task-composition stability of robot-specific anchor mu_r (maneuver & horizon shifts)
  6. Metadata 5% inference-only counterfactual (with paired 2-level cluster bootstrap CIs)

Read-only on prediction archives & LCVN directories; prints JSON payload to stdout.
Configure paths via RCMG_RUNS_DIR, RCMG_PROTO_DIR, and RCMG_LCVN_DIR if needed.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

import numpy as np

RUNS_DIR = Path(os.environ.get("RCMG_RUNS_DIR", "runs/experiment"))
PROTO_DIR = Path(os.environ.get("RCMG_PROTO_DIR", "configs/splits"))
LCVN_DIR = Path(os.environ.get("RCMG_LCVN_DIR", "data/lcvn"))

FOLD_MAP = [
    ("fold1_tartandrive", "tartandrive"),
    ("fold2_scand", "scand"),
    ("fold3_stanford", "stanford"),
    ("fold4_recon", "recon"),
    ("fold5_sacson", "sacson"),
]
ARMS = ("none", "rcmg", "metadata")
SEEDS = (0, 1, 2)
MIN_L = 0.10
EPS_L = 1e-3
MANEUVER_NAMES = {
    0: "straight",
    1: "gentle_left",
    2: "gentle_right",
    3: "sharp_left",
    4: "sharp_right",
    5: "scurve_reversal",
}


def decode_xy(U: np.ndarray, L_m: float) -> list[list[float]]:
    """Decode unit shape U [16, 3] and metric length L_m to planar polyline starting at (0,0)."""
    pts = np.zeros((17, 2), dtype=np.float64)
    pts[1:, 0] = U[:, 0].astype(np.float64) * float(L_m)
    pts[1:, 1] = U[:, 1].astype(np.float64) * float(L_m)
    return [[round(float(x), 4), round(float(y), 4)] for x, y in pts]


def paired_cluster_bootstrap(
    diffs_by_robot_seed: dict[str, np.ndarray],
    traj_ids_by_robot: dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    """Two-level cluster bootstrap matching final_v1_verified.json:
    Level 1: resample seeds with replacement (3 draws from {0,1,2}).
    Level 2: within each target, resample unique trajectories with replacement.
    """
    rng = np.random.default_rng(seed)
    robots = [r for _, r in FOLD_MAP]

    # Pre-index trajectory -> episode indices per robot
    traj_groups = {}
    ep_counts = {}
    for r in robots:
        tids = traj_ids_by_robot[r]
        uniq, inv = np.unique(tids, return_inverse=True)
        # Precompute mean diff per trajectory per seed: shape [3, n_traj] and count per traj
        n_tr = len(uniq)
        counts = np.bincount(inv, minlength=n_tr).astype(np.float64)
        sums = np.zeros((3, n_tr), dtype=np.float64)
        for s in range(3):
            sums[s] = np.bincount(inv, weights=diffs_by_robot_seed[r][s], minlength=n_tr)
        traj_groups[r] = (n_tr, counts, sums)
        ep_counts[r] = float(len(tids))

    # Point estimates
    per_r_est = {}
    for r in robots:
        per_r_est[r] = float(diffs_by_robot_seed[r].mean())
    macro_est = float(np.mean([per_r_est[r] for r in robots]))
    total_eps = sum(ep_counts.values())
    pooled_est = float(sum(per_r_est[r] * ep_counts[r] for r in robots) / total_eps)

    boot_per_r = {r: np.empty(n_boot, dtype=np.float64) for r in robots}
    boot_macro = np.empty(n_boot, dtype=np.float64)
    boot_pooled = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        s_idx = rng.integers(0, 3, size=3)
        r_vals = []
        p_num = 0.0
        p_den = 0.0
        for r in robots:
            n_tr, counts, sums = traj_groups[r]
            t_idx = rng.integers(0, n_tr, size=n_tr)
            # Average over sampled seeds, then weighted mean over sampled trajectories
            s_sum = sums[s_idx][:, t_idx].mean(axis=0).sum()
            c_sum = counts[t_idx].sum()
            val = s_sum / c_sum
            boot_per_r[r][b] = val
            r_vals.append(val)
            p_num += s_sum
            p_den += c_sum
        boot_macro[b] = np.mean(r_vals)
        boot_pooled[b] = p_num / p_den

    def ci(arr: np.ndarray, est: float) -> dict:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {
            "estimate": float(est),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "n_boot": n_boot,
            "seed": seed,
        }

    return {
        "macro5": ci(boot_macro, macro_est),
        "pooled": ci(boot_pooled, pooled_est),
        "per_target": {r: ci(boot_per_r[r], per_r_est[r]) for r in robots},
    }


def main() -> None:
    # Load targets & manifest
    targets_list = json.loads((RUNS_DIR / "targets.json").read_text(encoding="utf-8"))
    targets = {row["episode_id"]: row for row in targets_list}

    manifest_list = json.loads((RUNS_DIR / "manifest.json").read_text(encoding="utf-8"))
    ep_to_traj = {row["episode_id"]: row["trajectory_id"] for row in manifest_list}
    ep_to_style = {row["episode_id"]: int(row.get("style", -1)) for row in manifest_list}
    ep_to_split = {row["episode_id"]: row["split"] for row in manifest_list}

    # Build trajectory -> episode list and one representative episode (all 3 share L_m, T, U, maneuver)
    traj_to_ep: dict[str, str] = {}
    traj_to_eps: dict[str, list[str]] = {}
    for row in manifest_list:
        tid = row["trajectory_id"]
        eid = row["episode_id"]
        if tid not in traj_to_ep:
            traj_to_ep[tid] = eid
        traj_to_eps.setdefault(tid, []).append(eid)

    # Load frozen manifests
    sup_man = json.loads((PROTO_DIR / "manifests" / "support.json").read_text(encoding="utf-8"))
    rcmg_sup_man = json.loads((PROTO_DIR / "manifests" / "rcmg_support.json").read_text(encoding="utf-8"))
    test_man = json.loads((PROTO_DIR / "manifests" / "test.json").read_text(encoding="utf-8"))
    src_man = json.loads((PROTO_DIR / "manifests" / "source_train.json").read_text(encoding="utf-8"))

    # Load all 45 NPZs and run Item 1 integrity checks
    npz_data: dict[tuple[str, str, int], dict] = {}
    integrity = {
        "n_files_expected": 45,
        "n_files_found": 0,
        "nan_or_inf_files": [],
        "leakage_violations": [],
        "episode_alignment_mismatches": [],
        "anchor_recomputation_max_abs_err": 0.0,
        "elog_recomputed": {"per_target": {}, "macro5": {}, "pooled": {}},
        "counterfactual_recomputed": {},
        "folds_checked": {},
    }

    # Precompute c_meta per fold strictly from source_train trajectories (excluding dev_core/dev_tail)
    dev_eps = set()
    dev_dir = LCVN_DIR.parent / "manifests"
    for name in ("train_dev_core.jsonl", "train_dev_tail.jsonl"):
        f = dev_dir / name
        if f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    dev_eps.update(json.loads(line)["episode_ids"])

    c_meta_by_robot: dict[str, float] = {}
    anchors_check: dict[str, dict] = {}

    for fold_id, robot in FOLD_MAP:
        sup_trajs = sup_man["folds"][fold_id]["trajectories"]
        rcmg_trajs = rcmg_sup_man["folds"][fold_id]["trajectories"]
        test_trajs = test_man["folds"][fold_id]["trajectories"]
        test_eps_expected = {e for tid in test_trajs for e in traj_to_eps[tid]}

        # Leakage check
        ov = set(sup_trajs) & set(test_trajs)
        if ov:
            integrity["leakage_violations"].append({"fold": fold_id, "overlap": len(ov)})

        # Compute c_meta strictly from effective source training episodes (matches train.py)
        src_trajs = src_man["folds"][fold_id]["trajectories"]
        src_eps = [e for tid in src_trajs for e in traj_to_eps[tid] if e not in dev_eps]
        by_src_L: dict[str, float] = {}
        by_src_T: dict[str, float] = {}
        for e in src_eps:
            t = targets[e]
            sr = t["source"]
            by_src_L[sr] = by_src_L.get(sr, 0.0) + float(t["L_m"])
            by_src_T[sr] = by_src_T.get(sr, 0.0) + float(t["T"])
        s_bar_src = {sr: by_src_L[sr] / by_src_T[sr] for sr in by_src_L}
        offsets = [
            np.log2(max(float(targets[e]["L_m"]), EPS_L)) - np.log2(s_bar_src[targets[e]["source"]])
            for e in src_eps
        ]
        c_meta = float(np.median(offsets))
        c_meta_by_robot[robot] = c_meta

        # Recompute target anchors on support (25%) and rcmg_support (5%) trajectories
        def _mu_pose(trajs: list[str]) -> float:
            vals = [np.log2(max(float(targets[traj_to_ep[tid]]["L_m"]), EPS_L)) for tid in trajs]
            return float(np.median(vals))

        def _mu_meta(trajs: list[str]) -> float:
            sum_L = sum(float(targets[traj_to_ep[tid]]["L_m"]) for tid in trajs)
            sum_T = sum(float(targets[traj_to_ep[tid]]["T"]) for tid in trajs)
            return float(np.log2(sum_L / sum_T) + c_meta)

        mu_pose_5 = _mu_pose(rcmg_trajs)
        mu_pose_25 = _mu_pose(sup_trajs)
        mu_meta_25 = _mu_meta(sup_trajs)
        mu_meta_5 = _mu_meta(rcmg_trajs)

        anchors_check[robot] = {
            "c_meta": c_meta,
            "mu_pose_5pct": mu_pose_5,
            "mu_pose_25pct": mu_pose_25,
            "mu_meta_25pct": mu_meta_25,
            "mu_meta_5pct": mu_meta_5,
            "n_support_trajs": len(sup_trajs),
            "n_rcmg_support_trajs": len(rcmg_trajs),
            "n_test_trajs": len(test_trajs),
        }

        for arm in ARMS:
            for s in SEEDS:
                p = RUNS_DIR / "predictions" / f"{arm}_{fold_id}_s{s}.npz"
                if not p.is_file():
                    continue
                integrity["n_files_found"] += 1
                d = np.load(p, allow_pickle=True)
                ep_ids = d["episode_ids"].astype(str)
                dl = d["delta_log2"].astype(np.float64)
                U_pick = d["U_pick"].astype(np.float32)
                T_hat = d["T_hat"].astype(np.int64)
                mu_r = float(d["mu_r"].item())
                mu_glob = float(d["mu_glob"].item())
                mu_pose = float(d["mu_pose"].item())

                if not (np.all(np.isfinite(dl)) and np.all(np.isfinite(U_pick)) and np.isfinite(mu_r)):
                    integrity["nan_or_inf_files"].append(p.name)

                # Alignment check against test manifest
                if set(ep_ids.tolist()) != test_eps_expected:
                    # Check if difference is only L < 0.10 or exact
                    extra = len(set(ep_ids.tolist()) - test_eps_expected)
                    missing = len(test_eps_expected - set(ep_ids.tolist()))
                    if extra > 0 or missing > 0:
                        integrity["episode_alignment_mismatches"].append(
                            {"file": p.name, "extra": extra, "missing": missing}
                        )

                # Anchor check against NPZ scalar
                if arm == "rcmg":
                    err = abs(mu_r - mu_pose_5)
                    integrity["anchor_recomputation_max_abs_err"] = max(
                        integrity["anchor_recomputation_max_abs_err"], err
                    )
                elif arm == "metadata":
                    err = abs(mu_r - mu_meta_25)
                    integrity["anchor_recomputation_max_abs_err"] = max(
                        integrity["anchor_recomputation_max_abs_err"], err
                    )

                npz_data[(robot, arm, s)] = {
                    "episode_ids": ep_ids,
                    "delta_log2": dl,
                    "U_pick": U_pick,
                    "T_hat": T_hat,
                    "mu_r": mu_r,
                    "mu_glob": mu_glob,
                    "mu_pose": mu_pose,
                }

        # Verify identical episode ordering across all 9 files in this fold
        ref_ids = npz_data[(robot, "rcmg", 0)]["episode_ids"]
        for arm in ARMS:
            for s in SEEDS:
                assert np.array_equal(npz_data[(robot, arm, s)]["episode_ids"], ref_ids), (
                    f"Order mismatch in {robot} {arm} s{s}"
                )

        # Build GT arrays aligned with ref_ids
        gt_L = np.array([float(targets[e]["L_m"]) for e in ref_ids], dtype=np.float64)
        mask = gt_L >= MIN_L
        integrity["folds_checked"][robot] = {
            "n_total_test_eps": int(len(ref_ids)),
            "n_eval_eps_ge_010m": int(mask.sum()),
            "n_filtered_short": int((~mask).sum()),
            "zero_support_test_overlap": len(ov) == 0,
        }

    # Precompute aligned masked arrays per robot
    aligned = {}
    for _, robot in FOLD_MAP:
        ref_ids = npz_data[(robot, "rcmg", 0)]["episode_ids"]
        gt_L = np.array([float(targets[e]["L_m"]) for e in ref_ids], dtype=np.float64)
        mask = gt_L >= MIN_L
        ep_ids = ref_ids[mask]
        L_eval = gt_L[mask]
        log2_L = np.log2(L_eval)
        man = np.array([int(targets[e]["maneuver"]) for e in ep_ids], dtype=np.int64)
        T_gt = np.array([int(targets[e]["T"]) for e in ep_ids], dtype=np.int64)
        tids = np.array([ep_to_traj[e] for e in ep_ids])
        styles = np.array([ep_to_style[e] for e in ep_ids], dtype=np.int64)

        dl_none = np.stack([npz_data[(robot, "none", s)]["delta_log2"][mask] for s in SEEDS])
        dl_rcmg = np.stack([npz_data[(robot, "rcmg", s)]["delta_log2"][mask] for s in SEEDS])
        dl_meta = np.stack([npz_data[(robot, "metadata", s)]["delta_log2"][mask] for s in SEEDS])

        aligned[robot] = {
            "episode_ids": ep_ids,
            "traj_ids": tids,
            "L_m": L_eval,
            "log2_L": log2_L,
            "maneuver": man,
            "T_gt": T_gt,
            "style": styles,
            "mask": mask,
            "dl_none": dl_none,
            "dl_rcmg": dl_rcmg,
            "dl_meta": dl_meta,
            "mu_glob": npz_data[(robot, "none", 0)]["mu_r"],
            "mu_pose_5": npz_data[(robot, "rcmg", 0)]["mu_r"],
            "mu_meta_25": npz_data[(robot, "metadata", 0)]["mu_r"],
            "mu_meta_5": anchors_check[robot]["mu_meta_5pct"],
            "mu_pose_25": anchors_check[robot]["mu_pose_25pct"],
        }

    robots = [r for _, r in FOLD_MAP]

    # Recompute core & counterfactual E_log to verify parity with primary_results.json
    def eval_variant(pred_fn):
        per_r = {}
        total_w = 0.0
        pooled_sum = 0.0
        for r in robots:
            a = aligned[r]
            errs = pred_fn(a)  # [3, N]
            seed_means = errs.mean(axis=1)
            per_r[r] = {"mean": float(seed_means.mean()), "sd": float(seed_means.std(ddof=0))}
            n = float(len(a["log2_L"]))
            total_w += n
            pooled_sum += float(seed_means.mean()) * n
        return {
            "per_target": per_r,
            "macro5": float(np.mean([per_r[r]["mean"] for r in robots])),
            "pooled": float(pooled_sum / total_w),
        }

    integrity["elog_recomputed"] = {
        "none": eval_variant(lambda a: np.abs((a["mu_glob"] + a["dl_none"]) - a["log2_L"])),
        "rcmg": eval_variant(lambda a: np.abs((a["mu_pose_5"] + a["dl_rcmg"]) - a["log2_L"])),
        "metadata": eval_variant(lambda a: np.abs((a["mu_meta_25"] + a["dl_meta"]) - a["log2_L"])),
        "posthoc": eval_variant(lambda a: np.abs((a["mu_pose_5"] + a["dl_none"]) - a["log2_L"])),
        "anchor_only": eval_variant(lambda a: np.abs(a["mu_pose_5"] - a["log2_L"])[None, :].repeat(3, axis=0)),
        "meta_anchor_only": eval_variant(lambda a: np.abs(a["mu_meta_25"] - a["log2_L"])[None, :].repeat(3, axis=0)),
    }

    # =========================================================================
    # ITEM 6: Metadata 5% inference-only counterfactual (+ paired bootstrap CIs)
    # =========================================================================
    meta5_res = eval_variant(lambda a: np.abs((a["mu_meta_5"] + a["dl_meta"]) - a["log2_L"]))
    meta5_anc_res = eval_variant(lambda a: np.abs(a["mu_meta_5"] - a["log2_L"])[None, :].repeat(3, axis=0))

    # Signed bias & overshoot for metadata 5% CF vs metadata 25% vs rcmg 5%
    meta5_bias = {}
    for r in robots:
        a = aligned[r]
        e_m5 = (a["mu_meta_5"] + a["dl_meta"]) - a["log2_L"]
        e_m25 = (a["mu_meta_25"] + a["dl_meta"]) - a["log2_L"]
        e_rc = (a["mu_pose_5"] + a["dl_rcmg"]) - a["log2_L"]
        meta5_bias[r] = {
            "delta_mu_meta_5_minus_25": float(a["mu_meta_5"] - a["mu_meta_25"]),
            "meta5_bias": float(e_m5.mean()),
            "meta25_bias": float(e_m25.mean()),
            "rcmg_bias": float(e_rc.mean()),
            "meta5_P_gt_0": float((e_m5 > 0).mean()),
            "meta5_P_gt_05": float((e_m5 > 0.5).mean()),
            "meta5_P_gt_10": float((e_m5 > 1.0).mean()),
            "meta25_P_gt_10": float((e_m25 > 1.0).mean()),
            "rcmg_P_gt_10": float((e_rc > 1.0).mean()),
        }

    # Paired bootstrap contrasts
    traj_ids_map = {r: aligned[r]["traj_ids"] for r in robots}
    diff_rcmg_minus_meta5 = {
        r: np.abs((aligned[r]["mu_pose_5"] + aligned[r]["dl_rcmg"]) - aligned[r]["log2_L"])
        - np.abs((aligned[r]["mu_meta_5"] + aligned[r]["dl_meta"]) - aligned[r]["log2_L"])
        for r in robots
    }
    diff_meta5_minus_meta25 = {
        r: np.abs((aligned[r]["mu_meta_5"] + aligned[r]["dl_meta"]) - aligned[r]["log2_L"])
        - np.abs((aligned[r]["mu_meta_25"] + aligned[r]["dl_meta"]) - aligned[r]["log2_L"])
        for r in robots
    }
    diff_anc5_minus_meta5anc = {
        r: (
            np.abs(aligned[r]["mu_pose_5"] - aligned[r]["log2_L"])
            - np.abs(aligned[r]["mu_meta_5"] - aligned[r]["log2_L"])
        )[None, :].repeat(3, axis=0)
        for r in robots
    }

    metadata_5pct_cf = {
        "metadata_cf_5pct_elog": meta5_res,
        "meta_anchor_only_5pct_elog": meta5_anc_res,
        "signed_bias_and_overshoot": meta5_bias,
        "bootstrap_rcmg_minus_meta5cf": paired_cluster_bootstrap(diff_rcmg_minus_meta5, traj_ids_map),
        "bootstrap_meta5cf_minus_meta25": paired_cluster_bootstrap(diff_meta5_minus_meta25, traj_ids_map),
        "bootstrap_anchor5_minus_meta5anchor": paired_cluster_bootstrap(diff_anc5_minus_meta5anc, traj_ids_map),
    }

    # =========================================================================
    # ITEM 3: Residual error analysis across target, maneuver, tercile, style
    # =========================================================================
    residual_analysis = {
        "per_target": {},
        "by_maneuver_macro5": {},
        "by_length_tercile_macro5": {},
        "by_style_macro5": {},
        "pooled_summary": {},
    }

    def _stats_block(dl_pred: np.ndarray, dl_true: np.ndarray) -> dict:
        """dl_pred: [3, M], dl_true: [M]"""
        M = len(dl_true)
        if M == 0:
            return {"n": 0}
        e_raf = np.abs(dl_pred - dl_true[None, :])
        e_anc = np.abs(dl_true)[None, :].repeat(3, axis=0)
        diff = e_raf - e_anc  # >0 means RAF worse than anchor-only
        # Correlations per seed then averaged
        rs, r2s = [], []
        var_true = float(np.var(dl_true))
        for s in range(3):
            if M > 2 and np.std(dl_pred[s]) > 1e-12 and np.std(dl_true) > 1e-12:
                rs.append(float(np.corrcoef(dl_pred[s], dl_true)[0, 1]))
            else:
                rs.append(float("nan"))
            mse = float(np.mean((dl_pred[s] - dl_true) ** 2))
            r2s.append(1.0 - mse / var_true if var_true > 1e-12 else float("nan"))
        sign_agree = float(np.mean(np.sign(dl_pred) == np.sign(dl_true[None, :])))
        win_rate = float(np.mean(e_raf < e_anc))
        return {
            "n_episodes": int(M),
            "true_delta_mean": float(np.mean(dl_true)),
            "true_delta_sd": float(np.std(dl_true)),
            "pred_delta_mean": float(np.mean(dl_pred)),
            "pred_delta_sd": float(np.std(dl_pred)),
            "pred_delta_abs_mean": float(np.mean(np.abs(dl_pred))),
            "raf_elog": float(e_raf.mean()),
            "anchor_only_elog": float(e_anc.mean()),
            "delta_elog_raf_minus_anchor": float(diff.mean()),
            "pearson_r_mean_seeds": float(np.nanmean(rs)),
            "r2_mean_seeds": float(np.nanmean(r2s)),
            "sign_agreement_rate": sign_agree,
            "raf_beats_anchor_rate": win_rate,
        }

    man_acc = {m: [] for m in range(6)}
    terc_acc = {"short": [], "medium": [], "long": []}
    style_acc = {st: [] for st in (0, 1, 2)}

    all_pred_list, all_true_list = [], []
    for r in robots:
        a = aligned[r]
        dl_true = a["log2_L"] - a["mu_pose_5"]
        dl_pred = a["dl_rcmg"]
        all_pred_list.append(dl_pred)
        all_true_list.append(dl_true)

        # Overall per target
        overall = _stats_block(dl_pred, dl_true)
        overall["scale_mismatch_abs_oct"] = float(abs(a["mu_pose_5"] - a["mu_glob"]))

        # By maneuver
        by_man = {}
        for m in range(6):
            idx = a["maneuver"] == m
            blk = _stats_block(dl_pred[:, idx], dl_true[idx])
            by_man[MANEUVER_NAMES[m]] = blk
            if blk.get("n_episodes", 0) > 0:
                man_acc[m].append(blk)

        # By length tercile within this robot
        q33, q67 = np.quantile(a["L_m"], [1.0 / 3.0, 2.0 / 3.0])
        terc_masks = {
            "short": a["L_m"] <= q33,
            "medium": (a["L_m"] > q33) & (a["L_m"] <= q67),
            "long": a["L_m"] > q67,
        }
        by_terc = {}
        for tk, tm in terc_masks.items():
            blk = _stats_block(dl_pred[:, tm], dl_true[tm])
            by_terc[tk] = blk
            terc_acc[tk].append(blk)

        # By style
        by_st = {}
        for st in (0, 1, 2):
            idx = a["style"] == st
            blk = _stats_block(dl_pred[:, idx], dl_true[idx])
            by_st[f"style_{st}"] = blk
            if blk.get("n_episodes", 0) > 0:
                style_acc[st].append(blk)

        # Also check variance decomposition: E[(pred - true)^2] = bias^2 + var(pred) + var(true) - 2 cov
        residual_analysis["per_target"][r] = {
            "overall": overall,
            "by_maneuver": by_man,
            "by_length_tercile": by_terc,
            "by_style": by_st,
        }

    def _macro_avg(blocks: list[dict]) -> dict:
        keys = [
            "raf_elog", "anchor_only_elog", "delta_elog_raf_minus_anchor",
            "pearson_r_mean_seeds", "r2_mean_seeds", "sign_agreement_rate",
            "raf_beats_anchor_rate", "pred_delta_mean", "true_delta_mean",
        ]
        out = {"n_targets": len(blocks), "total_episodes": int(sum(b["n_episodes"] for b in blocks))}
        for k in keys:
            vals = [b[k] for b in blocks if np.isfinite(b.get(k, float("nan")))]
            out[k] = float(np.mean(vals)) if vals else float("nan")
        return out

    for m in range(6):
        residual_analysis["by_maneuver_macro5"][MANEUVER_NAMES[m]] = _macro_avg(man_acc[m])
    for tk in ("short", "medium", "long"):
        residual_analysis["by_length_tercile_macro5"][tk] = _macro_avg(terc_acc[tk])
    for st in (0, 1, 2):
        residual_analysis["by_style_macro5"][f"style_{st}"] = _macro_avg(style_acc[st])
    residual_analysis["pooled_summary"] = _stats_block(
        np.concatenate(all_pred_list, axis=1), np.concatenate(all_true_list, axis=0)
    )

    # =========================================================================
    # ITEM 4: Support-budget sensitivity (1% to 100% of support pool, 200 draws)
    # Strictly samples ONLY from support.json trajectories; NEVER test.json!
    # =========================================================================
    pool_fracs = [0.01, 0.02, 0.05, 0.10, 0.20, 0.25, 0.50, 1.00]
    n_draws = 200
    rng_sup = np.random.default_rng(2026)

    # Pre-extract support trajectory stats per robot
    sup_arrays = {}
    for fold_id, robot in FOLD_MAP:
        sup_tids = sup_man["folds"][fold_id]["trajectories"]
        L_sup = np.array([float(targets[traj_to_ep[tid]]["L_m"]) for tid in sup_tids], dtype=np.float64)
        T_sup = np.array([float(targets[traj_to_ep[tid]]["T"]) for tid in sup_tids], dtype=np.float64)
        M_sup = np.array([int(targets[traj_to_ep[tid]]["maneuver"]) for tid in sup_tids], dtype=np.int64)
        log2_L_sup = np.log2(np.maximum(L_sup, EPS_L))
        sup_arrays[robot] = {
            "n_pool": len(sup_tids),
            "L": L_sup,
            "T": T_sup,
            "maneuver": M_sup,
            "log2_L": log2_L_sup,
            "c_meta": c_meta_by_robot[robot],
        }

    # Fast exact vectorized E_log evaluation for a 1D array of candidate anchors mus:
    # We compute mean(|mu + dl - log2_L|) across all test episodes & 3 seeds.
    def eval_mus_fast(mu_vals: np.ndarray, residual_offset: np.ndarray, log2_L: np.ndarray) -> np.ndarray:
        """mu_vals: [D], residual_offset: [3, N] or None -> returns [D] mean E_log."""
        # Use sorted differences or chunked evaluation (fast on CPU: 200 draws x ~17k eps is tiny)
        out = np.empty(len(mu_vals), dtype=np.float64)
        if residual_offset is None:
            # exact: |mu - log2_L|
            for i, mu in enumerate(mu_vals):
                out[i] = float(np.mean(np.abs(mu - log2_L)))
        else:
            # residual_offset [3, N] - log2_L [N] = base [3, N]
            base = residual_offset - log2_L[None, :]
            for i, mu in enumerate(mu_vals):
                out[i] = float(np.mean(np.abs(mu + base)))
        return out

    support_sensitivity = {
        "n_draws": n_draws,
        "seed": 2026,
        "note": "Fractions of frozen support pool (which is 25% of target candidates); 0.20 of pool = 5% of candidates (RAF operating point), 1.00 of pool = 25% of candidates (metadata operating point).",
        "pool_fractions": pool_fracs,
        "per_fraction": {},
    }

    for frac in pool_fracs:
        fkey = f"{int(round(frac * 100))}pct_pool"
        per_r_out = {}
        # Store [n_draws] arrays per robot to aggregate Macro-5 across synchronized draws
        draws_macro = {k: np.zeros(n_draws, dtype=np.float64) for k in ("anchor_only", "raf", "metadata", "meta_anchor_only")}

        for r in robots:
            sa = sup_arrays[r]
            n_pool = sa["n_pool"]
            k_n = max(1, int(round(frac * n_pool)))
            if frac >= 1.0:
                # Deterministic full pool
                mu_p = np.full(n_draws, float(np.median(sa["log2_L"])))
                mu_m = np.full(n_draws, float(np.log2(sa["L"].sum() / sa["T"].sum()) + sa["c_meta"]))
            else:
                mu_p = np.empty(n_draws, dtype=np.float64)
                mu_m = np.empty(n_draws, dtype=np.float64)
                for d_i in range(n_draws):
                    idx = rng_sup.choice(n_pool, size=k_n, replace=False)
                    mu_p[d_i] = float(np.median(sa["log2_L"][idx]))
                    mu_m[d_i] = float(np.log2(sa["L"][idx].sum() / sa["T"][idx].sum()) + sa["c_meta"])

            a = aligned[r]
            e_anc = eval_mus_fast(mu_p, None, a["log2_L"])
            e_raf = eval_mus_fast(mu_p, a["dl_rcmg"], a["log2_L"])
            e_met = eval_mus_fast(mu_m, a["dl_meta"], a["log2_L"])
            e_manc = eval_mus_fast(mu_m, None, a["log2_L"])

            draws_macro["anchor_only"] += e_anc / len(robots)
            draws_macro["raf"] += e_raf / len(robots)
            draws_macro["metadata"] += e_met / len(robots)
            draws_macro["meta_anchor_only"] += e_manc / len(robots)

            def _summ(arr: np.ndarray) -> dict:
                p5, p50, p95 = np.percentile(arr, [5, 50, 95])
                return {
                    "mean": float(arr.mean()),
                    "sd": float(arr.std(ddof=0)),
                    "p5": float(p5),
                    "p50": float(p50),
                    "p95": float(p95),
                }

            per_r_out[r] = {
                "n_trajectories": int(k_n),
                "pct_of_candidates": round(100.0 * k_n / (n_pool / 0.25), 2),
                "mu_pose": _summ(mu_p),
                "mu_meta": _summ(mu_m),
                "anchor_only_elog": _summ(e_anc),
                "raf_elog": _summ(e_raf),
                "metadata_elog": _summ(e_met),
                "meta_anchor_only_elog": _summ(e_manc),
            }

        macro_out = {}
        for k, arr in draws_macro.items():
            p5, p50, p95 = np.percentile(arr, [5, 50, 95])
            macro_out[k] = {
                "mean": float(arr.mean()),
                "sd": float(arr.std(ddof=0)),
                "p5": float(p5),
                "p50": float(p50),
                "p95": float(p95),
            }

        support_sensitivity["per_fraction"][fkey] = {
            "pool_fraction": frac,
            "approx_candidate_pct": round(frac * 25.0, 2),
            "macro5": macro_out,
            "per_target": per_r_out,
        }

    # =========================================================================
    # ITEM 5: Task-composition stability of robot-specific anchor mu_r
    # Strictly on frozen support.json trajectories; evaluate downstream on test.
    # =========================================================================
    task_stability = {"per_target": {}, "macro5_summary": {}}
    cond_names = [
        "full_support",
        "straight_only",
        "turning_only",
        "sharp_turns_only",
        "short_horizon_half",
        "long_horizon_half",
    ]
    cond_macro = {c: {"delta_mu_pose_abs": [], "delta_mu_meta_abs": [], "anchor_only_elog": [], "raf_elog": [], "meta_anchor_elog": []} for c in cond_names}

    for r in robots:
        sa = sup_arrays[r]
        a = aligned[r]
        med_T = float(np.median(sa["T"]))
        masks_c = {
            "full_support": np.ones(sa["n_pool"], dtype=bool),
            "straight_only": sa["maneuver"] == 0,
            "turning_only": sa["maneuver"] > 0,
            "sharp_turns_only": np.isin(sa["maneuver"], [3, 4, 5]),
            "short_horizon_half": sa["T"] <= med_T,
            "long_horizon_half": sa["T"] > med_T,
        }
        base_mu_p = float(np.median(sa["log2_L"]))
        base_mu_m = float(np.log2(sa["L"].sum() / sa["T"].sum()) + sa["c_meta"])

        r_res = {"median_support_T": med_T, "conditions": {}}
        for cname, cmask in masks_c.items():
            cnt = int(cmask.sum())
            if cnt == 0:
                r_res["conditions"][cname] = {"n_trajs": 0}
                continue
            mu_p = float(np.median(sa["log2_L"][cmask]))
            mu_m = float(np.log2(sa["L"][cmask].sum() / sa["T"][cmask].sum()) + sa["c_meta"])
            e_anc = float(np.mean(np.abs(mu_p - a["log2_L"])))
            e_raf = float(np.mean(np.abs((mu_p + a["dl_rcmg"]) - a["log2_L"])))
            e_manc = float(np.mean(np.abs(mu_m - a["log2_L"])))
            e_met = float(np.mean(np.abs((mu_m + a["dl_meta"]) - a["log2_L"])))

            r_res["conditions"][cname] = {
                "n_trajs": cnt,
                "frac_of_pool": round(cnt / sa["n_pool"], 4),
                "mu_pose": mu_p,
                "delta_mu_pose_vs_full": mu_p - base_mu_p,
                "mu_meta": mu_m,
                "delta_mu_meta_vs_full": mu_m - base_mu_m,
                "anchor_only_elog": e_anc,
                "raf_elog": e_raf,
                "meta_anchor_only_elog": e_manc,
                "metadata_elog": e_met,
            }
            cond_macro[cname]["delta_mu_pose_abs"].append(abs(mu_p - base_mu_p))
            cond_macro[cname]["delta_mu_meta_abs"].append(abs(mu_m - base_mu_m))
            cond_macro[cname]["anchor_only_elog"].append(e_anc)
            cond_macro[cname]["raf_elog"].append(e_raf)
            cond_macro[cname]["meta_anchor_elog"].append(e_manc)

        task_stability["per_target"][r] = r_res

    for cname in cond_names:
        cm = cond_macro[cname]
        task_stability["macro5_summary"][cname] = {
            "n_targets": len(cm["anchor_only_elog"]),
            "mean_abs_delta_mu_pose": float(np.mean(cm["delta_mu_pose_abs"])),
            "max_abs_delta_mu_pose": float(np.max(cm["delta_mu_pose_abs"])),
            "mean_abs_delta_mu_meta": float(np.mean(cm["delta_mu_meta_abs"])),
            "max_abs_delta_mu_meta": float(np.max(cm["delta_mu_meta_abs"])),
            "anchor_only_elog_macro5": float(np.mean(cm["anchor_only_elog"])),
            "raf_elog_macro5": float(np.mean(cm["raf_elog"])),
            "meta_anchor_only_elog_macro5": float(np.mean(cm["meta_anchor_elog"])),
        }

    # =========================================================================
    # ITEM 2: Qualitative trajectory selection (3 deterministic non-cherry-picked cases)
    # Selection uses pre-defined quantile/median rules on seed 0 + verified across all 3 seeds.
    # =========================================================================
    def select_case(robot: str, case_type: str) -> dict:
        a = aligned[robot]
        ep_ids = a["episode_ids"]
        L_gt = a["L_m"]
        log2_L = a["log2_L"]
        # Use 3-seed mean errors for stability, decode seed 0 shape for visualization
        e_none_3 = np.abs((a["mu_glob"] + a["dl_none"]) - log2_L).mean(axis=0)
        e_rcmg_3 = np.abs((a["mu_pose_5"] + a["dl_rcmg"]) - log2_L).mean(axis=0)
        e_meta_3 = np.abs((a["mu_meta_25"] + a["dl_meta"]) - log2_L).mean(axis=0)
        e_anc_3 = np.abs(a["mu_pose_5"] - log2_L)

        med_L = float(np.median(L_gt))
        if case_type == "large_scale_mismatch":
            # Rule: TartanDrive; typical length within [0.85*med_L, 1.15*med_L],
            # |e_none| near/above median |e_none|, |e_rcmg| <= median |e_rcmg|,
            # pick episode whose (|e_none|, |e_rcmg|) is closest to the stratum medians (non-cherry-picked).
            med_en = float(np.median(e_none_3))
            med_er = float(np.median(e_rcmg_3))
            cand = np.where(
                (L_gt >= 0.85 * med_L) & (L_gt <= 1.15 * med_L)
                & (e_none_3 >= med_en) & (e_rcmg_3 <= med_er)
                & (a["style"] == 0)
            )[0]
            if len(cand) == 0:
                cand = np.where((e_none_3 >= med_en) & (e_rcmg_3 <= med_er))[0]
            # Closest to (med_L, target median e_rcmg/2 + 0.5*med_er) -> deterministic median of candidates
            score = np.abs(L_gt[cand] - med_L) / med_L + np.abs(e_rcmg_3[cand] - float(np.median(e_rcmg_3[cand])))
            pick_local = int(cand[np.argmin(score)])
            rule_desc = (
                "TartanDrive (held-out, large scale shift): style-0 episode within +/-15% of target median length, "
                "with 3-seed mean |e_none| >= median and |e_raf| <= median, selected closest to stratum median length & error."
            )
        elif case_type == "small_scale_mismatch":
            # Rule: RECON (near source distribution); within +/-15% of median length,
            # pick episode closest to target median |e_none|, |e_raf|, and |e_meta| simultaneously.
            med_en = float(np.median(e_none_3))
            med_er = float(np.median(e_rcmg_3))
            med_em = float(np.median(e_meta_3))
            cand = np.where((L_gt >= 0.85 * med_L) & (L_gt <= 1.15 * med_L) & (a["style"] == 0))[0]
            score = (
                np.abs(e_none_3[cand] - med_en)
                + np.abs(e_rcmg_3[cand] - med_er)
                + np.abs(e_meta_3[cand] - med_em)
            )
            pick_local = int(cand[np.argmin(score)])
            rule_desc = (
                "RECON (small scale shift): style-0 episode within +/-15% of target median length, "
                "selected closest to the target's median 3-seed errors across none, RAF, and metadata."
            )
        elif case_type == "residual_failure":
            # Rule: SCAND (or GoStanford); anchor-only accurately hits GT (|e_anc| <= 0.15 oct),
            # while RAF residual degrades error (e_rcmg - e_anc >= 75th percentile of degradation),
            # selected closest to the 75th percentile of degradation & median length (representative, not max outlier).
            deg = e_rcmg_3 - e_anc_3
            q75_deg = float(np.quantile(deg[deg > 0], 0.75))
            cand = np.where(
                (e_anc_3 <= 0.15) & (deg >= 0.5 * q75_deg) & (deg <= 1.5 * q75_deg)
                & (a["style"] == 0)
            )[0]
            if len(cand) == 0:
                cand = np.where((e_anc_3 <= 0.20) & (deg > 0.25))[0]
            score = np.abs(deg[cand] - q75_deg) + 0.5 * np.abs(L_gt[cand] - med_L) / med_L
            pick_local = int(cand[np.argmin(score)])
            rule_desc = (
                "SCAND (residual failure): style-0 episode where anchor-only is well-calibrated (|e_anchor| <= 0.15 oct) "
                "while RAF's learned residual degrades accuracy near the 75th percentile of residual harm (non-outlier)."
            )
        else:
            raise ValueError(case_type)

        ep_id = str(ep_ids[pick_local])
        # Locate raw index in unmasked NPZ for U_pick
        raw_idx = int(np.where(npz_data[(robot, "rcmg", 0)]["episode_ids"] == ep_id)[0][0])
        t = targets[ep_id]
        U_gt = np.asarray(t["U"], dtype=np.float64)
        L_true = float(t["L_m"])

        # Seed 0 decoded trajectories + 3-seed mean metrics
        L_none_s0 = float(2.0 ** (a["mu_glob"] + a["dl_none"][0, pick_local]))
        L_meta_s0 = float(2.0 ** (a["mu_meta_25"] + a["dl_meta"][0, pick_local]))
        L_raf_s0 = float(2.0 ** (a["mu_pose_5"] + a["dl_rcmg"][0, pick_local]))
        L_anc_s0 = float(2.0 ** (a["mu_pose_5"]))

        U_none_s0 = npz_data[(robot, "none", 0)]["U_pick"][raw_idx]
        U_meta_s0 = npz_data[(robot, "metadata", 0)]["U_pick"][raw_idx]
        U_raf_s0 = npz_data[(robot, "rcmg", 0)]["U_pick"][raw_idx]

        # Read start RGB image 0000.jpg as base64
        split = ep_to_split[ep_id]
        img_path = LCVN_DIR / split / ep_id / "0000.jpg"
        img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii") if img_path.is_file() else ""

        return {
            "case_type": case_type,
            "robot": robot,
            "episode_id": ep_id,
            "split": split,
            "instruction": t["instruction"],
            "maneuver": MANEUVER_NAMES[int(t["maneuver"])],
            "selection_rule": rule_desc,
            "L_gt_m": L_true,
            "T_gt": int(t["T"]),
            "L_pred_s0_m": {
                "none": L_none_s0,
                "metadata": L_meta_s0,
                "raf": L_raf_s0,
                "anchor_only": L_anc_s0,
            },
            "delta_log2_s0": {
                "none": float(a["dl_none"][0, pick_local]),
                "metadata": float(a["dl_meta"][0, pick_local]),
                "raf": float(a["dl_rcmg"][0, pick_local]),
            },
            "elog_3seed_mean": {
                "none": float(e_none_3[pick_local]),
                "metadata": float(e_meta_3[pick_local]),
                "raf": float(e_rcmg_3[pick_local]),
                "anchor_only": float(e_anc_3[pick_local]),
            },
            "elog_s0": {
                "none": float(abs(np.log2(L_none_s0) - np.log2(L_true))),
                "metadata": float(abs(np.log2(L_meta_s0) - np.log2(L_true))),
                "raf": float(abs(np.log2(L_raf_s0) - np.log2(L_true))),
                "anchor_only": float(abs(np.log2(L_anc_s0) - np.log2(L_true))),
            },
            "polylines_xy_m": {
                "gt": decode_xy(U_gt, L_true),
                "none": decode_xy(U_none_s0, L_none_s0),
                "metadata": decode_xy(U_meta_s0, L_meta_s0),
                "raf": decode_xy(U_raf_s0, L_raf_s0),
                "anchor_only": decode_xy(U_raf_s0, L_anc_s0),
            },
            "start_image_jpg_b64": img_b64,
        }

    qualitative = [
        select_case("tartandrive", "large_scale_mismatch"),
        select_case("recon", "small_scale_mismatch"),
        select_case("scand", "residual_failure"),
    ]

    payload = {
        "provenance": {
            "runs_dir": str(RUNS_DIR),
            "protocol_dir": str(PROTO_DIR),
            "lcvn_dir": str(LCVN_DIR),
            "script": "scripts/run_diagnostics.py",
            "gpu_used": False,
        },
        "item1_integrity": integrity,
        "item1_anchors": anchors_check,
        "item2_qualitative": qualitative,
        "item3_residual_analysis": residual_analysis,
        "item4_support_sensitivity": support_sensitivity,
        "item5_task_stability": task_stability,
        "item6_metadata_5pct_cf": metadata_5pct_cf,
    }
    sys.stdout.write(json.dumps(payload))


if __name__ == "__main__":
    main()
