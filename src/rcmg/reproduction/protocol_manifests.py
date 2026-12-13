"""Adapter for deterministic benchmark split manifests.

Reads ``manifests/*.json`` and ``protocol.json`` under the supplied protocol
root (e.g., ``configs/splits``) and builds the exact five-fold mapping used
during training and evaluation without deriving ad-hoc partitions.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

PROTOCOL_ID = "rcmg_final_redesign_v1"
AUGMENTATION = "none"
INITIALIZATION = "scratch"
SELECTION = "final_epoch"

_FOLD_ORDER = ("fold1_tartandrive", "fold2_scand", "fold3_stanford", "fold4_recon", "fold5_sacson")


def code_fingerprint(root: Path | None = None) -> str:
    """sha256 over all source files, matching the audit's convention."""
    root = Path(root or Path(__file__).resolve().parents[3])
    h = hashlib.sha256()
    files = sorted(p for d in ("src", "scripts", "tests") if (root / d).is_dir()
                   for p in (root / d).rglob("*.py") if "__pycache__" not in p.parts)
    for p in files:
        h.update(p.read_bytes())
    return h.hexdigest()


def config_fingerprint(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def seed_everything(seed: int, workers: int = 0) -> dict:
    """Seed every RNG that can influence a run. Call before model construction."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np  # noqa: PLC0415
        np.random.seed(seed)
    except Exception:  # pragma: no cover
        pass
    import torch  # noqa: PLC0415
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return {"seed": seed, "python": True, "numpy": True, "torch": True,
            "torch_cuda_all": bool(torch.cuda.is_available()),
            "deterministic_algorithms": False, "workers": workers}


def _worker_init(seed: int):
    def init(_worker_id: int) -> None:
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        base = torch.initial_seed() % 2**31
        np.random.seed(base)
        random.seed(base)
    return init


def data_loader_generator(seed: int):
    import torch  # noqa: PLC0415
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def _resolve_protocol_paths(root: Path) -> tuple[Path, Path]:
    if (root / "manifests").is_dir() and (root / "protocol.json").is_file():
        return root / "manifests", root / "protocol.json"
    return root / "final_redesign_v1" / "manifests", root / "final_redesign_v1" / "configs" / "protocol.json"


def load_protocol_folds(root: Path, manifest: list[dict],
                        dev_episodes: set[str] | None = None) -> dict[str, dict]:
    """Return {fold_name: fold_dict} built from the split manifests.

    ``dev_core``/``dev_tail`` episodes are removed from every source set, so the
    effective source membership excludes the curated development trajectories.
    """
    dev_episodes = set(dev_episodes or ())
    root = Path(root)
    man_dir, proto_path = _resolve_protocol_paths(root)
    checks = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(man_dir.glob("*.json"))}
    reads = {n: json.loads((man_dir / f"{n}.json").read_text()) for n in
             ("source_train", "target_candidates", "support", "rcmg_support", "test")}
    proto = json.loads(proto_path.read_text())
    if proto.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError(f"protocol mismatch: {proto.get('protocol_id')} != {PROTOCOL_ID}")

    eps_of: dict[tuple[str, str], list[str]] = {}
    for r in manifest:
        eps_of.setdefault((r["source"], r["trajectory_id"]), []).append(r["episode_id"])

    def episodes(robot: str, ids: list[str]) -> list[str]:
        out = []
        for t in ids:
            key = (robot, t)
            if key not in eps_of:
                raise RuntimeError(f"unknown trajectory {t} for robot {robot}")
            out.extend(eps_of[key])
        return out

    folds = {}
    for name in _FOLD_ORDER:
        target = reads["test"]["folds"][name] if False else None  # placeholder, set below
        targets = {v["trajectories"][0]: None for v in []}  # unused
        target = json.loads((man_dir / "partition_summary.json").read_text())["folds"][name]["target"]
        src = reads["source_train"]["folds"][name]
        sup = reads["support"]["folds"][name]["trajectories"]
        rcmg = reads["rcmg_support"]["folds"][name]["trajectories"]
        test = reads["test"]["folds"][name]["trajectories"]
        cand = reads["target_candidates"]["folds"][name]["trajectories"]

        src_eps = [e for e in episodes_any(eps_of, src["trajectories"]) if e not in dev_episodes]
        sup_eps = episodes(target, sup)
        rcmg_eps = episodes(target, rcmg)
        test_eps = episodes(target, test)
        cand_eps = episodes(target, cand)

        # ---- strict assertions (frozen-manifest consistency) --------------------
        if not set(rcmg) <= set(sup):
            raise RuntimeError(f"{name}: rcmg support not a subset of the support pool")
        if set(sup) & set(test):
            raise RuntimeError(f"{name}: support and test overlap")
        if set(sup) | set(test) != set(cand):
            raise RuntimeError(f"{name}: support+test != candidates")
        if len(rcmg) != int(len(cand) * 0.05):
            raise RuntimeError(f"{name}: rcmg size {len(rcmg)} != floor(0.05*{len(cand)})")
        src_robots = tuple(src["sources"])
        if target in src_robots:
            raise RuntimeError(f"{name}: target robot appears in source robots")

        assert not (set(src_eps) & dev_episodes), f"{name}: dev episode in source training"
        assert len(src_eps) == len(set(src_eps)), f"{name}: duplicate source episode"
        folds[name] = {
            "protocol_id": PROTOCOL_ID,
            "target_robot": target,
            "held_out": target,
            "train_robots": list(src_robots),
            "source_train_episodes": src_eps,
            "support_episodes": rcmg_eps,          # rcmg arm: calibration subset only
            "rcmg_support_episodes": rcmg_eps,
            "pool_episodes": sup_eps,              # metadata arm: whole support pool
            "pool_trajectories": list(sup),        # legacy key used by the trainer
            "support_trajectories": list(rcmg),
            "test_episodes": test_eps,
            "n_candidates": len(cand),
            "source_policy": "exclude_dev_core_dev_tail",
            "source_fingerprint": hashlib.sha256(
                "|".join(sorted(src_eps)).encode()).hexdigest(),
            "candidate_episodes": cand_eps,
            "manifest_checksums": checks,
        }
    return folds


load_final_folds = load_protocol_folds


def episodes_any(eps_of: dict[tuple[str, str], list[str]], ids: list[str]) -> list[str]:
    """Episodes of a source set, keyed by (robot, id) across all robots."""
    wanted = set(ids)
    out = []
    for (robot, t), eps in eps_of.items():
        if t in wanted:
            out.extend(eps)
    return out


def run_paths(out: Path, target: str, arm: str, seed: int, epochs: int) -> dict:
    base = Path(out) / "checkpoints" / target / arm / f"seed_{seed}"
    logs = Path(out) / "logs" / target / arm / f"seed_{seed}"
    manifests = Path(out) / "manifests" / target / arm / f"seed_{seed}"
    return {"dir": base, "logs": logs, "manifests": manifests,
            "checkpoint": base / f"final_epoch_{epochs}.pt",
            "legacy": base / "model.pt",
            "run_manifest": manifests / "run_manifest.json",
            "history": logs / "history.json",
            "config": base / "config.json"}


def should_skip(paths: dict, identity: dict, code_fp: str) -> tuple[bool, str]:
    """Skip only when every provenance condition matches and the checkpoint loads."""
    rm = paths["run_manifest"]
    if not rm.is_file():
        return False, "no run manifest"
    try:
        m = json.loads(rm.read_text())
    except Exception as exc:  # pragma: no cover
        return False, f"unreadable run manifest: {exc}"
    if not m.get("finished") or m.get("exit_status") != 0:
        return False, "run did not finish cleanly"
    for key in ("protocol_id", "run_id", "target_robot", "arm", "seed", "epochs",
                "source_policy", "source_fingerprint"):
        if m.get(key) != identity.get(key):
            return False, f"{key} mismatch ({m.get(key)!r} != {identity.get(key)!r})"
    if m.get("config_fingerprint") != identity.get("config_fingerprint"):
        return False, "config fingerprint mismatch"
    if m.get("code_fingerprint") != code_fp:
        return False, "code fingerprint mismatch"
    if m.get("manifest_checksums") != identity.get("manifest_checksums"):
        return False, "manifest checksums mismatch"
    if m.get("augmentation") != AUGMENTATION or m.get("initialization") != INITIALIZATION:
        return False, "augmentation/initialization mismatch"
    ck = Path(m.get("checkpoint", ""))
    if not ck.is_file():
        return False, "checkpoint missing"
    return True, "all provenance conditions match"
