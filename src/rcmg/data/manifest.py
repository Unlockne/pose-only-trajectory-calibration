"""Dataset manifest: one row per episode, the only input the splits consume.

The manifest is rebuilt from the released files, never edited by hand.  It
carries the released **file order** (``file_order``), because the canonical
support protocol is defined on the first trajectories of that order; the paper
calls this "earliest 5%", which is chronological for month-prefixed SACSoN and
TartanDrive logs and arbitrary for SCAND's ``random_mdps_*`` logs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from rcmg.data.lcvn import (load_traj, parse_episode_id, poses_from_global,
                            source_of, wrap_angle)

_DATE_RE = re.compile(r"^(\d{8})_")
_MONTH_RE = re.compile(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-")

#: Splits used by the protocol.  ``val_seen`` is unused and the blind ``test``
#: split ships without poses, so neither can enter the manifest.
PROTOCOL_SPLITS: tuple[str, ...] = ("train", "val_unseen")


def session_of(traj_id: str) -> str:
    """Recording session key used by the disjoint-support robustness analysis.

    TartanDrive logs are dated (``20YYYYMMDD_...``); SACSoN logs are month-prefixed.
    For SCAND's ``random_mdps_*`` and GoStanford's ``no*``/``sim*`` logs no session
    grouping is present in the filename, so the trajectory itself is the unit.
    """
    m = _DATE_RE.match(traj_id)
    if m:
        return m.group(1)
    m = _MONTH_RE.match(traj_id)
    if m:
        return m.group(1)
    return traj_id


def manifest_row(pkl_path: Path, split: str, episode_id: str, file_order: int) -> dict:
    data = load_traj(pkl_path)
    pos = np.asarray(data["position"], dtype=np.float64)
    yaw = np.asarray(data["yaw"], dtype=np.float64)
    poses = poses_from_global(pos, yaw)
    traj_id, style = parse_episode_id(episode_id)
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1) if len(pos) > 1 else np.zeros(1)
    path_len = float(step.sum())
    dyaw = wrap_angle(np.diff(yaw)) if len(yaw) > 1 else np.zeros(1)
    return {
        "episode_id": episode_id,
        "trajectory_id": traj_id,
        "split": split,
        "style": style,
        "source": source_of(traj_id),
        "session_id": session_of(traj_id),
        "recording_id": traj_id,
        "file_order": file_order,
        "t_actions": int(len(poses)),
        "path_len_m": path_len,
        "mean_step_m": float(step.mean()),
        "turn_total_rad": float(np.abs(wrap_angle(np.diff(yaw)).sum()) if len(yaw) > 1 else 0.0),
        "instr_len": len(str(data["instruction"]).split()),
        "traj_sha256": None,
    }


def _row_task(task: tuple[str, str, str, int]) -> dict:
    pkl, split, episode_id, order = task
    return manifest_row(Path(pkl), split, episode_id, order)


def build_manifest(data_root: Path, splits: tuple[str, ...] = PROTOCOL_SPLITS,
                   workers: int = 1) -> list[dict]:
    """Scan the released tree and return one row per episode, in file order.

    ``workers > 1`` parallelises the pickle I/O, which dominates this stage:
    the release has ~91k episodes and each row requires one ``traj_data.pkl``.
    Row order is preserved regardless of the number of workers.
    """
    tasks: list[tuple[str, str, str, int]] = []
    for split in splits:
        split_dir = data_root / split
        if not split_dir.is_dir():
            continue
        for episode_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            pkl = episode_dir / "traj_data.pkl"
            if pkl.is_file():
                tasks.append((str(pkl), split, episode_dir.name, len(tasks)))
    if not tasks:
        raise FileNotFoundError(f"no episodes found under {data_root}")
    if workers <= 1:
        return [_row_task(t) for t in tasks]
    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415

    chunk = max(1, len(tasks) // (workers * 8))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_row_task, tasks, chunksize=chunk))
    return rows


def write_manifest(rows: list[dict], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return out_path


def load_manifest(path: Path) -> list[dict]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"episode_id", "trajectory_id", "source", "file_order"}
    missing = required - set(rows[0])
    if missing:
        raise KeyError(f"manifest is missing columns {sorted(missing)}")
    return rows
