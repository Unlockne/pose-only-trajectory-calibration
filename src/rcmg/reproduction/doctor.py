"""Prerequisite checks with precise, actionable blockers.

``reproduce_all.py --stage doctor`` runs this first.  It never guesses: every
check either passes with evidence or fails with the exact command or licence
action that unblocks it.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from rcmg.config import ROBOTS, SPLIT_OF

OK = "OK"
MISSING = "MISSING"
UNKNOWN = "UNKNOWN"


@dataclass
class Check:
    name: str
    status: str
    detail: str
    remedy: str = ""

    def as_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail, "remedy": self.remedy}


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def check_python() -> Check:
    v = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ok = sys.version_info >= (3, 10)
    return Check("python>=3.10", OK if ok else MISSING, v, "install Python 3.10 or newer")


def check_packages(require_torch: bool = True) -> list[Check]:
    out = [Check("numpy", OK if _has_module("numpy") else MISSING,
                 getattr(__import__("numpy"), "__version__", "") if _has_module("numpy") else "",
                 "pip install -r requirements.txt")]
    if require_torch:
        for mod, remedy in (("torch", "pip install torch --index-url https://download.pytorch.org/whl/cu121"),
                            ("transformers", "pip install transformers"),
                            ("PIL", "pip install pillow")):
            out.append(Check(mod, OK if _has_module(mod) else MISSING, "", remedy))
    return out


def check_gpu() -> Check:
    if not _has_module("torch"):
        return Check("cuda", UNKNOWN, "torch not importable", "install torch, then re-run doctor")
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return Check("cuda", MISSING, "torch.cuda.is_available() is False",
                     "run on a CUDA device; CPU training of the full suite is not supported")
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    ok = vram >= 22
    return Check("cuda", OK if ok else MISSING, f"{name}, {vram:.1f} GB",
                 "one GPU with >= 22 GB VRAM is required for batch 128 at 12 epochs")


def check_dataset(data_root: Path) -> list[Check]:
    """The released LCVN tree, unpacked and readable, with episodes for every robot."""
    from rcmg.data.lcvn import parse_episode_id, source_of  # noqa: PLC0415

    out: list[Check] = []
    if not data_root.exists():
        return [Check("dataset", MISSING, f"{data_root} does not exist",
                      "download the LCVN release under its licence and unpack it to this path")]
    counts: dict[str, int] = {}
    for split in sorted({SPLIT_OF[r] for r in ROBOTS}):
        d = data_root / split
        if not d.is_dir():
            out.append(Check(f"dataset.{split}", MISSING, f"{d} missing",
                             f"unpack the {split!r} split of the LCVN release"))
            continue
        for episode in d.iterdir():
            if not (episode / "traj_data.pkl").is_file():
                continue
            traj, _ = parse_episode_id(episode.name)
            counts[source_of(traj)] = counts.get(source_of(traj), 0) + 1
    for robot in ROBOTS:
        n = counts.get(robot, 0)
        out.append(Check(f"dataset.{robot}", OK if n > 0 else MISSING,
                         f"{n} episodes in {SPLIT_OF[robot]}",
                         f"unpack the {SPLIT_OF[robot]!r} split of the LCVN release"))
    return out


def check_pretrained(cache: Path | None = None) -> list[Check]:
    """DINOv2-base and DistilBERT must be resolvable without network access at run time."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    out = []
    for name, repo_id in (("dinov2", "facebook/dinov2-base"),
                          ("distilbert", "distilbert-base-uncased")):
        marker = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
        if marker.is_dir():
            out.append(Check(f"weights.{name}", OK, str(marker)))
        else:
            out.append(Check(f"weights.{name}", MISSING, f"{marker} not found",
                             f"python -c \"from transformers import AutoModel; "
                             f"AutoModel.from_pretrained('{repo_id}')\""))
    return out


def check_disk(out_dir: Path, required_gb: float = 60.0) -> Check:
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free / 1e9
    return Check("disk", OK if free >= required_gb else MISSING, f"{free:.0f} GB free at {out_dir}",
                 f"free at least {required_gb:.0f} GB: caches, 60 checkpoints and predictions")


def run_doctor(data_root: Path, out_dir: Path, require_gpu: bool = True) -> list[Check]:
    checks = [check_python(), *check_packages(require_torch=require_gpu)]
    if require_gpu:
        checks.append(check_gpu())
    checks.extend(check_dataset(data_root))
    checks.extend(check_pretrained())
    checks.append(check_disk(out_dir))
    return checks


def format_report(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    lines = []
    for c in checks:
        lines.append(f"  {c.name:<{width}}  {c.status:<8} {c.detail}")
        if c.status != OK and c.remedy:
            lines.append(f"  {'':<{width}}  -> {c.remedy}")
    blocked = [c for c in checks if c.status != OK]
    if blocked:
        lines.append("")
        lines.append(f"BLOCKED: {len(blocked)} prerequisite(s) unmet. "
                     "The pipeline refuses to run rather than fabricate results.")
    else:
        lines.append("")
        lines.append("All prerequisites satisfied.")
    return "\n".join(lines)
