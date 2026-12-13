#!/usr/bin/env python3
"""Single entry point for the RCMG reproduction.

    python scripts/reproduce_all.py --stage doctor
    python scripts/reproduce_all.py --stage smoke          # pipeline check, no GPU/data
    python scripts/reproduce_all.py --stage all --data /path/to/lcvn --out runs

Stages: doctor, manifest, targets, folds, train, evaluate, counterfactual,
stats, tables, smoke, all.  A stage that lacks a prerequisite prints the exact
unmet check and exits non-zero; it never falls back to cached numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rcmg.reproduction import pipeline  # noqa: E402

EPILOG = """\
examples:
  python scripts/reproduce_all.py --stage smoke
  python scripts/reproduce_all.py --stage doctor --data data/lcvn --out runs
  python scripts/reproduce_all.py --stage all --data data/lcvn --out runs
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, epilog=EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="doctor", choices=[*pipeline.STAGES, "all"])
    p.add_argument("--data", type=Path, default=ROOT / "data" / "lcvn",
                   help="root of the released LCVN tree (train/, val_unseen/, ...)")
    p.add_argument("--out", type=Path, default=ROOT / "runs",
                   help="output directory (excluded from version control)")
    p.add_argument("--protocol-root", default=None,
                   help="read the frozen final protocol from this runs/ root")
    p.add_argument("--cpu-ok", action="store_true",
                   help="doctor: do not require a GPU (for the smoke stage only)")
    p.add_argument("--smoke-trajectories", type=int, default=24,
                   help="trajectories per synthetic robot used by --stage smoke")
    p.add_argument("--workers", type=int, default=16,
                   help="processes for the pickle-bound manifest/targets stages")
    p.add_argument("--limit", type=int, default=0,
                   help="pilot mode: cap the number of episodes touched by cache/train")
    p.add_argument("--folds", default="", help="pilot mode: comma-separated held-out robots")
    p.add_argument("--arms", default="", help="pilot mode: comma-separated arms")
    p.add_argument("--seeds", default="", help="pilot mode: comma-separated seeds")
    p.add_argument("--epochs", type=int, default=0, help="override the epoch count")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        result = pipeline.run(args.stage, args)
    except pipeline.Blocked as exc:
        print(f"\nBLOCKED\n{exc}", file=sys.stderr)
        return 2
    record = pipeline.write_run_record(args, result)
    print(f"\n[record] {record}")
    blocked = isinstance(result, dict) and result.get("blocked")
    print(json.dumps({"stage": args.stage, "blocked": bool(blocked)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
