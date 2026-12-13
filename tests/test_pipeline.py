"""Pipeline determinism, the synthetic end-to-end path, and honest blocking.

The tests create their working directories under ``RCMG_TEST_TMP`` (default:
``.test-tmp`` beside the package) rather than the system temp directory, so that
they also run inside restricted sandboxes.
"""

from __future__ import annotations

import csv
import os
import shutil
import uuid
import unittest
from pathlib import Path

from rcmg.config import Protocol
from rcmg.data.manifest import build_manifest
from rcmg.reproduction import pipeline


def _workdir() -> Path:
    base = Path(os.environ.get("RCMG_TEST_TMP", Path.cwd() / ".test-tmp"))
    base.mkdir(parents=True, exist_ok=True)
    d = base / f"case-{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True)
    return d


class _Args:
    def __init__(self, out: Path, data: Path | None = None, n: int = 12):
        self.out = out
        self.data = data or out / "synthetic"
        self.smoke_trajectories = n
        self.cpu_ok = True


class TestProtocol(unittest.TestCase):
    def test_protocol_is_immutable_and_complete(self):
        p = Protocol().as_dict()
        for key in ("support_fraction", "seeds", "folds", "safe_step", "n_bootstrap"):
            self.assertIn(key, p)
        self.assertEqual(len(p["folds"]), 5)
        self.assertEqual(list(p["seeds"]), [0, 1, 2])


class TestSmoke(unittest.TestCase):
    def setUp(self):
        self.out = _workdir()
        self.addCleanup(shutil.rmtree, self.out, True)

    def test_manifest_and_table_are_written(self):
        summary = pipeline.stage_smoke(_Args(self.out))
        rows = build_manifest(self.out / "synthetic")
        self.assertEqual(len(rows), 5 * 12 * 3)
        self.assertEqual(len({r["file_order"] for r in rows}), len(rows))
        self.assertEqual(summary["stage"], "smoke")
        with (self.out / "smoke_table.csv").open(encoding="utf-8") as fh:
            table = list(csv.DictReader(fh))
        self.assertEqual(len(table), 5)
        self.assertIn("E_log_anchor_only", table[0])
        self.assertLess(summary["macro"]["ci_lo"], summary["macro"]["estimate"])
        self.assertGreater(summary["macro"]["ci_hi"], summary["macro"]["estimate"])
        self.assertEqual(summary["macro"]["n_boot"], 2000)

    def test_smoke_is_deterministic(self):
        other = _workdir()
        self.addCleanup(shutil.rmtree, other, True)
        a = pipeline.stage_smoke(_Args(self.out))
        b = pipeline.stage_smoke(_Args(other))
        self.assertAlmostEqual(a["macro"]["estimate"], b["macro"]["estimate"], places=12)
        self.assertEqual(set(a["per_robot_delta"]), set(b["per_robot_delta"]))
        for k in a["per_robot_delta"]:
            self.assertAlmostEqual(a["per_robot_delta"][k], b["per_robot_delta"][k], places=12)


class TestBlocked(unittest.TestCase):
    def setUp(self):
        self.out = _workdir()
        self.addCleanup(shutil.rmtree, self.out, True)

    def test_missing_dataset_blocks_without_fabricating(self):
        args = _Args(self.out, data=self.out / "no-such-tree")
        with self.assertRaises(pipeline.Blocked):
            pipeline.stage_manifest(args)
        self.assertFalse((self.out / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
