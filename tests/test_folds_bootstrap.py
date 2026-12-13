"""Fold integrity, partition completeness, and the paired bootstrap."""

from __future__ import annotations

import unittest

import numpy as np

from rcmg.config import FOLDS, ROBOTS
from rcmg.data.folds import assert_disjoint, build_all_folds, build_fold
from rcmg.evaluation.bootstrap import Interval, macro_pooled, per_seed_means, two_level_interval


def fake_manifest(n_trajectories: int = 40) -> list[dict]:
    rows, order = [], 0
    for robot in ROBOTS:
        for i in range(n_trajectories):
            traj = f"{robot}_traj{i:03d}"
            for style in range(3):
                rows.append({"episode_id": f"{traj}_{style}", "trajectory_id": traj,
                             "source": robot, "split": "train", "file_order": order})
                order += 1
    return rows


class TestFolds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = fake_manifest()
        cls.folds = build_all_folds(cls.manifest)

    def test_every_robot_has_a_fold(self):
        self.assertEqual(set(self.folds), set(ROBOTS))

    def test_pool_and_test_partition_the_robot(self):
        for robot, fold in self.folds.items():
            self.assertEqual(set(fold.pool_trajectories) | set(fold.test_trajectories),
                             {f"{robot}_traj{i:03d}" for i in range(40)}, robot)
            self.assertTrue(set(fold.support_trajectories) <= set(fold.pool_trajectories))
            self.assertEqual(len(fold.test_episodes), 3 * len(fold.test_trajectories))
            self.assertEqual(len(fold.support_episodes), 3 * len(fold.support_trajectories))

    def test_disjointness(self):
        for fold in self.folds.values():
            assert_disjoint(fold)  # raises on any overlap

    def test_tartandrive_never_trains(self):
        for robot, fold in self.folds.items():
            self.assertNotIn("tartandrive", fold.train_robots, robot)
        self.assertEqual(len(self.folds["tartandrive"].train_robots), 4)
        for robot in ("scand", "stanford", "recon", "sacson"):
            self.assertEqual(len(self.folds[robot].train_robots), 3)

    def test_deterministic(self):
        again = build_fold(self.manifest, "scand")
        self.assertEqual(again.support_trajectories, self.folds["scand"].support_trajectories)
        self.assertEqual(again.test_episodes, self.folds["scand"].test_episodes)

    def test_support_is_the_head_of_the_pool_in_file_order(self):
        fold = self.folds["recon"]
        first_order = {t: min(r["file_order"] for r in self.manifest
                              if r["trajectory_id"] == t) for t in fold.pool_trajectories}
        head = sorted(fold.pool_trajectories, key=first_order.get)[: len(fold.support_trajectories)]
        self.assertEqual(tuple(head), fold.support_trajectories)


class TestBootstrap(unittest.TestCase):
    def test_interval_brackets_the_estimate(self):
        rng = np.random.default_rng(0)
        diffs = rng.normal(0.5, 1.0, size=(3, 200))
        trajs = np.array([f"t{i // 10}" for i in range(200)])
        iv = two_level_interval(diffs, trajs, n_boot=500, seed=1)
        self.assertIsInstance(iv, Interval)
        self.assertAlmostEqual(iv.estimate, float(diffs.mean()), places=12)
        self.assertLess(iv.lo, iv.estimate)
        self.assertGreater(iv.hi, iv.estimate)

    def test_seed_reproducibility(self):
        rng = np.random.default_rng(0)
        diffs = rng.normal(0.2, 1.0, size=(3, 120))
        trajs = np.array([f"t{i // 6}" for i in range(120)])
        a = two_level_interval(diffs, trajs, n_boot=300, seed=7)
        b = two_level_interval(diffs, trajs, n_boot=300, seed=7)
        c = two_level_interval(diffs, trajs, n_boot=300, seed=8)
        self.assertEqual((a.lo, a.hi), (b.lo, b.hi))
        self.assertNotEqual((a.lo, a.hi), (c.lo, c.hi))

    def test_macro_and_pooled_agree_on_equal_sizes(self):
        rng = np.random.default_rng(3)
        diffs = {r: rng.normal(mu, 0.5, size=(3, 100)) for r, mu in
                 (("a", 0.4), ("b", 0.1))}
        trajs = {r: np.array([f"{r}{i // 10}" for i in range(100)]) for r in diffs}
        out = macro_pooled(diffs, trajs, n_boot=300, seed=2)
        expect_macro = float(np.mean([d.mean() for d in diffs.values()]))
        self.assertAlmostEqual(out["macro"].estimate, expect_macro, places=9)
        self.assertAlmostEqual(out["pooled"].estimate, expect_macro, places=9)

    def test_per_seed_means_are_reported(self):
        diffs = np.array([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0]])
        self.assertEqual(per_seed_means(diffs), [1.0, 3.0, 5.0])


if __name__ == "__main__":
    unittest.main()
