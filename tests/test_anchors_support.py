"""Anchors and support selection, including the disjointness guarantee."""

from __future__ import annotations

import unittest

import numpy as np

from rcmg.anchors import fit_metadata_offset, mean_step, metadata_anchor, pose_anchor
from rcmg.data.support import disjoint_partition, earliest_support, random_support


class TestAnchors(unittest.TestCase):
    def test_median_log2(self):
        self.assertAlmostEqual(pose_anchor(np.array([1.0, 2.0, 4.0])), 1.0, places=12)

    def test_anchor_shifts_with_units(self):
        lengths = np.array([1.0, 2.0, 4.0])
        self.assertAlmostEqual(pose_anchor(lengths * 2.0), pose_anchor(lengths) + 1.0, places=12)

    def test_mean_step_is_pooled_not_averaged(self):
        # 2 m in 10 steps and 4 m in 10 steps -> 0.3 m/step pooled
        self.assertAlmostEqual(mean_step(np.array([2.0, 4.0]), np.array([10, 10])), 0.3, places=12)

    def test_metadata_offset_and_anchor(self):
        lengths = np.array([1.0, 1.1, 0.9, 2.0, 2.2, 1.8])
        steps = np.array([10, 11, 9, 10, 11, 9])
        robots = np.array(["a", "a", "a", "b", "b", "b"])
        c = fit_metadata_offset(lengths, steps, robots, ["a", "b"])
        mu_a = metadata_anchor(lengths[:3], steps[:3], c)
        mu_b = metadata_anchor(lengths[3:], steps[3:], c)
        self.assertGreater(mu_b, mu_a)  # robot b moves further per step


class TestSupport(unittest.TestCase):
    def setUp(self):
        self.pool = [f"t{i:03d}" for i in range(100)]

    def test_earliest_takes_the_head(self):
        s = earliest_support(self.pool, fraction=0.05, min_n=8)
        self.assertEqual(s, self.pool[:8])
        self.assertEqual(len(earliest_support(self.pool, fraction=0.20, min_n=1)), 20)

    def test_random_is_seeded_and_sized(self):
        a = random_support(self.pool, 0.05, 8, np.random.default_rng(0))
        b = random_support(self.pool, 0.05, 8, np.random.default_rng(0))
        c = random_support(self.pool, 0.05, 8, np.random.default_rng(1))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 8)
        self.assertEqual(len(set(a)), 8)

    def test_disjoint_split_leaks_nothing(self):
        group = {t: f"rec{i // 10}" for i, t in enumerate(self.pool)}
        support, test = disjoint_partition(self.pool, group, fraction=0.2,
                                           rng=np.random.default_rng(0))
        shared = {group[t] for t in support} & {group[t] for t in test}
        self.assertEqual(shared, set())
        self.assertGreater(len(support), 0)
        self.assertGreater(len(test), 0)


if __name__ == "__main__":
    unittest.main()
