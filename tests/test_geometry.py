"""Geometry: metric length, coordinate frames, and the (U, L, T) factorization."""

from __future__ import annotations

import unittest

import numpy as np

from rcmg.config import N_STATIONS
from rcmg.data.lengths import (arc_length, factorise, is_scored, poses_from_shape,
                               resample_shape, step_count)
from rcmg.data.lcvn import global_to_local, integrate_local, poses_from_global


class TestArcLength(unittest.TestCase):
    def test_right_triangle(self):
        poses = np.array([[3.0, 0.0, 0.0], [3.0, 4.0, 0.0]])  # origin -> 3 -> (3,4)
        self.assertAlmostEqual(arc_length(poses), 7.0, places=9)

    def test_zero_length(self):
        poses = np.zeros((5, 3))
        self.assertAlmostEqual(arc_length(poses), 0.0, places=12)
        self.assertEqual(step_count(poses), 5)

    def test_scale_scales_length_not_shape(self):
        rng = np.random.default_rng(0)
        poses = np.cumsum(rng.normal(size=(12, 3)) * 0.2, axis=0)
        U1, L1 = resample_shape(poses)
        U2, L2 = resample_shape(poses * np.array([3.0, 3.0, 1.0]))
        self.assertAlmostEqual(L2, 3.0 * L1, places=9)
        np.testing.assert_allclose(U1, U2, atol=1e-6)


class TestFrames(unittest.TestCase):
    def test_round_trip_positions(self):
        rng = np.random.default_rng(1)
        pos = np.cumsum(rng.normal(size=(25, 2)) * 0.3, axis=0)
        yaw = np.cumsum(rng.normal(size=25) * 0.1)
        local = global_to_local(pos, yaw)
        xy, _ = integrate_local(pos[0], yaw[0], local)
        np.testing.assert_allclose(np.asarray(xy), pos, atol=1e-12)

    def test_start_frame_starts_at_origin(self):
        pos = np.array([[5.0, 5.0], [5.3, 5.0], [5.6, 5.1]])
        poses = poses_from_global(pos, np.zeros(3))
        self.assertEqual(poses.shape, (2, 3))
        self.assertAlmostEqual(float(np.linalg.norm(poses[0, :2])), 0.3, places=9)


class TestFactorization(unittest.TestCase):
    def test_stations_are_equal_arc_length(self):
        rng = np.random.default_rng(2)
        poses = np.cumsum(rng.normal(size=(9, 3)) * 0.4, axis=0)
        U, L, T = factorise(poses)
        self.assertEqual(U.shape, (N_STATIONS, 3))
        self.assertEqual(T, 9)
        chord = np.linalg.norm(np.diff(np.vstack([[0, 0], U[:, :2]]), axis=0), axis=1)
        # equal stations on the polyline, so chords are equal up to corner cutting
        self.assertLess(float(chord.max() - chord.min()), 0.05)

    def test_straight_path_reconstructs_exactly(self):
        steps = np.array([0.5, 1.0, 0.25, 0.75])
        poses = np.c_[np.cumsum(steps), np.zeros(4), np.zeros(4)]
        U, L, _ = factorise(poses)
        dense = poses_from_shape(U, L)
        self.assertAlmostEqual(arc_length(dense), L, places=9)
        self.assertAlmostEqual(float(dense[-1, 0]), L, places=9)

    def test_min_length_filter(self):
        self.assertFalse(is_scored(0.09))
        self.assertTrue(is_scored(0.10))


if __name__ == "__main__":
    unittest.main()
