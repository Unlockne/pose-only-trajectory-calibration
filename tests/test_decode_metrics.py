"""Locked decoding, the official score wrapper, and the symmetric length metric."""

from __future__ import annotations

import unittest

import numpy as np

from rcmg.config import DL_MAX, DL_MIN, N_LENGTH_BINS, SAFE_STEP
from rcmg.evaluation.decode import (Mode, Readout, actions_from_poses, assert_comparable,
                                   bin_edges, decode_curve, locked_readout, quantiles)
from rcmg.evaluation.metrics import score_actions, symmetric_log_length_error


def _logits(peak: int, sharp: float = 20.0) -> np.ndarray:
    x = np.zeros(N_LENGTH_BINS)
    x[peak] = sharp
    return x


class TestBins(unittest.TestCase):
    def test_edges_frame_the_centres(self):
        e = bin_edges()
        self.assertEqual(len(e), N_LENGTH_BINS + 1)
        self.assertAlmostEqual(e[0], DL_MIN - (DL_MAX - DL_MIN) / (2 * (N_LENGTH_BINS - 1)))
        self.assertAlmostEqual(e[-1], DL_MAX + (DL_MAX - DL_MIN) / (2 * (N_LENGTH_BINS - 1)))

    def test_quantile_of_a_point_mass(self):
        q = quantiles(_logits(24), (0.5,))[0]  # bin 24 is the centre of [-3, 3]
        self.assertAlmostEqual(q, 0.0, places=2)

    def test_median_is_monotone_in_the_bin_index(self):
        qs = [quantiles(_logits(i), (0.5,))[0] for i in (0, 12, 36, 48)]
        self.assertEqual(qs, sorted(qs))


class TestLockedReadout(unittest.TestCase):
    def test_argmax_and_median(self):
        m = np.array([0.1, 0.2, 3.0, 0.0, 0.0, 0.0])
        sub = np.array([[5.0, 0.0], [5.0, 0.0], [0.0, 4.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        dl = np.zeros((6, 2, N_LENGTH_BINS))
        dl[2, 1, 24] = 30.0
        t = np.zeros(40)
        t[16] = 5.0
        r = locked_readout(m, sub, dl, t)
        self.assertIsInstance(r, Readout)
        self.assertEqual((r.maneuver, r.sub_mode, r.steps), (2, 1, 17))
        self.assertAlmostEqual(r.delta_log2_length, 0.0, places=2)

    def test_length_scales_with_the_anchor(self):
        r = Readout(maneuver=0, sub_mode=0, delta_log2_length=0.5, steps=10)
        self.assertAlmostEqual(r.length_metres(2.0) / r.length_metres(1.0), 2.0, places=9)


class TestDecode(unittest.TestCase):
    def test_respects_the_step_clamp(self):
        shape = np.c_[np.linspace(0, 1, 16), np.zeros(16), np.zeros(16)]
        actions = decode_curve(shape, log2_length=5.0, steps=4)  # 32 m in 4 steps
        step = np.hypot(actions[:, 0], actions[:, 1])
        self.assertLessEqual(float(step.max()), SAFE_STEP + 1e-9)
        self.assertGreaterEqual(len(actions), int(np.ceil(2.0 ** 5.0 / SAFE_STEP)))

    def test_decoded_length_matches_the_readout(self):
        shape = np.c_[np.linspace(0, 1, 16), np.zeros(16), np.zeros(16)]
        actions = decode_curve(shape, log2_length=1.0, steps=8)
        self.assertAlmostEqual(float(np.hypot(actions[:, 0], actions[:, 1]).sum()), 2.0, places=6)

    def test_length_only_mode_rejects_a_shape_change(self):
        shape = np.c_[np.linspace(0, 1, 16), np.zeros(16), np.zeros(16)]
        other = shape.copy()
        other[:, 1] += 0.1
        assert_comparable(Mode.LENGTH_ONLY, shape, 8, shape.copy(), 8)
        with self.assertRaises(AssertionError):
            assert_comparable(Mode.LENGTH_ONLY, shape, 8, other, 8)
        with self.assertRaises(AssertionError):
            assert_comparable(Mode.LENGTH_ONLY, shape, 8, shape.copy(), 9)

    def test_actions_are_clamped(self):
        poses = np.array([[10.0, 0.0, 0.0]])
        actions = actions_from_poses(poses)
        self.assertAlmostEqual(float(np.hypot(*actions[0, :2])), SAFE_STEP, places=6)


class TestOfficialScore(unittest.TestCase):
    def _straight(self, n: int = 20, step: float = 0.2):
        pos = np.c_[np.arange(n + 1) * step, np.zeros(n + 1)]
        return pos, np.zeros(n + 1)

    def test_identity_is_perfect(self):
        pos, yaw = self._straight()
        actions = np.c_[np.full(20, 0.2), np.zeros(20), np.zeros(20)]
        self.assertAlmostEqual(score_actions(pos, yaw, actions)["score"], 100.0, places=6)

    def test_overshoot_hits_the_hard_cliff(self):
        pos, yaw = self._straight()
        actions = np.c_[np.full(20, 0.4), np.zeros(20), np.zeros(20)]  # 2x length
        self.assertLess(score_actions(pos, yaw, actions)["score"], 5.0)

    def test_undershoot_is_penalised_less_than_overshoot(self):
        pos, yaw = self._straight()
        short = np.c_[np.full(20, 0.1), np.zeros(20), np.zeros(20)]
        long_ = np.c_[np.full(20, 0.4), np.zeros(20), np.zeros(20)]
        s_short = score_actions(pos, yaw, short)["score"]
        s_long = score_actions(pos, yaw, long_)["score"]
        self.assertGreater(s_short, s_long)
        self.assertGreater(s_short, 30.0)
        self.assertLess(s_short, 60.0)


class TestSymmetricError(unittest.TestCase):
    def test_octaves(self):
        self.assertAlmostEqual(symmetric_log_length_error([2.0], [1.0]), 1.0, places=12)
        self.assertAlmostEqual(symmetric_log_length_error([0.5], [1.0]), 1.0, places=12)

    def test_min_length_filter(self):
        # one scored episode (error 0.5 oct) and one excluded degenerate episode
        value = symmetric_log_length_error([1.0, 0.05], [2.0, 0.05])
        self.assertAlmostEqual(value, 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
