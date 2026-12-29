import unittest

import numpy as np

from transition import WINDOW, metrics, pose_targets, temporal_features


class TransitionControls(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_reversing_sequence_flips_odd_but_not_even_features(self):
        x = self.rng.normal(size=(27, 3, 9))
        odd, even = temporal_features(x)
        rev_o, rev_e = temporal_features(x[::-1, ::-1])
        np.testing.assert_allclose(rev_o[::-1], -odd, atol=1e-12)
        np.testing.assert_allclose(rev_e[::-1], even, atol=1e-12)

    def test_pose_targets_ignore_translation_and_track_order(self):
        x = self.rng.normal(size=(27 * WINDOW, 17, 3))
        signed, unsigned = pose_targets(x)
        offset = self.rng.normal(size=(len(x), 1, 3))
        rev_s, rev_u = pose_targets((x + offset)[::-1])
        np.testing.assert_allclose(rev_s[::-1], -signed, atol=1e-12)
        np.testing.assert_allclose(rev_u[::-1], unsigned, atol=1e-12)

    def test_perfect_direction_cannot_be_replaced_with_correct_amount(self):
        y = self.rng.normal(size=(8, 26, 51))
        result = metrics(y, y, [-y])
        self.assertEqual(result['skill_pct'], 100)
        self.assertEqual(result['mismatch_skill_pct'], -300)


if __name__ == '__main__':
    unittest.main()
