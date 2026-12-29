import unittest

import numpy as np

from my_method.SourceMotionAudit.run import FRAMES, SHIFTS, center_time, dynamic


class TemporalControls(unittest.TestCase):
    def setUp(self):
        self.truth = np.random.default_rng(42).normal(size=(len(FRAMES), 17, 3))

    def test_constant_prediction(self):
        p = np.broadcast_to(self.truth[:1], self.truth.shape)
        self.assertFalse(center_time(p).any())
        s = dynamic(p, self.truth)
        self.assertEqual(s['paired_ms'], s['truth_ms'])
        self.assertEqual(s['paired_ms'], s['shifted_ms'])

    def test_exact_pair_and_deliberate_mismatch(self):
        paired = dynamic(self.truth, self.truth)
        shifted = dynamic(np.roll(self.truth, SHIFTS[0], axis=0), self.truth)
        self.assertEqual(paired['paired_ms'], 0)
        self.assertGreater(paired['shifted_ms'], 0)
        self.assertGreater(shifted['paired_ms'], 0)

    def test_understated_amplitude_preserves_some_accuracy(self):
        s = dynamic(0.1 * self.truth + 17, self.truth)
        self.assertAlmostEqual(s['pred_ms'] / s['truth_ms'], 0.01)
        self.assertAlmostEqual(s['paired_ms'] / s['truth_ms'], 0.81)


if __name__ == '__main__':
    unittest.main()
