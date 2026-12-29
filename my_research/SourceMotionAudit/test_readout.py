import unittest

import numpy as np

from readout import center, normal_equations, paired_scores, solve


class ReadoutControls(unittest.TestCase):
    def test_fit_recovers_known_signal_with_heldout_clips(self):
        rng = np.random.default_rng(55)
        x = center(rng.normal(size=(20, 50, 4)))
        y = (x @ rng.normal(size=(4, 51))).reshape(20, 50, 17, 3)
        fit = x[:16].reshape(-1, 4)
        test = x[16:].reshape(-1, 4)
        good = solve(*normal_equations(fit, y[:16]), 0.001)
        bad = solve(*normal_equations(fit, np.roll(y[:16], 7, axis=1)), 0.001)
        held = y[16:]
        results = paired_scores(held, (test @ good).reshape(held.shape), [(test @ bad).reshape(held.shape)])
        for component in results.values():
            self.assertGreater(component['skill_pct'], 99.9)
            self.assertGreater(component['advantage_over_wrong_fit_pct'], 90)
            self.assertAlmostEqual(component['oracle_10pct_skill_pct'], 19)

    def test_zero_feature_gives_exact_constant_control(self):
        rng = np.random.default_rng(71)
        x = np.zeros((150, 4))
        y = center(rng.normal(size=(3, 50, 17, 3)))
        pred = (x @ solve(*normal_equations(x, y), 0.001)).reshape(y.shape)
        for component in paired_scores(y, pred, [pred]).values():
            self.assertEqual(component['skill_pct'], 0)
            self.assertEqual(component['advantage_over_wrong_fit_pct'], 0)


if __name__ == '__main__':
    unittest.main()
