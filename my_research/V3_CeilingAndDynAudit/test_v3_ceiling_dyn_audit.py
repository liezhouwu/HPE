"""Synthetic acceptance tests. No dataset access."""
import unittest

import numpy as np

from audit_common import PERSON, ROOM, frozen_history, loro_splits
from run_part1_ceiling_audit import clip_static, geometric_median
from run_part2_polarity_inv_dyn_probe import dynamic_targets, fold_doppler


class AuditTests(unittest.TestCase):
    def test_clip_static_and_rms(self):
        harness = frozen_history().history_eval()
        gt = np.zeros((1, 50, 17, 3))
        pred = clip_static(gt)
        np.testing.assert_array_equal(pred, gt)
        for values in harness.metric_arrays(pred, gt).values():
            np.testing.assert_array_equal(values, 0.)
        gt[..., 0] = (30*np.sin(2*np.pi*np.arange(50)/50))[None, :, None]
        scores = harness.metric_arrays(clip_static(gt), gt)
        self.assertAlmostEqual(np.sqrt(scores['root_mse_xyz_mm2'][0,0]), 30/np.sqrt(2), places=12)
        np.testing.assert_array_equal(scores['rel_mpjpe_mm'], 0.)

    def test_frequency_flip(self):
        rng = np.random.default_rng(9)
        for n in (127, 128):
            signal = rng.normal(size=(3,n)) + 1j*rng.normal(size=(3,n))
            power = np.abs(np.fft.fft(signal))**2
            reflected = power[..., (-np.arange(n)) % n]
            np.testing.assert_allclose(fold_doppler(power), fold_doppler(reflected), rtol=0, atol=1e-6)
            changed_dc = power.copy()
            changed_dc[..., 0] += 1e6
            np.testing.assert_array_equal(fold_doppler(power), fold_doppler(changed_dc))

    def test_split(self):
        held = []
        for _, source, test in loro_splits():
            self.assertEqual(len(source), 540)
            self.assertEqual(len(test), 270)
            self.assertFalse(set(ROOM[source]) & set(ROOM[test]))
            self.assertFalse(set(PERSON[source]) & set(PERSON[test]))
            held.extend(test)
        np.testing.assert_array_equal(sorted(held), np.arange(810))

    def test_center_targets(self):
        gt = np.random.default_rng(1).normal(size=(4,50,17,3))*1000
        np.testing.assert_allclose(dynamic_targets(gt).mean(1), 0., rtol=0, atol=1e-5)

    def test_pointwise_median(self):
        x = np.array([[0., 0, 0], [0., 0, 0], [300., 0, 0]])
        np.testing.assert_allclose(geometric_median(x), np.zeros(3), atol=1e-7, rtol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
