"""Synthetic regression tests; no dataset or feature cache access."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

import run_probe as p


class ProbeTests(unittest.TestCase):
    def test_doppler_sym_flip_invariance(self):
        rng = np.random.default_rng(1)
        for n in (2970, 2971):
            x = rng.normal(size=(3, 7, n)) + 1j*rng.normal(size=(3, 7, n))
            features = p.folded_doppler(x)
            self.assertEqual(features.shape, (27,))
            np.testing.assert_allclose(features, p.folded_doppler(x.conj()), rtol=0, atol=1e-10)
        time = np.arange(3000)/100
        tone = np.exp(2j*np.pi*8*time)[None, None, :]
        self.assertAlmostEqual(p.folded_doppler(tone)[24], 8., places=5)

    def test_shrink_routing_bounds(self):
        rng = np.random.default_rng(2)
        logits = rng.normal(size=(5, 27))
        proto = dict(global_=rng.normal(size=(16, 3)), action=rng.normal(size=(27, 16, 3)))
        proto['global'] = proto.pop('global_')
        np.testing.assert_array_equal(p.shrink_pose(logits, proto, .5, 0.),
                                      np.broadcast_to(proto['global'], (5, 16, 3)))
        np.testing.assert_array_equal(p.shrink_pose(logits, proto, 1., 1.),
                                      p.prior.soft_blend(softmax(logits, axis=1), proto['action']))
        expected = np.broadcast_to(proto['action'].mean(0), (5, 16, 3))
        np.testing.assert_allclose(p.shrink_pose(logits, proto, 1e12, 1.), expected, rtol=0, atol=1e-11)

    def test_select_calibration_no_leakage(self):
        rng = np.random.default_rng(3)
        actions = np.tile(p.shared.ACTIONS, 4)
        x = rng.normal(size=(108, 9))
        y = rng.normal(size=(108, 50, 16, 3))
        fit, select = np.arange(54), np.arange(54, 81)
        first = p.select_calibration(x, y, actions, fit, select)
        x[81:] = 1e6
        y[81:] = -1e6
        actions[81:] = 'A27'
        second = p.select_calibration(x, y, actions, fit, select)
        self.assertEqual(first[:2], second[:2])
        self.assertEqual(len(first[1]), 252)
        for field in ('coef_', 'intercept_', 'classes_'):
            np.testing.assert_array_equal(getattr(first[2], field), getattr(second[2], field))
        np.testing.assert_array_equal(first[3], second[3])
        np.testing.assert_array_equal(first[4], second[4])

    def test_e04_guard(self):
        with patch.object(p.raw.io, 'loadmat') as load, patch.object(p.prior.audit, 'read_record') as read:
            bad = [('E04', 'S01', 'A01'), ('E04', 'S31', 'A01')]
            bad += [(r, f'S{i}', 'A01') for r in p.shared.ROOMS for i in range(31, 41)]
            for key in bad:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    p.raw_read(Path('unused'), key)
                with self.assertRaises(ValueError):
                    p.prior.read_record(key)
            for component in ('E04', 'S31', 'S40', 'csi_cache'):
                with self.subTest(component=component), self.assertRaises(ValueError):
                    p.raw_read(Path('unused') / component, ('E01', 'S01', 'A01'))
            load.assert_not_called()
            read.assert_not_called()

    def test_envelope_keeps_scale(self):
        t = np.arange(p.raw.PACKETS)
        a = (3. + np.sin(t/10.))[None, None, :] * np.ones((3, 2, 1))
        e1, r1 = p.envelope_rhythm(a)
        e2, r2 = p.envelope_rhythm(3*a)
        self.assertEqual(e1.shape, (p.DIMS['amp_env_temporal'],))
        self.assertEqual(r1.shape, (p.DIMS['temporal_rhythm'],))
        self.assertGreater(e2[15], e1[15])
        np.testing.assert_allclose(r1, r2, rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
