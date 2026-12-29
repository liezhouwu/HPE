"""Deterministic synthetic checks; does not read any dataset files."""
import unittest

import numpy as np

from run_dynamic_aoa_probe import bartlett, cross_features, demean, packet_mean, steering


def wrap(phase):
    return np.angle(np.exp(1j * phase))


class DynamicAoATest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.clutter_angle = np.deg2rad(rng.uniform(20., 40.))
        self.hw = rng.uniform(-0.45, 0.45, 3)
        self.doppler = np.exp(2j * np.pi * 3.25 * np.arange(50) / 50)
        self.frequency = np.exp(1j * rng.uniform(-np.pi, np.pi, 114))

    def recording(self, theta, hw=None):
        static = 10. * steering(self.clutter_angle)[None, :, None]
        moving = self.doppler[:, None, None] * steering(theta)[None, :, None]
        h = (static + moving) * self.frequency[None, None, :]
        return h if hw is None else h * np.exp(1j * hw)[None, :, None]

    def test_raw_fails_to_recover_motion_angle(self):
        theta = np.deg2rad(-30.)
        _, phase = cross_features(self.recording(theta))
        self.assertTrue(np.all(np.abs(wrap(phase[:2] - np.pi * np.sin(theta))) > 0.5))

    def test_demeaning_recovers_adjacent_phase(self):
        for deg in (-45., -25., 0., 20., 45.):
            theta = np.deg2rad(deg)
            _, phase = cross_features(demean(self.recording(theta)))
            self.assertLess(float(np.max(np.abs(wrap(phase[:2] - np.pi * np.sin(theta))))), 1e-2)

    def test_rf_chain_phase_shifts_and_biases_cross_room_regression(self):
        thetas = np.deg2rad(np.linspace(-45., 45., 31))
        phases = np.array([cross_features(demean(self.recording(t)))[1] for t in thetas])
        shifted = np.array([cross_features(demean(self.recording(t, self.hw)))[1] for t in thetas])
        expected = self.hw[[0, 1, 0]] - self.hw[[1, 2, 2]]
        np.testing.assert_allclose(wrap(shifted - phases), np.broadcast_to(expected, phases.shape), atol=1e-10)
        phase = np.pi * np.sin(thetas)
        x_mm = 700. * np.sin(thetas)
        beta, intercept = np.linalg.lstsq(np.column_stack([phases[:, 0], np.ones(len(thetas))]), x_mm, rcond=None)[0]
        np.testing.assert_allclose(beta * phases[:, 0] + intercept, x_mm, atol=1e-8)
        np.testing.assert_allclose(phases[:, 0], phase, atol=1e-10)
        bias = beta * shifted[:, 0] + intercept - x_mm
        np.testing.assert_allclose(bias, beta * expected[0], atol=1e-8)
        self.assertGreater(abs(bias.mean()), 20.)

    def test_feature_shapes_and_bartlett_peak(self):
        h = self.recording(np.deg2rad(30.))
        a, _ = cross_features(demean(h))
        b, _ = cross_features(h)
        c = bartlett(demean(h))
        self.assertEqual((a.shape, b.shape, c.shape), ((51,), (51,), (19,)))
        np.testing.assert_allclose(a[-3:], np.full(3, 1/3))
        self.assertAlmostEqual(c.sum(), 1.)
        self.assertEqual(c.argmax(), 12)
        np.testing.assert_array_equal(bartlett(np.zeros_like(h)), np.zeros(19))

    def test_packet_reduction_is_complex_and_masks_invalid_pairs(self):
        amp = np.ones((3, 114, 3))
        phase = np.zeros_like(amp)
        phase[:, :, 1] = np.pi
        amp[:, :, 2] = np.inf
        phase[0, 0] = np.nan
        h, invalid, empty = packet_mean(amp, phase, 'synthetic')
        self.assertEqual((invalid, empty), (344, 1))
        np.testing.assert_allclose(h, 0., atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
