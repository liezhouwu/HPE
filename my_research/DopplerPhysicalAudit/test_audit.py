import unittest

import numpy as np
from scipy.stats import spearmanr

import audit


class PhysicalProbeTests(unittest.TestCase):
    def test_packet_boundary_detects_discontinuities(self):
        k = np.arange(audit.PACKETS)
        phi = 2 * np.pi * 0.137 * k
        amp = (4 + np.cos(phi))[None, None, :]
        conj = np.exp(1j * phi)[None, None, :]
        for values in audit.continuity_steps(amp, conj).values():
            within, cross = audit.split_steps(values)
            self.assertEqual((len(within), len(cross)), (2673, 296))
            self.assertAlmostEqual(np.median(cross) / np.median(within), 1, delta=0.05)
        block = (k // audit.PER_FRAME) % 2
        for values in audit.continuity_steps(amp + 12 * block, conj * np.exp(1.8j * block)).values():
            within, cross = audit.split_steps(values)
            self.assertGreater(np.median(cross) / np.median(within), 1.6)

    def test_twenty_hz_envelope_is_visible_before_frame_averaging(self):
        k = np.arange(audit.PACKETS)
        envelope = 1 + 0.7 * np.sin(2 * np.pi * k / 530)
        carrier = np.exp(2j * np.pi * 0.20 * k)
        amp = (30 + envelope * carrier.real)[None, None, :]
        conj = (50 + envelope * carrier)[None, None, :]
        features = audit.features(amp, conj)
        for mode in ('amp', 'conj'):
            self.assertLess(np.max(features[f'{mode}_diff_10hz']), 0.02)
            found = features[f'{mode}_doppler_100hz']
            self.assertGreater(spearmanr(found, envelope[audit.PACKET_CENTERS]).statistic, 0.9)
        self.assertTrue(np.all(features['conj_doppler_100hz_high'] > features['conj_doppler_100hz_low']))

    def test_allowlist_and_recording_local_windows(self):
        self.assertEqual(len(audit.recording_keys(audit.DEFAULT_SUBJECTS)), 243)
        self.assertEqual(len(audit.recording_keys(['S10', 'S11', 'S30'])), 81)
        for bad in ('S31', 'S40', 'S00', 'S001', '../S01', 'E04'):
            with self.assertRaises(ValueError):
                audit.recording_keys([bad])
        with self.assertRaises(ValueError):
            audit.recording_keys(['S01', 'S01'])
        for n in (64, 128):
            indices = audit.window_indices(n)
            self.assertEqual(indices.shape, (283, n))
            self.assertGreaterEqual(indices.min(), 0)
            self.assertLess(indices.max(), 2970)
            np.testing.assert_array_equal(indices[:, n // 2], audit.PACKET_CENTERS)

    def test_root_translation_is_separate_from_relative_motion(self):
        gt = np.zeros((297, 17, 3))
        gt[:, :, 0] = np.arange(297)[:, None] * 2
        v = audit.speeds(gt)
        np.testing.assert_array_equal(v['v_root'], 2)
        np.testing.assert_array_equal(v['v_rel'], 0)
        self.assertIsNone(audit.correlations(np.arange(283), v['v_rel']))
        gt[:, 1:, 1] += np.arange(297)[:, None] * 3
        np.testing.assert_array_equal(audit.speeds(gt)['v_rel'], 3)

    def test_cleaning_and_conjugate(self):
        amp = np.full(audit.FRAME_SHAPE, 2.0)
        amp[0, 0, [0, 1, 2]] = [np.nan, np.inf, -1]
        amp[:, 1, :] = np.nan
        phi = np.zeros_like(amp)
        phi[0] = np.pi / 2
        clean, conj = audit.frame_signals(amp, phi)
        self.assertEqual(clean.dtype, np.float32)
        self.assertEqual(conj.dtype, np.complex64)
        np.testing.assert_array_equal(clean[0, 0, :3], [2, 2, 0])
        np.testing.assert_array_equal(clean[:, 1, :], 0)
        np.testing.assert_allclose(conj[:, 2, 0], [4j, 4, 4j], atol=1e-6)
        phi[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            audit.frame_signals(amp, phi)


if __name__ == '__main__':
    unittest.main()
