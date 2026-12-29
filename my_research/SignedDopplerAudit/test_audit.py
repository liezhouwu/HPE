import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import audit


class SignedDopplerTests(unittest.TestCase):
    def test_asymmetry_and_direction_through_antenna_signals(self):
        k = np.arange(audit.PACKETS)
        wave = np.exp(2j * np.pi * 5 * k / 64)
        static = np.exp(1j * np.array([0.7, -0.4, 0.9]))[:, None, None]

        def pair_spectra(motion):
            h = np.broadcast_to(static * (1 + np.array([1., -1., -1.])[:, None, None] * motion),
                                (3, 114, audit.PACKETS)).astype(np.complex64)
            ratios, _ = audit.ratio_pairs(h)
            conjugates = np.stack([h[a] * h[b].conj() for a, b in audit.PAIRS])
            return [audit.spectral_direction(seq, 0) for seq in (ratios, conjugates)]

        ratio_pos, conj_pos = pair_spectra(.04 * wave)
        ratio_neg, _ = pair_spectra(.04 * wave.conj())
        rpos = ratio_pos['signed_asym_pair0']
        self.assertGreater(rpos.min(), .99)
        self.assertLess(np.abs(conj_pos['signed_asym_pair0']).max(), .001)
        np.testing.assert_allclose(rpos, -ratio_neg['signed_asym_pair0'], atol=1e-5)
        # Separate synthetic motions in disjoint windows with graded direction truth.
        indices = np.arange(0, len(audit.TARGET_FRAMES), 10)
        truth = np.random.default_rng(42).permutation(np.linspace(-1, 1, len(indices)))
        motion = np.zeros(audit.PACKETS, dtype=complex)
        for i, v in zip(indices, truth):
            idx = audit.WINDOW_INDICES[0][i]
            motion[idx] = .02 * ((1 + v) * wave[idx] + (1 - v) * wave[idx].conj())
        ratio, _ = pair_spectra(motion)
        self.assertGreater(audit._corr(ratio['signed_asym_pair0'][indices], truth)['spearman'], .9)
        self.assertEqual(audit.pc1_scores(ratio['signed_channels']).shape, (276,))

    def test_stabilized_ratio_zero_denominator(self):
        h = np.ones((3, 114, audit.PACKETS), np.complex64)
        h[1, 2, 17] = 0
        h[2, 3] = 0
        for scale in (audit.EPS_SCALE, audit.RATIO_SENSITIVITY):
            ratio, diag = audit.ratio_pairs(h, scale)
            self.assertTrue(np.isfinite(ratio).all())
            self.assertGreater(diag[0]['low_denominator_fraction'], 0)
            self.assertGreater(diag[1]['zero_denominator_fraction'], 0)
            self.assertEqual(ratio[0, 2, 17], 0)
            self.assertTrue(np.all(ratio[1, 3] == 0))

    def test_protocol_guard(self):
        keys = audit.recording_keys(audit.DEFAULT_SUBJECTS)
        self.assertEqual(len(keys), 243)
        self.assertEqual({r for r, _, _ in keys}, {'E01', 'E02', 'E03'})
        for bad in ('S31', 'S40', 'E04', '../S01'):
            with self.assertRaises(ValueError):
                audit.recording_keys([bad])
        with patch('scipy.io.loadmat') as loader:
            for key in [('E04','S01','A01'), ('E03','S01','A01'), ('E01','S01','../A01')]:
                with self.assertRaises(ValueError):
                    audit.recording_correlations(Path('unused'), key)
            loader.assert_not_called()
        for lag in audit.LAGS:
            idx = audit.WINDOW_INDICES[lag]
            self.assertEqual(idx.shape, (276, 64))
            np.testing.assert_array_equal(idx[:, 32], 10 * (audit.TARGET_FRAMES + lag) + 5)
            self.assertGreaterEqual(idx.min(), 0)
            self.assertLess(idx.max(), audit.PACKETS)

    def test_statistics_keep_original_and_null_distinct(self):
        records = []
        for i in range(3):
            original = dict(spearman=-.5, pearson=-.4)
            null = dict(spearman=.1, pearson=.1)
            records.append(dict(subject=f'S{i+1:02}', correlations={'f': {
                t: dict(original=original, half_roll=null) for t in audit.TARGETS}}))
        original = audit.aggregate(records)['f']['v_rel']['original']['spearman']
        absolute = audit.aggregate(records, absolute=True)['f']['v_rel']
        self.assertEqual(original['mean'], -.5)
        self.assertEqual(absolute['original']['spearman']['mean'], .5)
        self.assertAlmostEqual(absolute['half_roll']['spearman']['mean'], .1)
        paired = audit.paired_test(records, lambda r: .5, lambda r: .1)
        self.assertAlmostEqual(paired['mean_delta'], .4)
        self.assertEqual(paired['p_two_sided'], .25)


if __name__ == '__main__':
    unittest.main()
