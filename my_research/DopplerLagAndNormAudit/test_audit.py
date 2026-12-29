import unittest
import numpy as np
from scipy.stats import spearmanr
import audit

class LagNormTests(unittest.TestCase):
    def test_dc_and_ratio_scale_behavior(self):
        packets = audit.PACKETS
        k = np.arange(packets)
        envelope = 0.2 + 0.8 * (0.5 + 0.5 * np.sin(2*np.pi*k/900))
        carrier = np.exp(2j*np.pi*(13/64)*k)
        base = (40 + 8 * carrier)[None, None, :]
        f1 = audit.window_features(base)
        f2 = audit.window_features(3.7 * base)
        masked = audit.window_features(envelope * base)
        dc_rho = spearmanr(masked['dc_conj_power'], envelope[audit.PACKET_CENTERS]).statistic
        self.assertGreater(dc_rho, .99)
        # An 8-unit complex tone on a 40-unit DC offset has ~8²/(40²+8²) power fraction.
        np.testing.assert_allclose(f1['doppler_ratio'], 64/1664, atol=2e-5)
        for field in ('doppler_ratio', 'doppler_global_ratio'):
            np.testing.assert_allclose(f1[field], f2[field], rtol=1e-5, atol=1e-7)
            # The scale changes inside each window, so only approximate invariance is expected.
            np.testing.assert_allclose(f1[field], masked[field], rtol=0.06, atol=1e-5)

    def test_raw_matches_step_four(self):
        from DopplerPhysicalAudit.audit import band_power
        rng = np.random.default_rng(42)
        data = rng.normal(size=(2, 5, audit.PACKETS)).astype(np.float32)
        for seq in (data, data + 1j * np.roll(data, 1, axis=-1)):
            reference = band_power(seq, 64, {'total': (2, 32)})['total']
            np.testing.assert_allclose(audit.window_features(seq)['doppler_raw'], reference, atol=1e-7)

    def test_known_positive_lag(self):
        n = len(audit.CENTERS)
        rng = np.random.default_rng(8)
        target = np.convolve(rng.normal(size=n), np.ones(5)/5, mode='same')
        lag_true = 8
        feature = np.empty_like(target)
        feature[:-lag_true] = target[lag_true:]
        feature[-lag_true:] = target[-1]
        curve = audit.lag_curve(feature, target)
        best = max(((int(k), v['spearman']) for k,v in curve.items() if v is not None), key=lambda x:x[1])
        self.assertEqual(best[0], lag_true)
        self.assertGreater(best[1], .9)
        self.assertAlmostEqual(curve['0']['spearman'], spearmanr(feature[audit.FEATURE_INDEX], target[audit.FEATURE_INDEX]).statistic)
        self.assertLess(abs(curve['0']['spearman']), .35)
        self.assertTrue(all(v is None for v in audit.lag_curve(feature, np.zeros_like(target)).values()))
        with self.assertRaises(ValueError):
            audit.lag_curve(feature, target, [31])

    def test_protocol_guards(self):
        self.assertEqual(len(audit.recording_keys(audit.DEFAULT_SUBJECTS)), 243)
        for bad in ('S31','S40','E04','../S01'):
            with self.assertRaises(ValueError): audit.recording_keys([bad])
        self.assertEqual(audit.EVAL_CENTERS[0],37); self.assertEqual(audit.EVAL_CENTERS[-1],259)
        for lag in audit.LAGS:
            self.assertGreaterEqual(audit.EVAL_CENTERS[0] + lag, 7)
            self.assertLessEqual(audit.EVAL_CENTERS[-1] + lag, 289)
        idx = audit.WINDOW_INDICES
        self.assertEqual(idx.min(), 43); self.assertEqual(idx.max(), 2926)
        self.assertTrue(np.all(idx >= 0)); self.assertTrue(np.all(idx < audit.PACKETS))

if __name__=='__main__': unittest.main()
