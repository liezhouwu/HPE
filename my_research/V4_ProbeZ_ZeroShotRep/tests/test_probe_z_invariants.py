"""Synthetic tests for the Probe Z physical and split invariants."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.special import softmax

from heads import classifier, standardized_blocks, tune_classifier, choose_ridge, fit_ridge, pca_basis
from physics import FREQ, LOG_FREQ, RATE, folded_power, mellin, rasta, rasta_features, rhythm, scattering
from probe_protocol import ALL, LABEL, PERSON, ROOM, ROOMS, guard, split


class Invariants(unittest.TestCase):
    def test_no_e04_guard(self):
        for path in ('data/E04/x', 'data/E03/S31/A01', 'pose_S40.npz', 'data/env_lag4/x', 'old/csi_cache'):
            with self.assertRaises(ValueError):
                guard(path)
        guard('data/E03/S30/A27')

    def test_mellin_scale_invariance(self):
        def spectrum(f):
            u = np.log(f)
            return np.exp(-((u-np.log(7.))/.16)**2)+.5*np.exp(-((u-np.log(12.))/.2)**2)
        def cos(a, b):
            return (a@b)/(np.linalg.norm(a)*np.linalg.norm(b))
        lf = np.linspace(FREQ[0], 30, 24)
        a, b = np.log1p(spectrum(LOG_FREQ)), np.log1p(spectrum(1.4*LOG_FREQ))
        self.assertGreater(cos(mellin(a), mellin(b)), cos(spectrum(lf), spectrum(1.4*lf))+.35)
        np.testing.assert_allclose(mellin(a), mellin(np.roll(a, 3)), atol=1e-12)

    def test_rasta_static_channel_invariance(self):
        t = np.arange(285)/RATE
        mod = .2*np.sin(2*np.pi*1.2*t)[:, None]
        p = np.exp(mod)*np.linspace(1, 2, 24)
        original = rasta(p)
        np.testing.assert_allclose(rasta(p*np.geomspace(1, 10, 24)), original, atol=1e-10)
        np.testing.assert_allclose(rasta(p*np.exp(2*mod)), 3*original, atol=1e-10)
        native = np.exp(mod*np.linspace(1, 2, 64))*np.linspace(.7, 1.1, 64)
        cleaned = rasta_features(native)
        np.testing.assert_allclose(rasta_features(native*np.geomspace(1, 10, 64)), cleaned, atol=1e-10)
        np.testing.assert_allclose(rasta_features(native*np.exp(2*mod*np.linspace(1, 2, 64))),
                                   3*cleaned, atol=1e-10)

    def test_rhythm_gain_and_polarity_invariance(self):
        rng = np.random.default_rng(42)
        h = (rng.normal(size=(3, 2970))+1j*rng.normal(size=(3, 2970))).astype(np.complex64)
        a = folded_power(h, check_flip=True).astype(float)
        b = folded_power(h.conj(), check_flip=True).astype(float)
        np.testing.assert_allclose(a, b, atol=2e-8, rtol=2e-6)
        reference = rhythm(a)
        for power in (b, 25*a):
            for first, second in zip(reference, rhythm(power)):
                np.testing.assert_allclose(first, second, rtol=0, atol=1e-6)

    def test_wavelet_scattering_stability(self):
        t = np.arange(285)/RATE
        x = np.column_stack([2+np.sin(2*np.pi*f*t) for f in (.5, 1, 1.5, 2)])
        base = scattering(x)
        np.testing.assert_array_equal(base, scattering(x))
        self.assertTrue(np.isfinite(base).all())
        shifted = scattering(np.roll(x, 1, axis=0))
        self.assertLess(np.linalg.norm(shifted[40:-40]-base[40:-40]), 2*np.linalg.norm(np.diff(x, axis=0)))
        np.testing.assert_allclose(shifted[60:-60], np.roll(base, 1, axis=0)[60:-60], atol=.003)

    def test_inner_loro_zero_leakage(self):
        rng = np.random.default_rng(42)
        x = {'noise': rng.normal(size=(810, 12))}
        xx = rng.normal(size=(810, 50, 4))
        targets = (rng.normal(size=(810, 50, 3)), rng.normal(size=(810, 50, 51)))
        for room in ROOMS:
            source, held, inner = split(ALL, room)
            for train, val in inner:
                self.assertNotIn(room, ROOM[train])
                self.assertNotIn(room, ROOM[val])
                self.assertFalse(set(PERSON[train]) & set(PERSON[val]))
            fitted, compiled = tune_classifier(x, ('noise',), source, inner)
            corrupted = {'noise': x['noise'].copy()}
            corrupted['noise'][held] += 1e6
            check, revised = tune_classifier(corrupted, ('noise',), source, inner)
            self.assertEqual(fitted, check)
            np.testing.assert_array_equal(compiled, revised)
            a, (q,) = standardized_blocks(x, ('noise',), source, [held])
            z = classifier(a, LABEL[source], fitted['c']).decision_function(q)
            self.assertLess((softmax(z, axis=1).argmax(1)==LABEL[held]).mean(), .075)
            bases = [pca_basis(targets[1], tr) for tr, _ in inner]
            alpha, _ = choose_ridge(xx, targets, inner, bases)
            pred, truth = fit_ridge(xx, targets, source, held, pca_basis(targets[1], source), alpha, {'noise':xx})
            r2 = 1-np.mean((pred['noise']-truth)**2)/np.var(truth)
            self.assertLess(abs(r2), .02)


if __name__ == '__main__':
    unittest.main(verbosity=2)
