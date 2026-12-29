"""Protocol acceptance tests; no MM-Fi recordings are opened."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run_probe as probe


class ProbeTests(unittest.TestCase):
    def test_stft_doppler_flip_invariance(self):
        rng = np.random.default_rng(42)
        a = rng.uniform(0, 5, (3, 114, 2970))
        h = a * np.exp(1j * rng.uniform(-np.pi, np.pi, a.shape))
        c = h * np.roll(h, 1, axis=0).conj()
        grid = probe.spectrogram(a, h, c)
        self.assertEqual(grid.shape, (5, 24, 50))
        self.assertEqual(grid.dtype, np.float32)
        self.assertTrue(np.isfinite(grid).all())
        self.assertTrue((grid > 0).all())
        np.testing.assert_allclose(grid, probe.spectrogram(a, h.conj(), c.conj()), atol=1e-10, rtol=0)
        zero = np.zeros_like(a)
        np.testing.assert_array_equal(probe.spectrogram(a*0+1, zero+1j, zero+2j), np.zeros_like(grid))


    def test_spec_norm_fit_only(self):
        x = np.arange(4*5*24*50, dtype=np.float32).reshape(4, 5, 24, 50)
        fit = np.array([0, 2])
        mean, std = probe.fit_spec_norm(x[fit])
        self.assertEqual(mean.shape, (5, 24, 1))
        self.assertEqual(std.shape, (5, 24, 1))
        self.assertAlmostEqual(float(mean[0, 0, 0]), 6024.5)
        x[[1, 3]] = 1e6
        for a, b in zip((mean, std), probe.fit_spec_norm(x[fit])):
            np.testing.assert_array_equal(a, b)

    def test_inner_loro_no_held_leakage(self):
        rng = np.random.default_rng(19)
        n = 27
        rooms = np.repeat(['E01', 'E02', 'E03'], n)
        actions = np.tile(probe.shared.ACTIONS, 3)
        actions = np.array(actions, dtype='<U3')
        spec = rng.normal(size=(3*n, 5, 24, 50)).astype(np.float32)
        tf105 = rng.normal(size=(3*n, 105))
        y = rng.normal(scale=.05, size=(3*n, 50, 16, 3)).astype(np.float32)
        source = np.flatnonzero(rooms != 'E03')
        a, am = probe.fit_fold(spec, tf105, y, actions, rooms, source, device='cpu', epochs=1)
        spec[2*n:] = 1e6
        tf105[2*n:] = -1e6
        y[2*n:] = 1e6
        actions[2*n:] = 'A99'
        b, bm = probe.fit_fold(spec, tf105, y, actions, rooms, source, device='cpu', epochs=1)
        self.assertEqual(am, bm)
        self.assertEqual(len(am['cnn_grid']), 120)
        self.assertEqual(len(am['fusion_grid']), 30)
        self.assertEqual(len(a), 3)
        self.assertEqual({(d['train_room'], d['val_room']) for d in am['directions']},
                         {('E01', 'E02'), ('E02', 'E01')})
        for (m1, mean1, std1), (m2, mean2, std2) in zip(a, b):
            np.testing.assert_array_equal(mean1, mean2)
            np.testing.assert_array_equal(std1, std2)
            for name, value in m1.state_dict().items():
                self.assertTrue(torch.equal(value, m2.state_dict()[name]), name)
        single = probe.cnn_logits(a[0], spec[:1])
        np.testing.assert_allclose(single, probe.cnn_logits(a[0], spec[[0, 2*n]])[:1], atol=2e-6, rtol=0)

    def test_e04_guard(self):
        key = ('E01', 'S01', 'A01')
        with patch.object(probe.tf, 'raw_read') as reader, patch.object(Path, 'resolve') as resolve, patch.object(np, 'load') as load:
            for bad in [('E04', 'S01', 'A01'), ('E01', 'S11', 'A01'), ('E01', 'S01', 'A99'),
                        *(('E01', f'S{i:02d}', 'A01') for i in range(31, 41))]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    probe.read_spec(Path('data'), bad)
            for component in ['e04', 'env_lag4', 'csi_cache', *(f's{i:02d}' for i in range(31, 41))]:
                path = Path('data') / component
                with self.subTest(path=path), self.assertRaises(ValueError):
                    probe.read_spec(path, key)
                with self.subTest(cache=path), self.assertRaises(ValueError):
                    probe.feature_cache(path / 'cache.npz', 'data', 1)
            reader.assert_not_called()
            resolve.assert_not_called()
            load.assert_not_called()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)




