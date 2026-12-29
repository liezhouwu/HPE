"""Synthetic checks for the source-only aligned Doppler protocol."""
import unittest
from pathlib import Path

import numpy as np
import torch

import screen as s


class ProtocolTests(unittest.TestCase):
    def test_window_shift_and_recording_boundaries(self):
        self.assertEqual((s.TARGET_FRAMES[0], s.TARGET_FRAMES[-1]), (10, 285))
        self.assertEqual(len(np.unique(s.TARGET_FRAMES)), 50)
        a, b = (s.window_indices(lag) for lag in (0, 4))
        self.assertEqual(a.shape, (50, 64))
        self.assertEqual((a.min(), a.max(), b.min(), b.max()), (73, 2886, 113, 2926))
        np.testing.assert_array_equal(b-a, 40)
        self.assertTrue(np.all((b >= 0) & (b < s.PACKETS)))
        with self.assertRaises(ValueError):
            s.spectrum(np.zeros((3, 114, 2*s.PACKETS), np.float32), 4)
        with self.assertRaises(ValueError):
            s.cache_path(Path('.'), ('E04', 'S31', 'A01'))
        with self.assertRaises(ValueError):
            s.cache_path(Path('.'), ('E02', 'S01', 'A01'))

    def test_spectral_direction_and_dc(self):
        k = np.arange(s.PACKETS, dtype=np.float64)
        for sign, index in ((1, 20), (-1, 11)):
            wave = np.exp(2j*np.pi*sign*5*k/64)
            seq = np.broadcast_to(wave, (3, 114, s.PACKETS))
            spec = s.spectrum(seq, 4)
            self.assertEqual(spec.shape, s.SPEC_SHAPE)
            self.assertEqual(spec.dtype, np.float32)
            np.testing.assert_array_equal(spec.argmax(axis=-1), index)
            np.testing.assert_allclose(s.spectrum(seq+(1e4+1e4j), 4), spec, atol=2e-6, rtol=0)
            np.testing.assert_allclose(s.spectrum(seq.conj(), 4), spec[..., ::-1], atol=2e-6)
        real = np.broadcast_to(np.cos(2*np.pi*20*k/64), (3, 114, s.PACKETS))
        np.testing.assert_array_equal(s.spectrum(real, 4).argmax(axis=-1), 19)

    def test_geometric_median_objective_and_coincident_points(self):
        y = np.zeros((5, 17, 3), np.float32)
        y[:, 1:, 0] = np.array([-10., 0., 0., 0., 40.])[:, None]
        med = s.geometric_median(y)
        np.testing.assert_allclose(med, 0, atol=3e-6)
        score = lambda p: np.linalg.norm(y-p, axis=-1).mean()
        self.assertLess(score(med), score(y.mean(axis=0)))
        # Mean already coincides with one sample; it must still be allowed to move.
        y[:, 1:, 0] = np.array([-10., 0., 0., 1., 4.5])[:, None]
        y = np.concatenate([y, y[[-1]]])
        self.assertLessEqual(score(s.geometric_median(y)), score(y.mean(axis=0)))
        symmetric = np.zeros((3, 17, 3), dtype=np.float32)
        symmetric[0, 1:, 0], symmetric[2, 1:, 0] = -1, 1
        np.testing.assert_array_equal(s.geometric_median(symmetric), 0)

    def test_fit_scale_and_root(self):
        fit = torch.zeros(1, 2, 3, 114, 32)
        fit[0, 0] = torch.tensor([1., 4., 12.])[:, None, None]
        fit[0, 1] = torch.tensor([3., 8., 18.])[:, None, None]
        scale = s.fit_scale(fit)
        torch.testing.assert_close(scale[0].flatten(), torch.tensor([2., 6., 15.]))
        torch.testing.assert_close(scale[1].flatten(), torch.tensor([1., 2., 3.]))
        z = s.standardize(fit[0, 1:] + 100, scale)
        self.assertGreater(z.min().item(), 30.)
        model = s.TemporalDetrendPose()
        self.assertEqual(model.positions.shape, (152, 48))
        model.mean_pose.fill_(1)
        out = model(z)
        self.assertEqual(out.shape, (1, 17, 3))
        self.assertTrue(torch.all(out[:, 0] == 0))

    def test_fold_and_shuffle(self):
        allowed = {f'S{i:02}' for i in range(1, 31)}
        for room_idx, room in enumerate(s.ROOMS):
            split = s.split_fold(42, room)
            self.assertEqual([len(split[x]) for x in ('fit', 'select', 'held')], [16, 4, 10])
            self.assertEqual(set().union(*map(set, split.values())), allowed)
            self.assertEqual(set(split['held']), {f'S{i:02}' for i in range(10*room_idx+1, 10*room_idx+11)})
        shuffle = s.shuffle_frames(3, 42).reshape(3, 50).numpy()
        for i, perm in enumerate(shuffle):
            expected = np.arange(i*50, (i+1)*50)
            np.testing.assert_array_equal(np.sort(perm), expected)
            self.assertFalse(np.array_equal(perm, expected))
        np.testing.assert_array_equal(shuffle.flatten(), s.shuffle_frames(3, 42))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
