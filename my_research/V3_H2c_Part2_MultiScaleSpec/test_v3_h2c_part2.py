"""Synthetic tests for cache physics, model reuse, and source-only routing."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from build_short_window_spec import LONG_STARTS, STARTS, NFFT, spectrum, folded_power
from train_eval_h2c_part2 import BACKBONE, CrossRoomMixStyle, MultiScaleFreqTimeNet, ROOM, ROOMS, split


class Part2Test(unittest.TestCase):
    def test_doppler_flip_dc_and_nyquist(self):
        rng = np.random.default_rng(42)
        shape = (50, 3, 114, 32)
        amp = rng.uniform(0., 2., size=shape)
        h = amp*np.exp(1j*rng.uniform(-np.pi, np.pi, size=shape))
        cross = np.stack((h[:, 0]*h[:, 1].conj(), h[:, 1]*h[:, 2].conj(), h[:, 0]*h[:, 2].conj()), axis=1)
        actual = spectrum(amp, h, cross)
        self.assertEqual(actual.shape, (5, 16, 50))
        np.testing.assert_allclose(actual, spectrum(amp, h.conj(), cross.conj()), rtol=0, atol=1e-6)
        np.testing.assert_allclose(actual, spectrum(amp[..., ::-1], h[..., ::-1], cross[..., ::-1]), rtol=0, atol=1e-6)
        np.testing.assert_array_equal(folded_power(np.full((1, 32), 11+7j)), 0)
        from build_short_window_spec import WINDOW
        nyquist = folded_power(((-1.)**np.arange(32))[None, :])[0, -1]
        self.assertAlmostEqual(nyquist, WINDOW.sum()**2/(NFFT*np.dot(WINDOW, WINDOW)))
        np.testing.assert_array_equal(STARTS+NFFT/2, LONG_STARTS+64)

    def test_native_params_and_evaluation(self):
        torch.manual_seed(42)
        original = BACKBONE.FreqTimeNet(.4, True).eval()
        original_params = sum(p.numel() for p in original.parameters())
        self.assertEqual(original_params, 101216)
        forbidden = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                     nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)
        for dg in (False, True):
            model = MultiScaleFreqTimeNet(.4, dg).eval()
            model.load_state_dict(original.state_dict())
            self.assertEqual(sum(p.numel() for p in model.parameters()), original_params)
            self.assertFalse(any(isinstance(m, forbidden) for m in model.modules()))
            x = torch.randn(2, 5, 24, 50)
            self.assertTrue(torch.equal(original(x), model(x)))
            short = torch.randn(2, 5, 16, 50)
            self.assertEqual(model(short).shape, (2, 27))
            self.assertTrue(torch.equal(model(short), model(short)))

    def test_style_training_and_room_restrictions(self):
        x = torch.randn(4, 5, 6, 8) + torch.arange(4)[:, None, None, None]*10
        cross = torch.tensor([0, 0, 1, 1])
        style = CrossRoomMixStyle()
        style.eval()
        self.assertTrue(torch.equal(style(x, cross), x))
        style.train()
        with patch('random.random', return_value=0.):
            self.assertTrue(torch.equal(style(x, torch.zeros_like(cross)), x))
            with patch.object(torch.distributions.Beta, 'sample', return_value=torch.zeros(4, 1, 1, 1)):
                means = style(x, cross).mean((2, 3))
                for i in range(len(cross)):
                    allowed = x[cross != cross[i]].mean((2, 3))
                    self.assertTrue(torch.isclose(means[i], allowed, atol=1e-5).all(1).any())
        with patch('random.random', return_value=.75):
            self.assertTrue(torch.equal(style(x, cross), x))

    def test_source_only_split(self):
        for room in ROOMS:
            source, held, inner = split(room)
            np.testing.assert_array_equal(np.sort(np.r_[source, held]), np.arange(810))
            np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in inner])), source)
            for train, validation in inner:
                self.assertNotIn(room, ROOM[train])
                self.assertNotIn(room, ROOM[validation])
                self.assertEqual(len(set(train) & set(validation)), 0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
