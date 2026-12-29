import unittest

import numpy as np
import torch

from replicate import agreement, binned_gate, optimal_gain, packet_views, smooth


class ReplicateControls(unittest.TestCase):
    def test_packet_views_are_disjoint_and_preserve_order(self):
        x = torch.arange(10).view(1, 1, 1, 10)
        a, b = packet_views(x)
        self.assertEqual(a.flatten().tolist(), [0, 0, 2, 2, 4, 4, 6, 6, 8, 8])
        self.assertEqual(b.flatten().tolist(), [1, 1, 3, 3, 5, 5, 7, 7, 9, 9])

    def test_smoothing_never_crosses_clips_or_wraps_time(self):
        x = np.array([[[0.], [0.], [4.]], [[4.], [4.], [4.]]])
        np.testing.assert_array_equal(smooth(x).ravel(), [0, 1, 3, 4, 4, 4])

    def test_gain_clipping_and_optimum(self):
        x = np.ones((2, 4, 3))
        for ratio, expected in ((-2, 0), (0.25, 0.25), (2, 1)):
            self.assertEqual(optimal_gain(x, ratio*x), expected)
            np.testing.assert_array_equal(optimal_gain(x, ratio*x, axis=-1), np.full((2, 4), expected))

    def test_agreement_gates_reliable_frames_under_positive_control(self):
        x = np.tile([1., 0., 0.], (8, 1))
        cosine = np.linspace(-1, 1, 8)
        b = np.stack((cosine, np.sqrt(1-cosine**2), np.zeros_like(cosine)), axis=-1)
        q = agreement(x, b)
        truth = (cosine > 0)[:, None]*x
        edges, gains = binned_gate(q, x, truth)
        np.testing.assert_allclose(gains, [0, 0, 1, 1])
        predict = lambda z: x*gains[np.searchsorted(edges, z, side='right')][..., None]
        np.testing.assert_array_equal(predict(q), truth)
        self.assertGreater(np.square(predict(np.roll(q, 4))-truth).mean(), 0.3)


if __name__ == '__main__':
    unittest.main()
