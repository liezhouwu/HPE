"""Step 16b regression tests using synthetic data only."""
import unittest
from unittest.mock import patch

import numpy as np

import run_probe as probe


class ProbeTests(unittest.TestCase):
    def test_prototype_fit_only_no_leakage(self):
        rng = np.random.default_rng(1)
        actions = np.tile(probe.shared.ACTIONS, 4)
        y = rng.normal(size=(len(actions), 50, 16, 3)).astype(np.float32)
        fit = np.arange(54)
        first = probe.static_prototypes(y, actions, fit)
        changed = y.copy()
        changed[81:] = 1e6
        new_actions = actions.copy()
        new_actions[81:] = 'A01'
        second = probe.static_prototypes(changed, new_actions, fit)
        for name, shape in {'global': (16, 3), 'binary': (2, 16, 3), 'action': (27, 16, 3)}.items():
            self.assertEqual(first[name].shape, shape)
            np.testing.assert_array_equal(first[name], second[name])

    def test_soft_blend_weights_and_bounds(self):
        rng = np.random.default_rng(3)
        for n in (2, 27):
            bank = rng.normal(size=(n, 16, 3))
            np.testing.assert_array_equal(probe.soft_blend(np.eye(n), bank), bank)
            mixture = probe.soft_blend(np.full((1, n), 1/n), bank)[0]
            np.testing.assert_allclose(mixture, bank.mean(0), atol=1e-14, rtol=0)
            self.assertTrue(np.all((mixture >= bank.min(0)) & (mixture <= bank.max(0))))
            with self.assertRaises(ValueError):
                probe.soft_blend(np.zeros((1, n)), bank)

    def test_random_routing_preserves_marginal(self):
        rng = np.random.default_rng(4)
        p = probe.routing_permutation(270)
        np.testing.assert_array_equal(p, probe.routing_permutation(270))
        for n in (2, 27):
            prob = rng.dirichlet(np.ones(n), size=270)
            shuffled = prob[p]
            self.assertFalse(np.array_equal(prob, shuffled))
            np.testing.assert_array_equal(prob[np.argsort(prob[:, 0])], shuffled[np.argsort(shuffled[:, 0])])

    def test_e04_guard(self):
        with patch.object(probe.audit, 'read_record') as read:
            bad = [('E04', 'S01', 'A01'), ('E04', 'S31', 'A01')]
            bad += [(r, f'S{i}', 'A01') for r in probe.shared.ROOMS for i in range(31, 41)]
            for key in bad:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    probe.read_record(key)
            read.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
