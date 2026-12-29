"""Synthetic tests; never open the recording cache."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import diagnostic as d


def trajectory():
    rng = np.random.default_rng(42)
    return rng.normal(0, .18, (50, 16, 3)), rng.normal(0, .10, (50, 3))


class DiagnosticTests(unittest.TestCase):
    def test_gt_ssm_invariance(self):
        rel, root = trajectory()
        q, _ = np.linalg.qr(np.random.default_rng(17).normal(size=(3, 3)))
        if np.linalg.det(q) > 0:
            q[:, 0] *= -1
        self.assertLess(np.linalg.det(q), 0)
        a, m = d.gt_ssms(rel, root)
        ar, mr = d.gt_ssms(rel @ q, root @ q)
        ars, mrs = d.gt_ssms(2.5 * rel @ q, 2.5 * root @ q)
        for x in (ar, ars):
            np.testing.assert_allclose(a, x, rtol=0, atol=1e-5)
        np.testing.assert_allclose(m, mr, rtol=0, atol=1e-5)
        np.testing.assert_allclose(m[[0, 2]], mrs[[0, 2]], rtol=0, atol=1e-5)
        for ch in (1, 3):
            self.assertGreater(np.abs(m[ch] - mrs[ch]).max(), .05)

    def test_static_root_and_zero_env(self):
        rel, root = trajectory()
        a, m = d.gt_ssms(rel, np.zeros_like(root))
        for ssm in (a, m):
            self.assertEqual(ssm.shape, (4, 50, 50))
            self.assertEqual(ssm.dtype, np.float32)
            self.assertTrue(np.isfinite(ssm).all())
            self.assertFalse(ssm[2:].any())
        scaled = torch.full((2, 50, 10), 2.)
        env, ssm = d.arm_inputs(d.SCALE_ZERO, scaled, torch.from_numpy(a)[None].repeat(2, 1, 1, 1), None)
        model = d.step12.SSMDecodePose(np.zeros((16, 3), dtype=np.float32))
        seen = []
        with model.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone())):
            for mode in d.MODES:
                d.step12.predict(model, env, ssm, mode, torch.from_numpy(d.step12.permutations(2)))
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(torch.count_nonzero(x).item() == 0 for x in seen))
        self.assertTrue(torch.all(scaled == 2))

    def test_e04_guard(self):
        bad = [('E04', 'S01', 'A01'), ('E04', 'S31', 'A01'), ('E01', 'S11', 'A01')]
        bad += [(room, f'S{i}', 'A01') for room in d.step12.ROOMS for i in range(31, 41)]
        with patch.object(d.step12, 'load_record') as read:
            for key in bad:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    d.oracle_record(key)
            read.assert_not_called()

    def test_fold_coverage(self):
        held_all = []
        for room in d.step12.ROOMS:
            fold = d.step12.split_fold(room)
            self.assertEqual([len(fold[k]) for k in ('fit', 'select', 'held')], [16, 4, 10])
            self.assertEqual(len(set().union(*fold.values())), 30)
            held_all.extend(fold['held'])
        self.assertEqual(len(set(held_all)), 30)
        self.assertEqual(len(set(d.step12.KEYS)), 810)
        for key in d.step12.KEYS:
            d.validate_key(key)


if __name__ == '__main__':
    unittest.main(verbosity=2)
