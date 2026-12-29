"""Synthetic protocol regressions; no dataset files are opened."""
import unittest
from unittest.mock import patch

import numpy as np

import run_probe as p


class ProbeTests(unittest.TestCase):
    def test_loo_no_leakage(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(27,50,6))
        y = x @ rng.normal(size=(6,51)) + rng.normal(size=(27,50,51))*.3
        test = 13
        train, inner = p.action_splits(test)
        np.testing.assert_array_equal(np.concatenate([v for _,v in inner]),train)
        for f,v in inner:
            self.assertEqual(set(f)|set(v),set(train))
            self.assertFalse(set(f)&set(v))
        a, cv, fits = p.fit_loo_view(x,y,test)
        constant = p.fold_baseline(y[train])
        x[test],y[test] = 1e6,-1e6
        b, cv2, fits2 = p.fit_loo_view(x,y,test)
        self.assertEqual((a,cv),(b,cv2))
        np.testing.assert_array_equal(constant,p.fold_baseline(y[train]))
        for a in p.ALPHAS:
            for var in ('mu','sigma','intercept','weights'):
                np.testing.assert_array_equal(getattr(fits[a],var),getattr(fits2[a],var))

    def test_feature_slices(self):
        x = np.arange(2*50*171).reshape(2,50,171)
        v = p.feature_views(x)
        np.testing.assert_array_equal(v['amp_only'],x[...,:57])
        np.testing.assert_array_equal(v['cross_phase_only'],x[...,57:])
        np.testing.assert_array_equal(np.concatenate((v['amp_only'],v['cross_phase_only']),axis=-1),v['full_171'])

    def test_test_shuffle_invariance_on_constant(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(50,5))
        y = x @ rng.normal(size=(5,51))
        ridge = p.ridge_grid(x,y,(10,))[10]
        order = p.shared.permutations(1)[0]
        self.assertFalse(np.array_equal(order,np.arange(50)))
        w = ridge.weights.copy()
        orig, shuffled = ridge.predict_ordered_and_shuffled(x,order)
        np.testing.assert_allclose(shuffled,orig[order],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(ridge.weights,w)
        orig, shuffled = ridge.predict_ordered_and_shuffled(np.zeros_like(x),order)
        np.testing.assert_array_equal(orig,shuffled)

    def test_e04_guard(self):
        with patch.object(p.step14,'read_record') as read:
            for key in [('E04','S01','A01'),('E04','S31','A01'),
                        *((r,f'S{i}','A01') for r in p.data.ROOMS for i in range(31,41))]:
                with self.assertRaises(ValueError):
                    p.read_record(key)
            read.assert_not_called()

    def test_suffix_metric_agrees_on_periodic_data(self):
        rng = np.random.default_rng(7)
        pred, truth = rng.normal(size=(2,3,5,51))
        small = p.suffix_stats(np.tile(pred,(1,3,1)),np.tile(truth,(1,3,1)))
        full = p.shared.summarize(np.tile(pred,(1,10,1)),np.tile(truth,(1,10,1)))
        for name in full:
            factor = 50/15 if name in ('rel_dyn','rel_zero') else 1
            np.testing.assert_allclose(small[name]*factor,full[name],atol=1e-10,rtol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
