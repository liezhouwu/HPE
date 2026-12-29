"""Numerical and split-isolation tests; does not open caches or checkpoints."""
import unittest
from unittest.mock import patch

import numpy as np

import run_audit as a


class AuditTests(unittest.TestCase):
    def test_mse_orthogonal_decomposition(self):
        rng=np.random.default_rng(1)
        pred=rng.normal(size=(50,16,3)); gt=rng.normal(size=(50,16,3)); anchor=rng.normal(size=(16,3))
        d=a.mse_decomposition(pred,gt,anchor)
        self.assertAlmostEqual(d['mse_total_m2'],d['mse_static_m2']+d['mse_dynamic_m2'],places=12)
        self.assertLess(abs(d['mse_total_m2']-d['mse_static_m2']-d['mse_dynamic_m2']),1e-10)

    def test_beta_star_and_cosine(self):
        rng=np.random.default_rng(2)
        gt=rng.normal(size=(50,16,3)); gt-=gt.mean(0)
        for scale,beta,cos in ((2,.5,1),(-1,-1,-1)):
            metrics=a.dynamic_direction_metrics(scale*gt,gt)
            self.assertAlmostEqual(metrics['beta_star'],beta,places=7)
            self.assertAlmostEqual(metrics['dynamic_direction_cosine'],cos,places=7)

    def test_diff1_constant_zero(self):
        x=np.ones((50,171))
        f=a.feature_pack(x,0.)
        self.assertEqual(np.sqrt(np.mean(np.diff(x[:,:57],axis=0)**2)),0.)
        self.assertEqual(f['amp_57_diff1_rms'].max(),0.)
        self.assertEqual({k:v.shape[-1] for k,v in f.items()},
                         {'full_171_rms':171,'amp_57_rms':57,'cross_phase_114_rms':114,
                          'amp_57_diff1_rms':57,'amp_57_dyn_pack':115})

    def test_loro_classifier_no_leakage(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(60,12)); y=np.tile(np.arange(3),20)
        fit=np.arange(36); select=np.arange(36,48); held=np.arange(48,60)
        first=a.fit_classifier(x,y,fit,select,task='action')
        changed=x.copy(); changed[held]=1e6
        second=a.fit_classifier(changed,y,fit,select,task='action')
        np.testing.assert_array_equal(first['mu'],second['mu'])
        np.testing.assert_array_equal(first['sigma'],second['sigma'])
        np.testing.assert_array_equal(first['model'].coef_,second['model'].coef_)
        np.testing.assert_array_equal(first['model'].intercept_,second['model'].intercept_)
        self.assertEqual(first['selected_C'],second['selected_C'])

    def test_e04_guard(self):
        with patch.object(a.step14.tta,'read_record') as read:
            keys=[('E04','S01','A01'),('E04','S31','A01')]
            keys += [(r,f'S{i}','A01') for r in a.ROOMS for i in range(31,41)]
            for key in keys:
                with self.assertRaises(ValueError): a.read_record(key)
            read.assert_not_called()


if __name__=='__main__': unittest.main(verbosity=2)
