import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import probe


class TestProbe(unittest.TestCase):
    def test_spatial_phase_and_invariance(self):
        # Sign ramps give identical magnitudes exactly, and distinct delay bins.
        base = np.ones((2,3,114,32),dtype=np.complex64)
        # Sign flip slope places the second pulse far from the first delay tap.
        ramp = ((-1.)**np.arange(114)).astype(np.float32)
        shifted = base*ramp[None,None,:,None]
        a,b = probe.features(base),probe.features(shifted)
        np.testing.assert_array_equal(a['feat_mag'],b['feat_mag'])
        for key in ('feat_dyn_cir','feat_cross_phase'):
            self.assertGreater(np.max(np.abs(a[key]-b[key])),.1)
        # A within-crop delay must also move the CIR peak (not only reduce its power).
        phase = np.exp(-2j*np.pi*6*np.arange(114)/128).astype(np.complex64)
        translated = probe.features(base*phase[None,None,:,None])['feat_dyn_cir']
        self.assertEqual(np.argmax(a['feat_dyn_cir'].reshape(2,3,32,4)[0,0,:,0]),16)
        self.assertEqual(np.argmax(translated.reshape(2,3,32,4)[0,0,:,0]),22)
        rng = np.random.default_rng(42)
        d = (rng.normal(size=base.shape)+1j*rng.normal(size=base.shape)).astype(np.complex64)
        a,b = probe.features(d),probe.features(d*np.complex64(np.exp(.7j)))
        for key in ('feat_dyn_cir','feat_cross_phase'):
            np.testing.assert_allclose(a[key],b[key],rtol=0,atol=1e-5)
        self.assertEqual({k:v.shape[-1] for k,v in a.items()},probe.DIMS)

    def test_fit_only_ridge_against_direct_solve(self):
        rng = np.random.default_rng(42)
        for n,d in ((30,8),(8,30)):
            x = rng.normal(size=(n,d)); y = rng.normal(size=(n,4)); test = rng.normal(10,2,(3,d))
            m = probe.Ridge(x,y)
            np.testing.assert_allclose(m.mu,x.mean(0))
            np.testing.assert_allclose(m.sigma,x.std(0))
            z = (x-x.mean(0))/x.std(0); alpha = 10
            weights = np.linalg.solve(z.T@z+alpha*np.eye(d),z.T@(y-y.mean(0)))
            np.testing.assert_allclose(m.predict(test,alpha),(test-x.mean(0))/x.std(0)@weights+y.mean(0),atol=1e-10)
            np.testing.assert_allclose(m.predict(test*100,alpha)[0],m.predict((test*100)[:1],alpha)[0])

    def test_scope_and_split_isolation(self):
        keys = probe.recording_keys(probe.DEFAULT_SUBJECTS)
        self.assertEqual(len(keys),243)
        with patch.object(probe,'read_recording') as raw:
            for key in [('E04','S31','A01'),('E02','S01','A01'),('E01','S01','../A01')]:
                with self.assertRaises(ValueError): probe.read_one(Path('unused'),key)
            raw.assert_not_called()
        for bad in ('S31','S00','E04','../S01'):
            with self.assertRaises(ValueError): probe.recording_keys([bad])
        for lag in (0,4):
            idx = probe.windows(lag)
            self.assertEqual(idx.shape,(50,64))
            self.assertTrue(idx.min()>=0 and idx.max()<2970)
            self.assertTrue(probe.packet_overlap([24],[25],lag)[0,0])
            for fit,test in probe.local_splits(probe.L1_BLOCK):
                self.assertFalse(probe.packet_overlap(fit,test,lag).any())
                self.assertFalse(np.intersect1d(idx[fit],idx[test]).size)
            for level in (probe.L1_ODD,probe.L1_BLOCK):
                for fit,test in probe.local_splits(level):
                    for a,b in probe.inner_blocks(fit,lag):
                        self.assertFalse(probe.packet_overlap(a,b,lag).any())
                        self.assertFalse(np.isin(np.r_[a,b],test).any())
        for level,n in ((probe.L2,9),(probe.L3,3)):
            folds = list(probe.people_folds(keys,level)); self.assertEqual(len(folds),n)
            for _,fit,test,splits in folds:
                self.assertFalse(set(fit)&set(test))
                for a,b in splits:
                    self.assertFalse(set(a)&set(b))
                    self.assertTrue(set(a+b)<=set(fit))

    def test_zero_dynamic_baseline(self):
        y = np.random.default_rng(42).normal(size=(3,50,51))
        pred = np.zeros_like(y)
        keys = [('E01','S01','A01')]*3
        scores = probe.error_stats(pred,y,probe.L3)
        overall = probe.summarize(scores,np.ones(3,bool),np.ones(3,bool))
        for name in (probe.REL_DYN,probe.REL_POOL,probe.ROOT_DYN,probe.ROOT_POOL):
            self.assertAlmostEqual(overall[name],0)


if __name__ == '__main__':
    unittest.main()

