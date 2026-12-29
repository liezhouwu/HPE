import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import spearmanr
import probe


class StructuralProbeTests(unittest.TestCase):
    def test_ssm_orthogonal_and_polarity_invariance(self):
        rng=np.random.default_rng(42)
        for combined,widths in ((False,(24,)),(True,(12,12,12))):
            x=np.concatenate([rng.normal(size=(50,w)) for w in widths],axis=1)
            original=probe.cosine_ssm(x,combined)
            transformed=[]
            for w in widths:
                q,_=np.linalg.qr(rng.normal(size=(w,w)))
                q[:,-1]*=-1 # orthogonal reflection, determinant -1
                transformed.append(rng.normal()*x[:,sum(widths[:len(transformed)]):sum(widths[:len(transformed)+1])]@q)
            y=np.concatenate(transformed,axis=1)
            np.testing.assert_allclose(probe.cosine_ssm(y,combined),original,atol=1e-10,rtol=1e-10)

    def test_ssm_pair_masks_and_controls(self):
        non=probe.pair_masks()['non_overlap']; long=probe.pair_masks()['long_range']
        self.assertTrue(all(abs(i-j)>=2 and not probe.packet_overlap([i],[j])[0,0] for i,j in zip(*non)))
        self.assertTrue(all(abs(i-j)>=5 for i,j in zip(*long)))
        self.assertTrue(set(zip(*long)) < set(zip(*non)))
        t=np.arange(50); y=np.sin(2*np.pi*t/17)+.17*np.sin(2*np.pi*t/7)
        x=np.stack([y,np.cos(y),y*y],axis=1)
        # Scalar target-distance structure is represented directly by the same trajectory.
        yy=np.repeat(y[:,None],16,axis=1); sy=-np.abs(yy[:,None,:]-yy[None,:,:]).mean(axis=-1)
        base=probe.corr_pairs(probe.cosine_ssm(x),sy,'long_range')
        roll=probe.corr_pairs(probe.cosine_ssm(np.roll(x,25,axis=0)),sy,'long_range')
        shuffle=np.random.default_rng(42).permutation(50)
        sh=probe.corr_pairs(probe.cosine_ssm(x[shuffle]),sy,'long_range')
        self.assertGreater(base,.9);self.assertLess(roll,base);self.assertLess(sh,base)

    def test_level15_split_integrity_and_guard(self):
        folds=probe.split_actions(); self.assertEqual(len(folds),3)
        large=set(a for a in probe.ACTIONS if a not in probe.STATIC); small=set(probe.STATIC)
        tests=[]
        for f in folds:
            train,test=set(f['train']),set(f['test']);tests.append(test)
            self.assertFalse(train&test);self.assertEqual(len(train),18);self.assertEqual(len(test),9)
            self.assertEqual(len(test&large),6);self.assertEqual(len(test&small),3)
        self.assertEqual(set.union(*tests),set(probe.ACTIONS))
        self.assertFalse(tests[0]&tests[1]);self.assertFalse(tests[1]&tests[2]);self.assertFalse(tests[0]&tests[2])
        for bad in ('S31','S40','E04','../S01'):
            with self.assertRaises(ValueError):probe.recording_keys([bad])
        with patch.object(probe,'read_recording') as read:
            with self.assertRaises(ValueError):probe.feature_recording(Path('unused'),('E04','S31','A01'))
            read.assert_not_called()
        keys=probe.recording_keys(probe.DEFAULT_SUBJECTS)
        self.assertEqual(len(keys),243)
        self.assertEqual(len({s for _,s,_ in keys}),9)
        self.assertTrue(all(probe.SUBJECT_ROOM[s]==r for r,s,_ in keys))


if __name__=='__main__':unittest.main()
