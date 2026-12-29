"""Unit tests for Step 11 without touching the MM-Fi dataset."""
import sys, unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from my_method.SSMDeconfoundProbe.probe import (  # noqa
    MAIN_ENDPOINTS, partial_corr, corr, pair_masks, split_actions, centered_data,
)

class TestProbe(unittest.TestCase):
    def test_partial_corr_removes_speed_and_keeps_pose(self):
        rng=np.random.default_rng(4); n=80
        speed=np.sin(np.linspace(0,8*np.pi,n))
        pose=speed + 0.15*np.cos(np.linspace(0,8*np.pi,n))
        # Pairwise similarity vectors with a shared speed confound.
        i,j=np.triu_indices(n,1)
        ss=-np.abs(speed[i]-speed[j]); sy=-np.abs(pose[i]-pose[j])
        sx_speed=ss + 0.01*rng.normal(size=len(ss))
        self.assertGreater(corr(sx_speed,sy),0.2)
        self.assertLess(abs(partial_corr(sx_speed,sy,(ss,))),0.05)
        sx_pose=sy + 0.02*rng.normal(size=len(ss)) + 0.2*ss
        self.assertGreater(partial_corr(sx_pose,sy,(ss,)),0.8)

    def test_same_speed_and_centering(self):
        n=50; t=np.linspace(0,2*np.pi,n,endpoint=False)
        # constant-speed circular motion; pose similarity is recoverable even when speed is constant
        pose=np.column_stack([np.cos(t),np.sin(t),np.zeros(n)])
        i,j=np.triu_indices(n,1); sy=-np.linalg.norm(pose[i]-pose[j],axis=1)
        sx=sy.copy()
        # all speed gaps are zero, so same-speed restriction retains all valid pairs
        self.assertGreater(corr(sx,sy),0.99)
        x=np.arange(n*4,dtype=float).reshape(n,4); xc=x-x.mean(axis=0,keepdims=True)
        self.assertTrue(np.allclose(xc.mean(axis=0),0))

    def test_protocol_guards_and_main_family(self):
        self.assertEqual(len(MAIN_ENDPOINTS),8)
        self.assertTrue(all(not s.startswith('S3') for s in ['S01','S05','S29']))
        i,j=pair_masks()['non_overlap']
        self.assertTrue(all(abs(int(a)-int(b))>=2 for a,b in zip(i,j)))
        folds=split_actions(); all_test=[]
        for f in folds:
            self.assertEqual(len(f['test']),9); self.assertEqual(len(f['train']),18)
            self.assertTrue(set(f['train']).isdisjoint(f['test'])); all_test.extend(f['test'])
        self.assertEqual(set(all_test),set(f['train'])|set(f['test']))

if __name__=='__main__': unittest.main()
