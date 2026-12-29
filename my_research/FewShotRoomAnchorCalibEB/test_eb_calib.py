"""Synthetic-only checks; does not load historical code or recorded data."""
import unittest

import numpy as np

from run_eb_calib import ROOMS, anchor_delta, anchor_design, fold_variances, shrink, source_variances, x_offsets


class EBCalibTest(unittest.TestCase):
    def test_unbiased_source_variance_is_room_translation_invariant(self):
        per_subject = np.arange(-9, 10, 2)
        per_clip = np.arange(-13,14)
        x = np.broadcast_to(per_subject[None,:,None] + per_clip[None,None,:], (2,10,27)).copy()
        shifted = x + np.array([-100.,200.])[:,None,None]
        np.testing.assert_array_equal(shifted.mean((1,2)), [-100.,200.])
        actual = source_variances(shifted)
        self.assertEqual(actual,source_variances(x))
        self.assertEqual(actual['df_subject'],18)
        self.assertEqual(actual['df_clip'],538)
        var_subj = 2*np.square(per_subject).sum()/18
        var_clip = 2*(27*np.square(per_subject).sum()+10*np.square(per_clip).sum())/538
        self.assertEqual(actual['sigma_subj2_mm2'],var_subj)
        self.assertEqual(actual['sigma_clip2_mm2'],var_clip)

    def test_prior_never_reads_held_room_x(self):
        x = np.arange(270).reshape(10,27)
        source = {k:x+i*7 for i,k in enumerate(ROOMS)}
        want = fold_variances(source,'E02')
        del source['E02']
        self.assertEqual(want,fold_variances(source,'E02'))
        self.assertEqual(want['source_rooms'],['E01','E03'])

    def test_exact_zero_boundary_and_large_offset(self):
        v = 81.
        d = np.array([-90.,-9.,-3.,0.,3.,9.,90.])
        x,lam = shrink(d,v)
        np.testing.assert_array_equal(lam[1:-1],0.)
        np.testing.assert_array_equal(x[1:-1],0.)
        np.testing.assert_allclose(lam[[0,-1]],0.99,atol=1e-14,rtol=0)
        np.testing.assert_allclose(x[[0,-1]],[-89.1,89.1],atol=1e-12,rtol=0)
        np.testing.assert_array_equal(x_offsets(x)[:,1:],0.)

    def test_exhaustive_clip_and_k_subject_eligibility_and_deltas(self):
        people = [f'S{i:02}' for i in range(1,11)]
        actions = [f'A{i:02}' for i in range(1,28)]
        res = np.arange(270).reshape(10,27)
        for k,n,h in [(None,270,243),(1,10,9),(2,45,36),(3,120,84)]:
            with self.subTest(k=k):
                idx,ids,keep = anchor_design(people,actions,k)
                self.assertEqual(len(ids),n)
                self.assertEqual(len({(tuple(p),a) for p,a in ids}),n)
                np.testing.assert_array_equal(keep.sum(0),h)
                got = anchor_delta(res,k,idx)
                for i,(owners,action) in enumerate(ids):
                    self.assertEqual(set(np.array(people)[keep[i]]),set(people)-set(owners))
                    expected = res[people.index(owners[0]),actions.index(action)] if k is None else res[[people.index(p) for p in owners]].mean()
                    self.assertEqual(got[i],expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
