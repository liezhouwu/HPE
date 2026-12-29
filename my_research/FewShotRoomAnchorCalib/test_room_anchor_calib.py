"""Synthetic-only tests for the anchor protocol and the historical metrics."""
import unittest

import numpy as np

from run_room_anchor_calib import anchors_from_error, eligible, history_eval, holm, shift, trial_errors


class RoomAnchorTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.gt = rng.normal(0,350,(8,50,17,3))
        self.pred = self.gt + rng.normal(0,70,self.gt.shape)

    def test_translation_invariant_relative_and_pa(self):
        metric = history_eval().metric_arrays
        original = metric(self.pred,self.gt)
        moved = metric(self.pred + np.array([300.,-50.,100.]),self.gt)
        for key in ('rel_mpjpe_mm','pa_mpjpe_mm'):
            self.assertLess(float(np.max(np.abs(original[key]-moved[key]))),1e-9)

    def test_all_rooms_exclude_anchor_and_include_only_nine_others(self):
        for i in range(3):
            people = np.arange(10*i+1,10*i+11)
            for n in (1,27):
                anchors = np.repeat(people,n)
                k = eligible(anchors,people)
                np.testing.assert_array_equal(k.sum(0),9*n)
                np.testing.assert_array_equal(k.sum(1),9)
                for j,s in enumerate(people):
                    self.assertNotIn(s,anchors[k[:,j]])
                    self.assertEqual(set(anchors[k[:,j]]),set(people)-{s})

    def test_injected_bias_recovered_by_correct_axes(self):
        y = self.gt.reshape(2,4,50,17,3)
        b = np.array([300.,-50.,100.])
        p = y + b
        for delta in anchors_from_error(p-y).values():
            np.testing.assert_allclose(delta,np.broadcast_to(-b,delta.shape),atol=1e-12,rtol=0)
            a1 = p + shift(delta[0],'A1')
            a2 = p + shift(delta[0],'A2')
            np.testing.assert_allclose(a1[...,0],y[...,0],atol=1e-12,rtol=0)
            np.testing.assert_array_equal(a1[...,1:],p[...,1:])
            np.testing.assert_allclose(a2,y,atol=1e-12,rtol=0)

    def test_batched_errors_match_historical_metrics(self):
        e = self.pred-self.gt
        d = np.array([[0.,0.,0.],[300.,-50.,100.],[-70.,0.,0.]])
        m = history_eval().metric_arrays
        expected = []
        for a in d:
            ex = m(self.pred+a,self.gt)
            expected.append([*[ex[k].mean() for k in ('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')],
                             *np.sqrt(ex['root_mse_xyz_mm2'].mean(0))])
        actual = trial_errors(e,d,expected[0][2:4])
        np.testing.assert_allclose(actual,expected,atol=1e-9,rtol=0)

    def test_holm_keeps_original_test_order_and_monotonicity(self):
        np.testing.assert_allclose(holm([.04,.001,.3,.02]),[.08,.004,.3,.06])


if __name__ == '__main__':
    unittest.main(verbosity=2)
