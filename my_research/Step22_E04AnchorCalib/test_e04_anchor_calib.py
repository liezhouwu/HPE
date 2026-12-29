"""Synthetic Step 22 checks with no dataset reads."""
import unittest

import numpy as np

from run_e04_anchor_calib import ACTIONS, BUDGETS, EB_SCRIPT, PEOPLE, TRIAL_COUNTS, exact_flip, load_file, pool_source_variance, verify_translation


class E04AnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eb = load_file(EB_SCRIPT, 'step22_test_eb')

    def test_exact_two_sided_extremes(self):
        self.assertEqual(exact_flip(np.arange(1, 11)), (2/1024, 2))
        self.assertEqual(exact_flip(-np.ones(10)), (2/1024, 2))
        self.assertEqual(exact_flip(np.zeros(10)), (1., 1024))
        self.assertEqual(exact_flip([1.] + [0.]*9), (1., 1024))

    def test_exhaustive_query_excludes_every_anchor_subject(self):
        for budget, k in BUDGETS.items():
            with self.subTest(budget=budget):
                _, ids, keep = self.eb.anchor_design(PEOPLE, ACTIONS, k)
                np.testing.assert_array_equal(keep.sum(0), TRIAL_COUNTS[budget])
                for (anchors, _), mask in zip(ids, keep):
                    self.assertEqual(set(np.asarray(PEOPLE)[mask]), set(PEOPLE)-set(anchors))

    def test_rigid_x_translation_preserves_rel_and_pa(self):
        h = self.eb.load_previous().history_eval()
        rng = np.random.default_rng(42)
        gt = rng.normal(0., 500., size=(5, 50, 17, 3))
        p = gt + rng.normal(0., 50., size=gt.shape)
        raw = h.metric_arrays(p, gt)
        for delta in (300., -600.):
            out = verify_translation(h, p, gt, raw, np.array([delta]))
            self.assertLess(max(out['max_clip_metric_drift_mm'].values()), 1e-6)

    def test_pooled_within_room_variance_on_three_source_rooms(self):
        sub = np.arange(-9,10,2)
        rec = np.arange(-13,14)
        x = np.array([-100., 200., 800.])[:,None,None] + sub[None,:,None] + rec[None,None,:]
        out = pool_source_variance(x)
        self.assertEqual(out['df_subject'], 27)
        self.assertEqual(out['df_clip'], 807)
        self.assertEqual(out['sigma_subj2_mm2'], 3*(sub**2).sum()/27)
        self.assertEqual(out['sigma_clip2_mm2'], 3*(27*(sub**2).sum()+10*(rec**2).sum())/807)


if __name__ == '__main__':
    unittest.main(verbosity=2)
