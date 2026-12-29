"""Synthetic tests for the zero-label pool and stress-test protocol."""
import unittest
import numpy as np
from scipy.special import softmax
from alignment import METHODS, align, apply_stats, column_offsets, query_pools, stress_indices


class H2cTests(unittest.TestCase):
    def test_exclude_every_query_recording(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(270,27))
        people = np.repeat(np.arange(10),27)
        scale = rng.uniform(.5,2.,27)
        for query,pool in query_pools(people,'LOSO'):
            self.assertEqual(len(query),27)
            self.assertEqual(len(pool),243)
            self.assertTrue(set(people[query]).isdisjoint(people[pool]))
            perturbed = z.copy()
            perturbed[query] += rng.normal(size=(len(query),27))*20
            for method in METHODS:
                expected = apply_stats(perturbed[query],z[pool],method,scale)
                np.testing.assert_allclose(align(perturbed,people,'LOSO',method,scale)[query],expected,rtol=0,atol=1e-12)

    def test_sinkhorn(self):
        rng = np.random.default_rng(7)
        z = rng.normal(size=(270,27))*2 + rng.normal(size=27)*3
        p = softmax(z+column_offsets(z,steps=20),axis=1)
        np.testing.assert_allclose(p.sum(1),1.,rtol=0,atol=1e-12)
        self.assertLess(np.abs(p.mean(0)-1/27).max(),1e-3)

    def test_stress_counts(self):
        labels = np.tile(np.arange(27),10)
        for seed in range(101,106):
            for fold in range(3):
                rows,reduced = stress_indices(labels,seed,fold)
                counts = np.bincount(labels[rows],minlength=27)
                self.assertEqual(len(rows),172)
                self.assertLessEqual(counts.min()/counts.max(),.35)
                np.testing.assert_array_equal(np.flatnonzero(counts==3),reduced)
                self.assertEqual(np.sum(counts==10),13)


if __name__=='__main__':
    unittest.main(verbosity=2)
