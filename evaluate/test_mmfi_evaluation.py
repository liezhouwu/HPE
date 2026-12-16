import importlib.util
import unittest
from pathlib import Path

import numpy as np

from mmfi_evaluation import compute_similarity_transform, evaluate_predictions


class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ref_path = Path(__file__).resolve().parents[1] / "benchmark" / "mmfi_evaluation.py"
        spec = importlib.util.spec_from_file_location("benchmark_mmfi_evaluation", ref_path)
        cls.reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.reference)

    def test_matches_benchmark_on_random_poses_and_both_alignment_modes(self):
        rng = np.random.default_rng(981)
        for _ in range(30):
            gt, pred = rng.normal(size=(17, 3)), rng.normal(size=(17, 3))
            for optimal_scale in (False, True):
                actual = compute_similarity_transform(gt, pred, optimal_scale)
                expected = self.reference.compute_similarity_transform(gt, pred, optimal_scale)
                for a, e in zip(actual, expected):
                    np.testing.assert_allclose(a, e, rtol=1e-10, atol=1e-10)
            actual_metrics = evaluate_predictions(pred[None], gt[None])
            expected_metrics = self.reference.calulate_error(pred[None], gt[None])
            np.testing.assert_allclose(actual_metrics, expected_metrics, rtol=1e-10, atol=1e-10)

    def test_absolute_mpjpe_and_similarity_aligned_pa_mpjpe(self):
        rng = np.random.default_rng(7)
        gt = rng.normal(size=(3, 17, 3))
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, -1] *= -1
        pred = 2.4 * gt @ rotation + np.array([3.0, -2.0, 0.7])
        mpjpe, pa_mpjpe = evaluate_predictions(pred, gt)
        self.assertGreater(mpjpe, 1.0)
        self.assertLess(pa_mpjpe, 1e-12)

    def test_known_absolute_error_and_degenerate_pose(self):
        gt = np.zeros((2, 17, 3))
        pred = np.ones_like(gt)
        mpjpe, _ = evaluate_predictions(pred, gt)
        self.assertAlmostEqual(mpjpe, np.sqrt(3))
        _, aligned, _, scale, _ = compute_similarity_transform(np.arange(51).reshape(17, 3), np.zeros((17, 3)), True)
        self.assertEqual(scale, 0.0)
        self.assertTrue(np.isfinite(aligned).all())

    def test_rejects_wrong_shape_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            evaluate_predictions(np.zeros((2, 16, 3)), np.zeros((2, 16, 3)))
        pred = np.zeros((1, 17, 3)); pred[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            evaluate_predictions(pred, np.zeros_like(pred))


if __name__ == "__main__":
    unittest.main()
