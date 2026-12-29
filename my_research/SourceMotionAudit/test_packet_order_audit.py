"""Regression tests for the packet-order audit's recording-aware metrics."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('audit', Path(__file__).with_name('packet_order_audit.py'))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class RecordingMetricsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.y = rng.normal(size=(2, 12, 17, 3)) * .05
        self.y[1] += 10  # arbitrary inter-recording displacement must not count as motion

    def test_clip_constants_have_zero_motion(self):
        p = np.broadcast_to(self.y.mean(1, keepdims=True), self.y.shape).copy()
        row = audit.recording_metrics(p, self.y)
        for component in ('absolute', 'centroid', 'articulation'):
            self.assertAlmostEqual(row['dynamics'][component]['skill_pct'], 0, places=9)
            self.assertAlmostEqual(row['dynamics'][component]['pred_rms_mm'], 0, places=9)

    def test_perfect_predictions_score_100(self):
        row = audit.recording_metrics(self.y, self.y)
        self.assertAlmostEqual(row['mpjpe_mm'], 0, places=9)
        for component in row['dynamics'].values():
            self.assertAlmostEqual(component['skill_pct'], 100, places=8)

    def test_recording_offsets_cannot_change_dynamic_metrics(self):
        p = self.y + np.random.default_rng(4).normal(size=self.y.shape)*.02
        before = audit.recording_metrics(p, self.y)
        shift = np.zeros_like(self.y); shift[0] = 11; shift[1] = -7
        after = audit.recording_metrics(p+shift, self.y+shift)
        for comp in before['dynamics']:
            for key in before['dynamics'][comp]:
                np.testing.assert_allclose(before['dynamics'][comp][key], after['dynamics'][comp][key], atol=1e-8)

    def test_flattened_recordings_refused(self):
        with self.assertRaises(ValueError):
            audit.recording_metrics(self.y.reshape(-1,17,3), self.y.reshape(-1,17,3))

    def test_reversed_values_preserve_packet_multiset(self):
        x = np.random.default_rng(5).normal(size=(2,12,3,114,10)).astype(np.float32)
        for name in ('identity', 'reverse', 'shift3', 'random'):
            changed = audit.transform_packets(x, name, np.random.default_rng(8).permutation(10))
            np.testing.assert_array_equal(np.sort(x,axis=-1), np.sort(changed,axis=-1))
            self.assertTrue(changed.flags.c_contiguous)

    def test_relative_archive_reference(self):
        path = Path('my_method/SourceMotionAudit/result_E01.npz')
        reference = audit.archive_reference(path)
        self.assertEqual((audit.ROOT / reference).resolve(), path.resolve())

    def test_patched_output_reconstructs(self):
        p = self.y * .8
        for name,q in audit.response_patches(p, p).items():
            np.testing.assert_allclose(q, p, atol=1e-12, err_msg=name)

if __name__ == '__main__':
    unittest.main()
