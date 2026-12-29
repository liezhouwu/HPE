"""Synthetic checks; no dataset reads."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from my_method.SSMDecodeScreen.build_cache import (KEYS, ROOMS, PEOPLE, build_record, build_ssm,
                                                    envelope, features, split_fold)
from my_method.SSMDecodeScreen.model import SSMDecodePose
from my_method.SSMDecodeScreen.train_eval import (arm_ssm, control_forward, fold_scale, scale_env,
                                                   pa_per_recording, prepend_root, summarize, group_metrics)
from evaluate.mmfi_evaluation import evaluate_predictions_mm


class ScreenTests(unittest.TestCase):
    def test_invariance_to_rotation_polarity_and_doppler_flip(self):
        rng = np.random.default_rng(42)
        d = (rng.normal(size=(50, 3, 114, 32)) + 1j*rng.normal(size=(50, 3, 114, 32))).astype(np.complex64)
        x = features(d)
        transformed = {}
        names = ('feat_mag', 'feat_dyn_cir', 'feat_cross_phase')
        for name in names:
            z = x[name]
            q, _ = np.linalg.qr(rng.normal(size=(z.shape[1], z.shape[1])))
            if np.linalg.det(q) > 0:
                q[:, 0] *= -1
            transformed[name] = z @ q
        transformed['feat_combined'] = np.concatenate([transformed[k] for k in names], axis=-1)
        np.testing.assert_allclose(build_ssm(transformed), build_ssm(x), atol=1e-5, rtol=0)
        np.testing.assert_allclose(envelope(d[..., ::-1]), envelope(d), atol=1e-5, rtol=0)
        np.testing.assert_array_equal(envelope(-d), envelope(d))

    def test_splits_guard_and_zero_init(self):
        self.assertEqual(len(KEYS), 810)
        with patch('my_method.SSMDecodeScreen.build_cache.read_recording') as reader:
            for invalid in [('E04', 'S31', 'A01'), ('E01', 'S40', 'A01'), ('E02', 'S01', 'A01')]:
                with self.assertRaises(ValueError):
                    build_record(Path('unused'), Path('unused'), invalid)
            reader.assert_not_called()
        with self.assertRaises(ValueError):
            split_fold('E04')
        for room in ROOMS:
            fold = split_fold(room)
            self.assertEqual([len(fold[k]) for k in ('fit','select','held')], [16,4,10])
            self.assertEqual(len(set(sum(fold.values(), ()))), 30)
            self.assertEqual(fold['held'], PEOPLE[room])
        anchor = torch.randn(16, 3)
        env, ssm = torch.randn(2,50,10), torch.randn(2,4,50,50)
        model = SSMDecodePose(anchor)
        pred = model(env, ssm).detach().numpy()
        np.testing.assert_array_equal(pred[..., :48], np.broadcast_to(anchor.flatten().numpy(), (2,50,48)))
        self.assertEqual(np.max(np.abs(pred[..., 48:])), 0)
        truth = np.random.default_rng(42).normal(size=pred.shape)
        score = group_metrics(summarize(pred, truth), np.ones(2, bool))
        self.assertEqual(score['recording_dynamic_recovery_pct'], 0.)
        self.assertEqual(score['root_dynamic_recovery_pct'], 0.)
        benchmark = evaluate_predictions_mm(prepend_root(pred).reshape(-1,17,3), prepend_root(truth).reshape(-1,17,3))
        np.testing.assert_allclose([score['relative_mpjpe_mm'],score['pa_mpjpe_mm']], benchmark, atol=1e-8)

    def test_ssm_gradient_and_controls(self):
        env, ssm = torch.randn(2, 50, 10), torch.randn(2, 4, 50, 50)
        model = SSMDecodePose(torch.zeros(16,3)).eval()
        # A zero head blocks upstream gradients at step 0. Open it as after an optimizer step.
        with torch.no_grad():
            model.head.weight.normal_(std=.01)
        model(env, ssm).square().mean().backward()
        for layer in model.layers:
            self.assertGreater(float(layer.gamma.grad.abs()), 0)
        for layer in (model.ssm[0], model.ssm[2], model.bias):
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0)
        perm = torch.stack((torch.randperm(50), torch.randperm(50)))
        pssm = torch.stack([s[:, idx][:, :, idx] for s,idx in zip(ssm,perm)])
        penv = torch.stack([e[idx] for e,idx in zip(env,perm)])
        original = model(env, ssm)
        for mode, expect in {
            'ssm_shuffle_only': model(env, pssm),
            'recording_frame_shuffle': model(penv, pssm),
            'time_reverse_output_realigned': model(env.flip((1,)), ssm.flip((-1,-2))).flip((1,)),
        }.items():
            actual = control_forward(model, env, ssm, mode, perm)
            torch.testing.assert_close(actual, expect)
            self.assertFalse(torch.allclose(actual, original))
        self.assertEqual(torch.count_nonzero(arm_ssm(ssm, 0)), 0)
        torch.testing.assert_close(arm_ssm(ssm, 1)[:, 0], ssm[:, 0])

    def test_fit_only_scale(self):
        env = torch.randn(8, 50, 5)
        fit = np.arange(4)
        a = fold_scale(env, fit)
        env[4:] += 500
        b = fold_scale(env, fit)
        torch.testing.assert_close(a, b)
        centered = scale_env(env[fit], *a)[..., 5:]
        torch.testing.assert_close(centered.mean(1), torch.zeros(4,5), atol=1e-6, rtol=0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(42)
    unittest.main()
