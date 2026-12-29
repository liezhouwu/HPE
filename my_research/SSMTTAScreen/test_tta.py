"""Synthetic regressions for the research protocol, no dataset reads."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import build_cache as cache
from model import BasisAdapter, CSIEncoder, PoseAE, PoseSystem, safe_cosine_ssm, ssm_pearson_loss
from train_tta import adapt_subject


def system():
    torch.manual_seed(42)
    return PoseSystem(PoseAE(torch.zeros(48)), CSIEncoder(), BasisAdapter()).eval()


class TestTTA(unittest.TestCase):
    def test_cfo_phase_invariance(self):
        rng = np.random.default_rng(42)
        a = rng.uniform(.1, 2, (3, 114, 10))
        phase = rng.uniform(-np.pi, np.pi, a.shape)
        for common in (rng.normal(size=(1,1,10)), rng.normal(size=(1,114,10))):
            np.testing.assert_allclose(cache.frame_feature(a, phase), cache.frame_feature(a, phase+common), atol=1e-5, rtol=0)

    def test_adapter_identity_init(self):
        model = system()
        x = torch.randn(2,50,171)
        z = torch.randn(2,50,16)
        self.assertTrue(torch.equal(model.adapter.adapt_input(x), x))
        self.assertTrue(torch.equal(model.adapter.adapt_latent(z), z))
        with torch.no_grad():
            no_tta = model.ae.decode(model.csi(x))
        pred, _, _ = adapt_subject(model, x, safe_cosine_ssm(no_tta), torch.ones(2), torch.zeros(16), torch.ones(16),
                                   dict(lr=.003, steps=0, prior=.05, gate=.1))
        self.assertTrue(torch.equal(pred, no_tta))

    def test_freeze_and_subject_isolation(self):
        model = system().requires_grad_(False)
        original = copy.deepcopy(model.state_dict())
        x, y = torch.randn(2,50,171), torch.randn(2,50,48)
        args = (safe_cosine_ssm(y), torch.ones(2), torch.zeros(16), torch.ones(16))
        kwargs = dict(lr=.003, steps=2, prior=.05, gate=.1)
        _, work, _ = adapt_subject(model, x, *args, kwargs)
        for module in (work.ae, work.csi):
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in module.parameters()))
        for k, v in work.state_dict().items():
            if not k.startswith('adapter.'):
                self.assertTrue(torch.equal(v, original[k]), k)
        self.assertTrue(any(not torch.equal(v, original[k]) for k, v in work.state_dict().items() if k.startswith('adapter.')))
        _, reset, _ = adapt_subject(model, -x, *args, dict(kwargs, steps=0))
        for k, v in original.items():
            self.assertTrue(torch.equal(v, reset.state_dict()[k]), k)
            self.assertTrue(torch.equal(v, model.state_dict()[k]), k)

    def test_ssm_pearson_loss(self):
        model = system()
        x, y = torch.randn(2,50,171), torch.randn(2,50,48)
        target = safe_cosine_ssm(y)
        self.assertLess(float(ssm_pearson_loss(y, target)), 1e-5)
        q, _ = torch.linalg.qr(torch.randn(3,3))
        if q.det() > 0:
            q[:,0] *= -1
        pred, _ = model(x)
        loss = ssm_pearson_loss(pred, target)
        reflected = (pred.unflatten(-1, (16,3)) @ q).flatten(-2)
        torch.testing.assert_close(loss, ssm_pearson_loss(reflected, target), atol=1e-5, rtol=0)
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
                            for p in model.adapter.parameters()))
        constant = torch.zeros_like(y, requires_grad=True)
        ssm_pearson_loss(constant, target).backward()
        self.assertTrue(torch.isfinite(constant.grad).all())

    def test_e04_guard(self):
        with patch.object(cache, 'loadmat') as mat, patch.object(cache.np, 'load') as npz:
            for key in [('E04','S01','A01'), *(('E01',f'S{i}','A01') for i in range(31,41))]:
                with self.assertRaises(ValueError):
                    cache.build_record(Path('data'), Path('cache'), key)
                with self.assertRaises(ValueError):
                    cache.read_record(Path('cache'), key)
            for path in (Path('data/E04'), Path('data/S34'), Path('data/csi_cache')):
                with self.assertRaises(ValueError):
                    cache.checked_path(path, ('E01','S01','A01'), 'wifi-csi')
            mat.assert_not_called()
            npz.assert_not_called()
        self.assertEqual(len(cache.CSI_FRAMES), 50)
        np.testing.assert_array_equal(cache.CSI_FRAMES - cache.source.TARGET_FRAMES, 4)
        self.assertTrue(np.all((cache.CSI_FRAMES >= 0) & (cache.CSI_FRAMES < 297)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
