"""Synthetic H2b acceptance cases, including the double-zero initialization."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from h2b_common import PERSON, ROOM, add_delta, splits
from model_tcn_dyn_residual import DynTCN, objective, pad_pelvis
from train_eval_arm2_tcn import infer, train


class Tests(unittest.TestCase):
    def test_bn_and_parameters(self):
        net = DynTCN()
        self.assertFalse(any(isinstance(layer,nn.modules.batchnorm._BatchNorm) for layer in net.modules()))
        self.assertTrue(40_000 <= sum(p.numel() for p in net.parameters()) <= 95_000)

    def test_initial_identity_and_gradient(self):
        torch.manual_seed(42)
        net = DynTCN().eval()
        x = torch.randn(3,120,50)
        probs = torch.rand(3,27).softmax(1)
        base = torch.randn(3,1,17,3).expand(3,50,17,3)
        target = base + pad_pelvis(torch.randn(3,50,16,3))
        out = net(x,probs)
        self.assertEqual(out.shape,(3,50,16,3))
        torch.testing.assert_close(out,torch.zeros_like(out),rtol=0,atol=0)
        torch.testing.assert_close(base+pad_pelvis(out),base,rtol=0,atol=0)
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        objective(net(x,probs),base,target).backward()
        self.assertGreater(net.output.weight.grad.abs().sum().item(),0.)
        opt.step()
        self.assertGreater(net(x,probs).abs().max().item(),0.)
        opt.zero_grad()
        objective(net(x,probs),base,target).backward()
        self.assertGreater(net.alpha_gate.grad.abs().item(),0.)
        opt.step()
        self.assertGreater(net(x,probs).abs().max().item(),0.)

    def test_training_learns_encoded_motion(self):
        rng = np.random.default_rng(42)
        spectrum = rng.normal(size=(32, 50, 120)).astype(np.float32)
        base = rng.normal(0, 100, size=(32, 1, 17, 3)).astype(np.float32)
        probs = np.zeros((32, 27), dtype=np.float32)
        probs[:, 0] = 1
        dynamic = spectrum[:, :, :48].copy()
        dynamic -= dynamic.mean(axis=1, keepdims=True)
        gt = np.broadcast_to(base, (32, 50, 17, 3)).copy()
        gt[:, :, 1:] += (8*dynamic).reshape(32, 50, 16, 3)
        args = SimpleNamespace(device=torch.device('cpu'), epochs=16)
        model, _, diagnostics = train(spectrum, probs, base, gt, True, args, 42, 'learning regression')
        delta = infer(model, spectrum, probs, args.device)
        before = np.linalg.norm(gt-base, axis=-1).mean()
        after = np.linalg.norm(gt-base-pad_pelvis(torch.from_numpy(delta)).numpy(), axis=-1).mean()
        rms = float(np.sqrt(np.mean(delta**2)))
        self.assertGreater(rms, .05, f'Residual RMS {rms:.9g} mm')
        self.assertGreater(float(before-after), .02, f'MPJPE {before:.7f} -> {after:.7f} mm')
        self.assertEqual(diagnostics[0]['residual_rms_mm'], 0.)

    def test_constraints(self):
        torch.manual_seed(42)
        net = DynTCN().eval()
        with torch.no_grad():
            net.output.weight.normal_(std=.01)
            net.alpha_gate.fill_(1.)
            d = pad_pelvis(net(torch.randn(2,120,50),torch.randn(2,27).softmax(1)))
        self.assertEqual(d[:,:,0].abs().max().item(),0.)
        self.assertLess(d.mean(1).abs().max().item(),1e-5)
        base = np.random.default_rng(42).normal(size=(2,50,17,3))
        out = add_delta(base,d[:,:,1:].numpy())
        np.testing.assert_array_equal(out[:,:,0],base[:,:,0])
        np.testing.assert_allclose(out.mean(1),base.mean(1),rtol=0,atol=1e-9)

    def test_loro(self):
        coverage = []
        for _,source,held in splits():
            self.assertEqual((len(source),len(held)),(540,270))
            self.assertFalse(set(ROOM[source]) & set(ROOM[held]))
            self.assertFalse(set(PERSON[source]) & set(PERSON[held]))
            coverage.extend(held)
        np.testing.assert_array_equal(sorted(coverage),np.arange(810))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
