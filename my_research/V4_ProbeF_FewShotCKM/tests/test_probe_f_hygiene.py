"""Synthetic leakage and numerical tests for the few-shot protocol."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from algebra import gpr, ridge
from probe_protocol import guard
from spatial import covariances, logm, spatial, symvec


class Hygiene(unittest.TestCase):
    def test_no_e04_guard(self):
        for path in ('data/E04/A01', 'data/S31/A01', 'data/E03_S40.npz','data/env_lag4','data/csi_cache'):
            with self.assertRaises(ValueError):
                guard(path)

    def test_tier1_no_unlabeled_leak(self):
        generator = torch.Generator().manual_seed(42)
        features = torch.randn(3,40,5,generator=generator,dtype=torch.float64)
        labels = torch.randn(40,3,generator=generator,dtype=torch.float64)
        first = ridge(features[0],labels,1.)
        first_output = first(features[1])
        features[2].mul_(1.e8)
        second = ridge(features[0],labels,1.)
        self.assertTrue(torch.equal(first(torch.eye(5,dtype=torch.float64)),second(torch.eye(5,dtype=torch.float64))))
        self.assertTrue(torch.equal(first_output,second(features[1])))

    def test_cir_sfo_and_agc_invariance(self):
        rng = np.random.default_rng(42)
        h = rng.normal(size=(5,31,3,114))+1j*rng.normal(size=(5,31,3,114))
        slope = rng.normal(size=(5,31,1,1))*np.arange(114)
        bias = rng.normal(size=(5,31,1,1))
        agc = rng.uniform(.2,5.,size=(5,31,1,1))
        before, after = spatial(h), spatial(h*np.exp(1j*(slope+bias))*5*agc)
        for x,y in zip(before[:3],after[:3]):
            np.testing.assert_allclose(x,y,rtol=0,atol=1.e-5)

    def test_spd_positive_definite_and_logm(self):
        rng = np.random.default_rng(42)
        c = covariances(rng.normal(size=(4,31,18)))
        self.assertTrue(np.all(np.linalg.eigvalsh(c)>0))
        q, _ = np.linalg.qr(rng.normal(size=(18,18)))
        for cov in c:
            first, second = logm(cov), logm(q.T @ cov @ q)
            self.assertTrue(np.isfinite(first).all())
            self.assertAlmostEqual(np.linalg.norm(symvec(first)),np.linalg.norm(first),'7' if False else 7)
            self.assertAlmostEqual(np.linalg.norm(first),np.linalg.norm(second),7)

    def test_gpr_ood_fallback(self):
        x = torch.linspace(-1,1,40,dtype=torch.float64)[:,None]
        trained = gpr(x,x+2,1.,.01)
        prediction = trained(torch.tensor([[.1],[2.],[4.],[50.]],dtype=x.dtype),10.)[:,0].abs()
        self.assertTrue(torch.all(torch.diff(prediction)<0))
        self.assertLess(prediction[-1],1.e-10)

    def test_laplacian_closed_form_equivalence(self):
        torch.manual_seed(42)
        x = torch.randn(12,5,dtype=torch.float64)
        y = torch.randn(12,3,dtype=torch.float64)
        diff = x[1:]-x[:-1]
        fit = ridge(x,y,1.,.5*diff.T @ diff)
        centered, target = x-x.mean(0), y-y.mean(0)
        eye = torch.eye(5,dtype=torch.float64)
        w = (fit(eye)-fit(torch.zeros_like(eye))).detach().requires_grad_()
        loss = ((centered @ w-target)**2).sum()+w.square().sum()+.5*(diff @ w).square().sum()
        self.assertLess(torch.autograd.grad(loss,w)[0].abs().max(),1.e-6)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
