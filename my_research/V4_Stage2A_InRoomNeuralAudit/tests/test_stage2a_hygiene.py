"""Stage 2A physical invariants and target-subject isolation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn

from features import BINS, signed
from neural import DualStream, LowDoF, decode, flip
from probe_protocol import guard


class Hygiene(unittest.TestCase):
    def test_no_e04_guard(self):
        for value in ('raw/E04/A01','raw/S31/A01','cache_S40.npz','old/env_lag4/a','old/csi_cache/a'):
            with self.assertRaises(ValueError):
                guard(value)

    def test_bn_and_in_free(self):
        taboo = (nn.BatchNorm1d,nn.BatchNorm2d,nn.BatchNorm3d,nn.InstanceNorm1d,nn.InstanceNorm2d,nn.InstanceNorm3d)
        for model in (DualStream(),DualStream(False,1),LowDoF(DualStream(),True)):
            self.assertFalse(any(isinstance(layer,taboo) for layer in model.modules()))
        count = sum(p.numel() for p in DualStream().parameters())
        self.assertTrue(150_000 <= count <= 250_000)

    def test_signed_doppler_polarity_sensitivity(self):
        waves = np.broadcast_to(np.exp(2j*np.pi*12*np.arange(128)/128),(3,3,114,128))
        pos,neg = signed(waves),signed(waves.conj())
        self.assertEqual(BINS[pos[0,0].argmax()],12)
        self.assertEqual(BINS[neg[0,0].argmax()],-12)
        np.testing.assert_allclose(pos[...,::-1],neg,atol=1.e-7,rtol=0)
        self.assertTrue(torch.equal(flip(flip(torch.from_numpy(pos))),torch.from_numpy(pos)))

    def test_adapter_zero_init_identity(self):
        dyn,spa = torch.randn(2,50,3,48),torch.randn(2,50,339)
        basis = torch.eye(51)[:,3:19]
        root,rel = torch.randn(2,50,3),torch.randn(2,50,17,3)
        rel[:,:,0]=0
        for joint in (False,True):
            model = LowDoF(DualStream(),joint).eval()
            a,b,_ = model(dyn,spa,basis,root,rel)
            self.assertTrue(torch.equal(a,root) and torch.equal(b,rel))
            self.assertLess(sum(p.numel() for p in model.parameters() if p.requires_grad),25_000)

    def test_tier1_strict_isolation(self):
        from training import SubjectFeatures
        torch.manual_seed(42)
        a = torch.randn(4,27,50,3,48)
        b = torch.randn(4,27,50,339)
        store = SubjectFeatures(a,b,(0,1,2,3))
        fit = store.scaler((0,))
        net = LowDoF(DualStream(),True)
        root,rel = torch.zeros(27,50,3),torch.zeros(27,50,17,3)
        basis = torch.eye(51)[:,3:19]
        def adapt_and_infer():
            torch.manual_seed(987)
            model = LowDoF(DualStream(),True)
            model.load_state_dict(net.state_dict())
            model.train()
            opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.01)
            d,x = fit(store.one(0))
            r,y,_ = model(d,x,basis,root,rel)
            (r.mean()+y.mean()).backward()
            opt.step()
            model.eval()
            with torch.no_grad():
                return model(*fit(store.one(1)),basis,root,rel)[:2]
        first = adapt_and_infer()
        a[2:].fill_(10000.)
        b[2:].fill_(-9000.)
        second = adapt_and_infer()
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(first,second)))

    def test_pca_pelvis_zero(self):
        x = decode(torch.randn(4,50,16),torch.randn(51,16))
        self.assertEqual(torch.count_nonzero(x[...,0,:]).item(),0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
