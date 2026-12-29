import sys
sys.dont_write_bytecode = True

from dataclasses import fields
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from losses import Geometry, geometry, loss_terms
from protocol import C1, KEYS, LABEL, OUT, ROOM, fold, ground_truth, history, load_module
from routing import permutation, sentinel
from train import GRID, configure, fit, logits, model_for


class Step20c2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt = ground_truth()
        _, _, cls.source, cls.held = fold('E01')
        cls.inner = cls.source[ROOM[cls.source]=='E02']
        cls.geo = geometry(cls.gt, cls.inner)

    def test_backbone_exact_match(self):
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        configure(dev)
        ref = load_module('reference_backbone', C1/'models.py').make_model('freqtime_mix',.2).to(dev).eval()
        model = model_for(.2).to(dev).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),101216)
        self.assertFalse(any(isinstance(m,nn.modules.batchnorm._BatchNorm) for m in model.modules()))
        model.load_state_dict(ref.state_dict(),strict=True)
        x = torch.randn(16,5,24,50,device=dev)
        with torch.inference_mode():
            batch=model(x)
            self.assertEqual(batch.shape,(16,27))
            self.assertLess((batch-ref(x)).abs().max().item(),1e-6)
            self.assertLess((batch-torch.cat([model(v) for v in x.split(1)])).abs().max().item(),1e-5)

    def test_geometry_soft_target_properties(self):
        D,Q=self.geo.D,self.geo.Q
        mask=np.eye(27,dtype=bool)
        np.testing.assert_array_equal(D,D.T)
        np.testing.assert_array_equal(D[mask],np.zeros(27))
        self.assertTrue((D[~mask]>0).all())
        np.testing.assert_array_equal(Q[mask],np.full(27,.9))
        np.testing.assert_allclose(Q.sum(1),1.,atol=1e-6,rtol=0)
        for i in range(27):
            j=np.flatnonzero(~mask[i]); order=j[np.argsort(D[i,j])]
            self.assertGreater(Q[i,order[0]],Q[i,order[-1]])
            self.assertTrue(np.all(np.diff(Q[i,order])[np.diff(D[i,order])>0]<0))

    def test_zero_leakage_training_targets(self):
        corrupted=self.gt.copy()
        corrupted[self.held]+=99999.
        for rows in (self.inner,self.source):
            a,b=geometry(self.gt,rows),geometry(corrupted,rows)
            for field in fields(Geometry):
                np.testing.assert_array_equal(getattr(a,field.name),getattr(b,field.name),err_msg=field.name)

    def test_e2e_loss_gradients_and_x_invariance(self):
        geo=self.geo
        n=64
        y=torch.as_tensor(LABEL[self.inner[:n]])
        def arguments(g):
            return tuple(torch.tensor(v,dtype=torch.float64) for v in
                         (g.Q,g.const_rel,g.rel_bank,g.root_bank_yz,g.target_rel[:n],g.target_root_yz[:n]))
        z=torch.randn(n,27,dtype=torch.float64,requires_grad=True)
        ce,rel,root,conf=loss_terms(z,y,*arguments(geo))
        loss=ce+3*(10*rel+5*root); loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(z.grad).all() and z.grad.abs().max()>0)
        changed=self.gt.copy(); changed[self.inner,:,:,0]+=np.linspace(-10000.,10000.,len(self.inner))[:,None,None]
        other=geometry(changed,self.inner)
        np.testing.assert_array_equal(geo.root_bank_yz,other.root_bank_yz)
        np.testing.assert_array_equal(geo.target_root_yz,other.target_root_yz)
        original_root=loss_terms(z.detach(),y,*arguments(geo))[2]
        self.assertEqual(original_root.item(),loss_terms(z.detach(),y,*arguments(other))[2].item())
        full_y=torch.as_tensor(LABEL[self.inner])
        full_args=tuple(torch.tensor(v,dtype=torch.float64) for v in
                        (geo.Q,geo.const_rel,geo.rel_bank,geo.root_bank_yz,geo.target_rel,geo.target_root_yz))
        uniform=torch.zeros(len(full_y),27,dtype=torch.float64)
        oracle=uniform.clone().scatter_(1,full_y[:,None],80.)
        _,err_const,_,_=loss_terms(uniform,full_y,*full_args)
        _,err_oracle,_,c=loss_terms(oracle,full_y,*full_args)
        self.assertTrue((c>1-1e-10).all())
        self.assertLess(err_oracle.item(),err_const.item())

    def test_checkpoint_resume_determinism(self):
        dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); configure(dev)
        # Two source subjects from different rooms exercise cross-room MixStyle.
        rows=self.source[np.isin(KEYS[self.source,1],('S11','S21'))]
        x=np.random.default_rng(42).normal(size=(810,5,24,50)).astype(np.float32)
        geo=geometry(self.gt,rows); arm='geo_proto_e2e'
        args=(x,rows,geo,arm,GRID[arm][0],42,2,dev)
        with tempfile.TemporaryDirectory(prefix='test_resume_',dir=OUT) as temp:
            p=Path(temp)
            continuous,_=fit(*args,p/'continuous.pt')
            fit(*args,p/'resumed.pt',stop_after=1)
            resumed,_=fit(*args,p/'resumed.pt')
            for a,b in zip(continuous[0].state_dict().values(),resumed[0].state_dict().values()):
                self.assertLess((a-b).abs().max().item(),1e-5)
            np.testing.assert_allclose(logits(continuous,x[rows]),logits(resumed,x[rows]),rtol=0,atol=1e-5)
            with self.assertRaisesRegex(ValueError,'Checkpoint recipe mismatch'):
                fit(x,rows,geo,arm,GRID[arm][0],43,2,dev,p/'resumed.pt')

    def test_sentinel_and_perm_non_identity(self):
        sentinel(self.gt)
        history()
        p=permutation(270)
        self.assertFalse(np.array_equal(p,np.arange(270)))
        np.testing.assert_array_equal(np.sort(p),np.arange(270))
        self.assertEqual(int(np.sum((p+1)*np.arange(1,271))),4923349)


if __name__=='__main__':
    unittest.main(verbosity=2)
