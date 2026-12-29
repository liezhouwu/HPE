import random
import unittest

import numpy as np
import torch
from torch import nn

from models import ARMS,MixStyle,make_model
from protocol import KEYS,ROOMS,TARGET_FRAMES,features,fold_indices,ground_truth,historical
from routing import inner_geometry,prototypes,sentinel,calibrate_branch,calibrate_fusion
from train import configure


class Tests(unittest.TestCase):
    def test_model_shape_parameter_count_and_no_bn(self):
        for a in ARMS:
            m=make_model(a,.2).eval()
            with torch.inference_mode():
                self.assertEqual(m(torch.randn(2,5,24,50)).shape,(2,27))
            n=sum(p.numel() for p in m.parameters() if p.requires_grad)
            print(a,n)
            if a!=ARMS[0]: self.assertTrue(80000<=n<=180000)
            self.assertFalse(any(isinstance(b,nn.modules.batchnorm._BatchNorm) for b in m.modules()))

    def test_eval_clip_independence(self):
        for d in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            dev=torch.device(d); configure(dev)
            torch.manual_seed(42)
            x=torch.randn(16,5,24,50,device=d).contiguous(memory_format=torch.channels_last)
            for a in ARMS:
                m=make_model(a,.4).to(d,memory_format=torch.channels_last).eval()
                with torch.inference_mode():
                    one=torch.cat([m(t) for t in x.split(1)]); batch=m(x)
                diff=(one-batch).abs().max().item()
                print(d,a,'max_abs_diff',diff)
                self.assertLess(diff,1e-5)

    def test_mixstyle_training_and_cross_room(self):
        torch.manual_seed(42); random.seed(42)
        x=torch.randn(16,8,6,6)+torch.arange(16)[:,None,None,None]
        room=torch.tensor([0]*13+[1]*3)
        m=MixStyle(p=1).train()
        idx=m.partners(room)
        self.assertTrue(torch.all(room[idx]!=room))
        self.assertFalse(torch.equal(m(x,room),x))
        one=torch.zeros_like(room); idx=m.partners(one)
        self.assertTrue(torch.all(idx!=torch.arange(16)))
        self.assertEqual(len(torch.unique(idx)),16)
        self.assertFalse(torch.equal(m(x,one),x))
        self.assertTrue(torch.equal(m(x[:1],one[:1]),x[:1]))
        m.eval(); state=torch.get_rng_state().clone(); py=random.getstate()
        self.assertIs(m(x),x); self.assertIs(m(x,room),x)
        self.assertTrue(torch.equal(torch.get_rng_state(),state)); self.assertEqual(random.getstate(),py)

    def test_historical_cache_keys_frames_and_sentinel(self):
        self.assertEqual(features().shape,(810,5,24,50))
        _,_,history=historical()
        np.testing.assert_array_equal(TARGET_FRAMES,history['protocol']['target_frames'])
        observed=sentinel(ground_truth(),KEYS)
        for k in ('abs_mpjpe_mm','rel_mpjpe_mm','pa_mpjpe_mm'):
            self.assertAlmostEqual(observed[k],history['scores']['const_root_const_rel']['overall'][k],places=5)
        print('Step 20a constant sentinel',observed)

    def test_held_targets_do_not_affect_calibration_or_prototypes(self):
        fit,_,source,held=fold_indices(ROOMS[0]); gt=ground_truth(); changed=gt.copy(); changed[held]+=12345
        z=np.random.default_rng(42).normal(size=(len(source),27))
        a=inner_geometry(gt,source,held); b=inner_geometry(changed,source,held)
        self.assertEqual(calibrate_branch(z,a),calibrate_branch(z,b))
        self.assertEqual(calibrate_fusion(z,-z,a)[0],calibrate_fusion(z,-z,b)[0])
        for p,q in zip(prototypes(gt,fit,source),prototypes(changed,fit,source)):
            np.testing.assert_array_equal(p,q)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
