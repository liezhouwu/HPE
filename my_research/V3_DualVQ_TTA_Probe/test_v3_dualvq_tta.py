"""Synthetic source-only tests for structure and the TTA update contract."""
import sys
import unittest

import numpy as np
import torch
from torch import nn

from model_dualvq_tta import DualVQ, run_unlabeled_tta
from build_v3_csi_cache import clean_phase, K
from protocol import ROOM_ID, SUBJ_ID, bounded, split
from train_eval_loro import changes


class DualVQTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.model = DualVQ()

    def test_no_batchnorm_and_shape(self):
        self.assertFalse(any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
                             for m in self.model.modules()))
        with torch.no_grad():
            x = torch.randn(2,50,9,114)
            o = self.model(x)
        self.assertEqual(o['xyz'].shape,(2,50,17,3))
        self.assertEqual(o['rec'].shape,x.shape)
        self.assertEqual(o['sv'][0].shape,(2,50,64))
        self.assertEqual(o['ev'][0].shape,(2,64))
        self.assertEqual(torch.count_nonzero(o['rel'][:,:,0]).item(),0)
        self.assertTrue(500_000 <= sum(p.numel() for p in self.model.parameters()) <= 1_200_000)

    def test_environment_swap_does_not_change_pose(self):
        with torch.no_grad():
            qs = torch.randn(4,50,64)
            qe = torch.randn(4,64)
            a,b = self.model.decode(qs,qe), self.model.decode(qs,qe.roll(1,0))
        self.assertLess((a['xyz']-b['xyz']).abs().max().item(),1e-6)
        self.assertGreater((a['rec']-b['rec']).abs().max().item(),0)

    def test_tta_exact_freeze_and_real_updates(self):
        x=torch.randn(4,50,9,114)
        with torch.no_grad(): self.model(x,ema=True)
        before={k:v.clone() for k,v in self.model.state_dict().items()}
        adapted,log=run_unlabeled_tta(self.model,x,steps=2,batch_size=2)
        self.assertEqual(len(log),2)
        self.assertTrue(all(np.isfinite(t['rec_loss']) for t in log))
        for k,v in self.model.state_dict().items():
            self.assertTrue(torch.equal(before[k],v),k)
        d=changes(self.model,adapted)
        self.assertEqual(d['frozen_max_abs_delta'],0.)
        for k in ('encoder_max_abs_delta','environment_embedding_max_abs_delta','semantic_embedding_max_abs_delta'):
            self.assertGreater(d[k],0.)

    def test_loro_has_no_room_or_subject_overlap(self):
        coverage=[]
        for i in range(3):
            tr,va=split(ROOM_ID,SUBJ_ID,i)
            self.assertFalse(set(ROOM_ID[tr])&set(ROOM_ID[va]))
            self.assertFalse(set(SUBJ_ID[tr])&set(SUBJ_ID[va]))
            coverage.extend(va.tolist())
        self.assertEqual(sorted(coverage),list(range(810)))

    def test_phase_cleanup_matches_affine_projection(self):
        phase=.7*np.cos(K*5)
        for a in (-50,50):
            obs=np.angle(np.exp(1j*(phase+a*K+2)))
            np.testing.assert_allclose(clean_phase(obs),phase-phase.mean(),atol=1e-10,rtol=0)


if __name__=='__main__':
    if not sys.argv[1:]: raise SystemExit(bounded('test_v3_dualvq_tta.py',['--worker']))
    if sys.argv[1:]!=['--worker']: raise SystemExit('Unsupported arguments')
    unittest.main(argv=[sys.argv[0]],verbosity=2)
