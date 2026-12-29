import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import screen
from my_method.AlignedDopplerSeqScreen.model import AlignedDopplerSeqPose


class TestProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)

    def test_shape_temporal_dependency_and_isolation(self):
        torch.manual_seed(42)
        m = AlignedDopplerSeqPose().eval()
        x = torch.randn(2,50,3,114,32)
        with torch.inference_mode():
            a = m(x)
            x[0,0] = 30 * torch.randn_like(x[0,0])
            b = m(x)
        self.assertEqual(a.shape, (2,50,17,3))
        self.assertEqual(a[:,:,0].count_nonzero(), 0)
        self.assertEqual(b[:,:,0].count_nonzero(), 0)
        self.assertGreater((a[0,25]-b[0,25]).abs().max().item(), 0)
        torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
        self.assertTrue(100000 <= sum(p.numel() for p in m.parameters()) <= 200000)

    def test_transforms_precede_forward(self):
        x = torch.arange(2*50*4).reshape(2,50,1,1,4).float()
        perm = screen.frame_permutations(2,42)
        self.assertFalse(torch.equal(perm[0], torch.arange(50)))
        self.assertFalse(torch.equal(perm[0], perm[1]))
        for mode,expected in [('recording_frame_shuffle', x[torch.arange(2)[:,None],perm]),
                              ('time_reverse',x.flip((1,))), ('doppler_flip',x.flip((-1,))),
                              (screen.REVERSE_REALIGNED,x.flip((1,)))]:
            with self.subTest(mode=mode):
                def model(got):
                    torch.testing.assert_close(got,expected)
                    return got.cumsum(1)
                out = screen.run_forward(model,x,mode,perm)
                target = expected.cumsum(1)
                torch.testing.assert_close(out,target.flip((1,)) if mode==screen.REVERSE_REALIGNED else target)

    def test_folds_scope_and_fit_only_moments(self):
        for room in screen.ROOMS:
            fold = screen.split_fold(42,room)
            self.assertEqual([len(fold[k]) for k in ('fit','select','held')],[16,4,10])
            self.assertEqual(len(set(sum(fold.values(), ()))),30)
            self.assertEqual([len(screen.recording_keys(fold[k])) for k in ('fit','select','held')],[432,108,270])
            self.assertTrue(all(key[0]==room for key in screen.recording_keys(fold['held'])))
        with patch.object(screen.np,'load') as loader:
            with self.assertRaises(ValueError):
                screen.load_cached(Path('unused'),('S31',))
            loader.assert_not_called()
        fit_x = torch.stack([torch.full((3,114,32),1.),torch.full((3,114,32),5.)])
        fold = screen.split_fold(42,'E01')
        # A tiny tensor exercises the same fit moments; mocked keys avoid dataset reads.
        data = {'keys': screen.recording_keys(fold['fit']), 'x':fit_x}
        mu,sigma = screen.fit_only_scale(data,fold)
        torch.testing.assert_close(mu.flatten(),torch.full((3,),3.))
        torch.testing.assert_close(sigma.flatten(),torch.full((3,),2.))
        with self.assertRaises(ValueError):
            screen.fit_only_scale(dict(data,keys=screen.recording_keys(fold['select'])),fold)

    def test_dynamic_scores_match_step6(self):
        rng = np.random.default_rng(42)
        y = rng.normal(size=(3,50,17,3)); y[:,:,0] = 0
        p = y*.5 + 1
        reference = screen.metrics(p,y)
        for k,v in screen.dynamic_metrics(p,y).items():
            self.assertAlmostEqual(v,reference[k],places=8)


if __name__ == '__main__':
    unittest.main()
