"""Acceptance tests for cache alignment, decoder constraints and controls."""
import importlib
import io
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *

train=importlib.import_module('01_train_pure_dyn')
torch=train.torch


class Stage0B(unittest.TestCase):
    def test_no_e04_and_zero_mat(self):
        self.assertEqual(len(KEYS),810)
        self.assertEqual(set(ROOM),set(ROOMS))
        self.assertEqual(set(SUBJECT),{f'S{i:02}' for i in range(1,31)})
        for name in ('E'+'04','S'+'31','frame001.'+'mat','env_'+'lag4','old_'+'csi_cache'):
            with self.assertRaisesRegex(RuntimeError,'Forbidden access'):
                (CACHE/name).open('rb')

    def test_p2_alignment_exact(self):
        self.assertEqual(self.verified['clips'],810)
        self.assertEqual(self.verified['subjects'],30)
        np.testing.assert_allclose(self.verified['rel_pa_rpa_mm'],(112.536,98.477,103.633),atol=.02,rtol=0)
        self.assertAlmostEqual(self.verified['gmed_self_rel_mm'],self.verified['rel_pa_rpa_mm'][0],places=8)
        self.assertLessEqual(self.verified['p2_max_temporal_delta_mm'],1e-6)

    def test_bn_in_free(self):
        norms=(torch.nn.modules.batchnorm._BatchNorm,torch.nn.modules.instancenorm._InstanceNorm)
        for channels in (36,38):
            self.assertFalse(any(isinstance(m,norms) for m in train.PureDynTemporalNet(channels).modules()))

    def test_strict_zero_mean_and_pelvis_zero(self):
        for channels in (36,38):
            model=train.PureDynTemporalNet(channels)
            out=model(torch.randn(5,channels,50),torch.tensor([0,1,0,1,0]))
            self.assertEqual(tuple(out.shape),(5,50,17,3))
            self.assertEqual(out[:,:,0].count_nonzero().item(),0)
            self.assertLess(out.mean(1).abs().max().item(),1e-5)

    def test_clutterfree_clip_independence(self):
        x=np.random.default_rng(42).normal(size=(3,50,36)).astype(np.float32)
        original=train.clutterfree(x)[0]
        x[1:]*=100
        np.testing.assert_allclose(original,train.clutterfree(x[::-1])[-1],rtol=0,atol=1e-7)

    def test_chiral_operator_invariants(self):
        original=self.data['gt'][::27]
        mirrored=chiral(original)
        np.testing.assert_allclose(chiral(mirrored),original,rtol=0,atol=1e-5)
        bones=lambda x:np.linalg.norm(x[...,1:,:]-x[...,list(PARENTS),:],axis=-1)
        np.testing.assert_allclose(bones(mirrored),bones(original)[...,SWAP[1:]-1],rtol=0,atol=1e-5)
        residual=self.data['d_gt'][::27]
        reference=self.data['p2'][::27]
        np.testing.assert_allclose(chiral(chiral(residual,reference),reference),residual,rtol=0,atol=1e-5)

    def test_loao_chiral_pair_disjoint(self):
        folds=list(outer_folds(loao=True))
        self.assertEqual(len(folds),27)
        np.testing.assert_array_equal(np.sort(np.concatenate([test for _,_,test in folds])),np.arange(810))
        for _,source,held in folds:
            self.assertEqual((len(source),len(held)),(480,30))
            self.assertFalse(set(ROOM[source]) & set(ROOM[held]))
            actions=set(ACTION[held]); self.assertFalse(actions & set(ACTION[source]))
            self.assertEqual(sum(set(pair)<=actions for pair in PAIRS),1)
            self.assertEqual(len(actions & set(BILATERAL)),1)

    def test_anticheat_shuffle_reproducible(self):
        arrays={k:v[:2].copy() for k,v in self.data.items() if k.startswith(('spec_','S_'))}
        initial={k:v.copy() for k,v in arrays.items()}
        order=train.shuffle_order()
        self.assertFalse(np.array_equal(order,np.arange(50)))
        np.testing.assert_array_equal(order,train.shuffle_order())
        altered=train.inputs(arrays,train.ARMS[-1],order)
        np.testing.assert_array_equal(altered,train.inputs(arrays,train.ARMS[-1],train.shuffle_order()))
        similarity=arrays['S_dyn_cir_m4']
        np.testing.assert_allclose(altered[:,1:,37],1-similarity[:,order[1:],order[:-1]],rtol=0,atol=1e-7)
        pred=self.data['d_gt'][:2].copy(); snapshot=pred.copy()
        reversed_pred=train.reverse(pred)
        np.testing.assert_array_equal(reversed_pred,train.reverse(pred))
        reversed_pred.fill(0)
        np.testing.assert_array_equal(pred,snapshot)
        for k in arrays:
            np.testing.assert_array_equal(arrays[k],initial[k])


def run(data,verified):
    Stage0B.data,Stage0B.verified=data,verified
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Stage0B)
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    passed=result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped)
    report=f'PASS {passed}/8\n'+stream.getvalue()
    write(ROOT/'reports'/'test_report.txt',report)
    print(report,flush=True)
    if passed!=8:
        raise RuntimeError('Stage 0B acceptance tests failed')


if __name__=='__main__':
    guarded_runs()
    torch.set_num_threads(1)
    run(*importlib.import_module('00_verify_p2_and_cache').verify())
