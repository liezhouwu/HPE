"""Stage 0 preflight tests."""
import ast
import importlib.util
import io
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *

d3=importlib.import_module('02_run_d3_strong_baselines')
d1=importlib.import_module('03_run_d1_p2_univariate')

class Stage0(unittest.TestCase):
    def test_no_e04_touch(self):
        self.assertEqual(len(KEYS),810)
        self.assertEqual({k[0] for k in KEYS},set(ROOMS))
        self.assertEqual(len(set(PERSON)),30)
        for room,person,_ in KEYS:
            self.assertEqual((int(person[1:])-1)//10,ROOMS.index(room))

    def test_zero_mat_read(self):
        for name in ('frame001'+'.'+'mat','env_'+'lag4','old_'+'csi_cache'):
            with self.assertRaisesRegex(RuntimeError,'Forbidden access'):
                (CACHE/name).open('rb')
        for script in ROOT.glob('*.py'):
            tree=ast.parse(script.read_text(encoding='utf-8-sig'))
            self.assertNotIn('DATA_'+'ROOT',{n.id for n in ast.walk(tree) if isinstance(n,ast.Name)})

    def test_cache_manifest_integrity(self):
        self.assertEqual(self.data['gt_rel_50'].shape,(810,50,17,3))
        self.assertTrue(all(len(a)==810 and np.isfinite(a).all() for a in self.data.values()))

    def test_bn_in_free(self):
        spec=importlib.util.spec_from_file_location('stage0_test_p2',G/'FreqTimeSpecNet'/'models.py')
        pkg=importlib.util.module_from_spec(spec); spec.loader.exec_module(pkg)
        for drop in (.2,.4):
            modules=pkg.make_model('freqtime_mix',drop).modules()
            self.assertFalse(any('BatchNorm' in type(m).__name__ or 'InstanceNorm' in type(m).__name__ for m in modules))

    def test_weiszfeld_gmed_accuracy(self):
        points=np.array([[0,0,0],[0,0,0],[0,0,0],[120,50,12]],float)
        self.assertLess(np.linalg.norm(geomed(points)),1e-5)
        self.assertGreater(np.linalg.norm(points.mean(0)),20.)

    def test_chiral_operator_invariants(self):
        gt=self.data['gt_rel_50'][::81].astype(float)
        mirror=chiral(gt)
        np.testing.assert_allclose(chiral(mirror),gt,atol=1e-5,rtol=0)
        edges=lambda x:np.linalg.norm(x[...,1:,:]-x[...,list(PARENTS),:],axis=-1)
        np.testing.assert_allclose(edges(mirror),edges(gt)[...,SWAP[1:]-1],atol=1e-5,rtol=0)
        x=np.zeros((1,50,17,3)); x[:,:,4,[0,2]]=1; x[:,:,1,[0,2]]=-1
        x[:,:,11,[0,2]]=1; x[:,:,14,[0,2]]=-1; x[:,:,13,1]=-50
        np.testing.assert_allclose(chiral(x)[:,:,16,1],-50.)
        np.testing.assert_allclose(chiral(x)[:,:,13,1],0.)

    def test_clutterfree_no_cross_clip_leak(self):
        x=np.random.default_rng(42).normal(size=(3,50,36))
        before=d1.clutterfree(x); x[1:]*=100
        np.testing.assert_allclose(before[0],d1.clutterfree(x[::-1])[-1],atol=1e-6,rtol=0)

    def test_kcodebook_no_leak(self):
        for protocol in ('LORO','LOAO','LORO_x_LOAO'):
            folds=list(d3.split(protocol)); self.assertEqual(len(folds),{'LORO':3,'LOAO':27,'LORO_x_LOAO':81}[protocol])
            for tr,te in folds:
                self.assertEqual(np.intersect1d(tr,te).size,0)
                if 'LORO' in protocol:
                    self.assertEqual(np.intersect1d(ROOM[tr],ROOM[te]).size,0)
                if 'LOAO' in protocol:
                    self.assertEqual(np.intersect1d(ACTION[tr],ACTION[te]).size,0)
            x=self.data['gt_rel_50'][:,0].copy()
            expected=d3.codebook(x[tr],2); x[te]+=3000
            np.testing.assert_array_equal(d3.codebook(x[tr],2),expected)

    def test_pa_and_rpa_distinct(self):
        x=np.random.default_rng(10).normal(size=(32,17,3))
        np.testing.assert_allclose(align_pose(x,x*2),x*2,atol=1e-12)
        self.assertGreater(np.linalg.norm(align_pose(x,x*2,False)-2*x),1.)
        y=self.data['gt_rel_50'][:3].astype(float)
        bank=y[:2,0]; want=np.stack([errors(p,y) for p in bank]).min(0)
        np.testing.assert_allclose(d3.evaluate(bank,y)[:,:3],want,atol=1e-9)

    def test_paired_signflip_holm(self):
        self.assertEqual(paired(np.ones(30))['p'],1/10001)
        self.assertEqual(paired(np.zeros(30))['p'],1.)
        np.testing.assert_allclose([r['holm_p'] for r in holm([{'p':.05},{'p':.01}])],[.05,.02])


def run(data):
    Stage0.data=data
    buf=io.StringIO()
    out=unittest.TextTestRunner(stream=buf,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Stage0))
    report=buf.getvalue(); print(report,flush=True)
    write('test_report.txt',f'PASS {out.testsRun-len(out.failures)-len(out.errors)}/{out.testsRun}\n'+report)
    if not out.wasSuccessful():
        raise RuntimeError('Stage 0 tests failed')

if __name__=='__main__':
    guarded_runs()
    run(assets.scan_cache()[1])
