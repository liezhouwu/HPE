"""Stage 2B acceptance tests; reference packs are for audit only."""
import inspect
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from core import DENSE_FRAMES, folds, guard, keys, legal_key, pool_dense, window_indices
from evaluate import measure
from features import CACHE, SHAPES, Cache, ground, reference_check, wifi_features
from frozen_math import _dense_bands, conjugates, decode, holm, paired
from model import ARMS, BONES, Clips, Objective, TopoDynNet, check_no_norm, fit, fit_scaler, train_median


def demo(seed=9):
    rng = np.random.default_rng(seed)
    pack = {k:rng.normal(size=shape).astype(np.float32) for k,shape in SHAPES.items()}
    pack['gt_rel_50'][:,0] = 0
    return pack


class Acceptance(unittest.TestCase):
    def test_01_path_isolation(self):
        for x in ('E04','S31','S40','env_lag4','csi_cache'):
            with self.assertRaises(RuntimeError):
                guard(Path('dataset')/x/'clip')
        with self.assertRaises(RuntimeError):
            legal_key(('E02','S01','A01'))
        with self.assertRaises(RuntimeError):
            Cache(CACHE.parent/'outside_cache')

    def test_02_no_batch_or_instance_norm(self):
        for arm in ARMS:
            check_no_norm(TopoDynNet(arm))
        for norm in (torch.nn.BatchNorm1d(2),torch.nn.InstanceNorm3d(2)):
            with self.assertRaises(AssertionError):
                check_no_norm(torch.nn.Sequential(torch.nn.Sequential(norm)))

    @torch.no_grad()
    def test_03_pelvis_and_zero_mean_dynamic(self):
        model = TopoDynNet().eval()
        p,d,g = model(torch.randn(2,50,40), torch.randn(2,50,50,5), torch.randn(2,70),torch.randn(17,3))
        self.assertEqual(0,torch.count_nonzero(p[:,:,0]).item())
        self.assertEqual(0,torch.count_nonzero(d[:,:,0]).item())
        self.assertLessEqual(d.mean(1).abs().max().item(),1e-6)
        self.assertTrue(torch.all((g>0)&(g<1)))

    @torch.no_grad()
    def test_04_parameter_budget_batch_independence(self):
        model = TopoDynNet().eval()
        count = sum(p.numel() for p in model.parameters())
        self.assertTrue(80_000 <= count <= 300_000)
        data = [torch.randn(3,*shape) for shape in ((50,40),(50,50,5),(70,))]
        mu = torch.zeros(17,3)
        single = model(*(x[1:2] for x in data),mu)[0]
        batch = model(*data,mu)[0][1:2]
        self.assertLessEqual((single-batch).abs().max().item(),1e-5)

    def test_05_lag_center_window_and_flip(self):
        self.assertEqual(window_indices([10],-4,32)[0,16],145)
        with self.assertRaises(ValueError):
            window_indices([293],-4,128)
        rng = np.random.default_rng(8)
        amp = rng.normal(9,6,(2970,3,114)); amp[0,0,0] = -np.inf
        phase = rng.normal(0,2,amp.shape); phase[0,0,0] = np.inf
        db,h,clean_phase = decode(amp,phase)
        self.assertEqual((db[0,0,0],h[0,0,0],clean_phase[0,0,0]),(0,0j,0))
        u,l = conjugates(h)
        original, flipped = wifi_features(db,u,l), wifi_features(db,u.conj(),l.conj())
        self.assertLessEqual(max(np.max(np.abs(value-flipped[k])) for k,value in original.items()),1e-12)
        expected = pool_dense(np.log1p(_dense_bands(l,DENSE_FRAMES+4,128)[0]))
        np.testing.assert_allclose(original['spec_128_conj_m4'],expected,rtol=0,atol=1e-12)

    def test_06_stage2a_readonly_reference(self):
        results = type(self).reference()
        if not results:
            self.skipTest('Stage 2A reference packs not present')
        self.assertEqual(len(results),3)
        self.assertLessEqual(max(max(r['errors'].values()) for r in results),1e-5)

    def test_07_scaler_ignores_heldout(self):
        clips = Clips([demo(0),demo(1),demo(2)],torch.device('cpu'))
        ix = torch.tensor([0,1]); arm = ARMS[0]
        before = fit_scaler(clips,ix,arm)
        mu = train_median(clips,ix)
        for x in clips.data.values():
            x[2].fill_(1e6)
        after = fit_scaler(clips,ix,arm)
        self.assertTrue(all(torch.equal(getattr(before,n),getattr(after,n)) for n in vars(before)))
        self.assertTrue(torch.equal(mu,train_median(clips,ix)))
        spec,_ = clips.physical(ix,arm)
        torch.testing.assert_close(before.spec_mean,spec.flatten(0,1).mean(0))

    def test_08_action_blind_interfaces(self):
        self.assertEqual(tuple(inspect.signature(fit).parameters),
                         ('clips','train_index','arm','seed','epochs','average','mu_train','scaler','check'))
        self.assertEqual(tuple(inspect.signature(TopoDynNet.forward).parameters),('self','x','pairs','g','mu_train'))
        clips = Clips([demo()],torch.device('cpu'))
        self.assertEqual(set(clips.data),set(SHAPES))

    def test_09_losses_finite_gradients_and_static_mask(self):
        self.assertEqual(len(set(BONES)),16)
        self.assertEqual(set(x[1] for x in BONES),set(range(1,17)))
        torch.manual_seed(7)
        p = torch.randn(2,50,17,3,requires_grad=True)
        y = torch.randn_like(p)
        y[1].fill_(0.0)
        obj = Objective(ARMS[0]); parts = obj.parts(p,y)
        for loss in parts:
            grad, = torch.autograd.grad(loss,p,retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all() and torch.count_nonzero(grad)>0)
        self.assertAlmostEqual(parts[2].item(),obj.parts(p[:1],y[:1])[2].item(),places=6)
        self.assertEqual(obj.parts(p,torch.zeros_like(y))[2].item(),0.)

    def test_10_controls_permute_both_axes_and_no_s_isolation(self):
        clips = Clips([demo()],torch.device('cpu'))
        idx = torch.tensor([0]); spec,ss = clips.physical(idx,ARMS[0]); scale = fit_scaler(clips,idx,ARMS[0])
        for p in (torch.arange(49,-1,-1),torch.arange(50).roll(25),
                  torch.tensor(np.random.default_rng(42).permutation(50))):
            ns,nss = clips.physical(idx,ARMS[0],p)
            torch.testing.assert_close(ns,spec[:,p],rtol=0,atol=0)
            torch.testing.assert_close(nss,ss[:,:,p][:,:,:,p],rtol=0,atol=0)
            _,_,g = clips.inputs(idx,ARMS[0],scale,p)
            expected = torch.cat([torch.diagonal(nss,offset=k,dim1=-2,dim2=-1).mean(-1)[...,None]
                                  for k in range(1,36)],-1).flatten(1)
            torch.testing.assert_close(g*scale.prof_std+scale.prof_mean,expected,atol=1e-7,rtol=1e-5)
        nos = 'spec_only_no_S'
        x,p,g = clips.inputs(idx,nos,fit_scaler(clips,idx,nos))
        self.assertEqual(tuple(x.shape),(1,50,36))
        self.assertEqual(torch.count_nonzero(p[...,:4]).item(),0)
        self.assertAlmostEqual(p[0,0,49,4].item(),1.)
        self.assertEqual(g.numel(),0)

    def test_11_folds_hold_room_and_action(self):
        data = keys(False)
        self.assertEqual(len(data),810)
        for held in (None,('A12','A24')):
            for name,train,test in folds(data,held):
                self.assertFalse(set(data[i][0] for i in train)&set(data[i][0] for i in test))
                self.assertEqual((len(train),len(test)),(540,270) if held is None else (520,10))
                if held:
                    self.assertFalse(set(data[i][2] for i in train)&set(data[i][2] for i in test))

    def test_12_cache_manifest_integrity_and_resume(self):
        with tempfile.TemporaryDirectory(prefix='test_pack_',dir=CACHE) as path:
            key = ('E01','S01','A01'); cache = Cache(path)
            self.assertIsNone(cache.read(key))
            p = demo(); cache.write(key,p)
            expected, marker = cache.paths(key)
            before = expected.stat().st_mtime_ns
            for n,v in Cache(path).read(key).items():
                np.testing.assert_array_equal(p[n],v)
            self.assertEqual(before,expected.stat().st_mtime_ns)
            saved = marker.read_text(encoding='utf-8')
            marker.write_text('{}',encoding='utf-8')
            with self.assertRaises(ValueError):
                cache.read(key)
            marker.write_text(saved,encoding='utf-8')
            manifest = cache.root/'manifest.json'
            fields = json.loads(manifest.read_text(encoding='utf-8')); fields['lags']=[0]
            manifest.write_text(json.dumps(fields),encoding='utf-8')
            with self.assertRaises(ValueError):
                Cache(path)

    def test_13_sign_flip_and_holm(self):
        self.assertEqual(paired(np.zeros(30))['p'],1.)
        self.assertEqual(paired(np.ones(30))['p'],1/10001)
        rows = holm([{'p':.04},{'p':.01},{'p':.02}])
        np.testing.assert_allclose([r['holm_p'] for r in rows],[.04,.03,.04])

    def test_14_evaluation_units_and_static_dynamics(self):
        p = np.broadcast_to(demo()['gt_rel_50'][0],(1,50,17,3)).copy()
        y = p*2
        score = measure(p,y)[0]
        self.assertAlmostEqual(score['rel_mpjpe_mm'],np.linalg.norm(p,axis=-1).mean(),places=6)
        self.assertLess(score['pa_mpjpe_mm'],1e-9)
        self.assertGreater(score['rigid_pa_mpjpe_mm'],0.)
        self.assertEqual((score['speed_rho'],score['dyn_cos'],score['topo_rho']),(0.,0.,0.))
        raw = np.zeros((297,17,3)); raw[:,1:,1] = .001*np.arange(297)[:,None]
        info = ground(raw)
        np.testing.assert_allclose(info['gt_rel_50'][:,1,1],np.linspace(10,285,50,dtype=int))
        np.testing.assert_allclose(info['gt_v_50'],np.log1p(10.))


def run_tests(reference):
    Acceptance.reference = staticmethod(reference)
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Acceptance)
    total = suite.countTestCases()
    result = unittest.TextTestRunner(stream=stream,verbosity=2,failfast=True).run(suite)
    passed = result.testsRun - len(result.errors) - len(result.failures) - len(result.skipped)
    lines = stream.getvalue().replace(' ... ok',' ... PASS').replace(' ... ERROR',' ... FAIL')
    return result.wasSuccessful(), f'PASS {passed}/{total}; SKIP {len(result.skipped)}\n'+lines

