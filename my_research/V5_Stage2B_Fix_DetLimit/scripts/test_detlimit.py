"""Acceptance tests with synthetic packs, independent of the smoke cohort."""
import inspect
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

from core import (Boundary, CACHE, OUT, RAW, REQUIRED, STAGE, TARGET, folds, inventory,
                  manifest_shapes, path_guard, read_pack)
from evaluation import measure, output
from model import (ARMS, DIST, MAIN, PROTO, SPEC, Clips, Decoder, Objective, WeightAverage,
                   centers, fit, fit_prototypes, fit_scale, fold_targets, train_anchor)
from primitives import check_no_norm, holm, paired


def demo(seed):
    rng=np.random.default_rng(seed)
    pack={k:rng.normal(size=shape).astype(np.float32) for k,shape in REQUIRED.items()}
    pack['gt_rel_50'][:,0] = 0
    return pack


def cpu():
    return torch.device('cpu')


def proto_fixture():
    p=torch.randn(16,17,3)
    p[:,0]=0.
    return p


class Acceptance(unittest.TestCase):
    def test_01_scope_zero_mat_and_historical_read_only(self):
        for piece in ('E04','S31','S40','env_lag4','old_csi_cache','frame001.mat','frame001.MAT'):
            with self.assertRaises(RuntimeError):
                path_guard(OUT/piece)
        hook=Boundary()
        for p,flags in ((STAGE/'file.txt',2),(CACHE/'manifest.json',2),
                        (RAW/'E01'/'S01'/'A01'/'ground_truth.npy',0),(CACHE/'E01_S01_A01.meta.json',0)):
            with self.assertRaises(RuntimeError):
                hook('open',(str(p),None,flags))
        self.assertEqual(hook.opened_mat_count,0)
        with self.assertRaises(RuntimeError):
            hook('os.rename',(str(STAGE/'file.txt'),str(OUT/'file.txt')))

    def test_02_manifest_and_required_keys(self):
        fields = {k:list(s) for k,s in REQUIRED.items()}
        meta=dict(schema=1,stage='Stage2B',owner=CACHE.as_posix(),raw_root=RAW.as_posix(),source_hash='fixture',
                  dtype='float32',targets=TARGET.tolist(),dense=list(range(10,286)),lags=[-4,0],shape=fields,
                  pooling='clipped ±2 mean of log1p band power / GT velocity')
        self.assertEqual(manifest_shapes(meta,CACHE,'fixture'),REQUIRED)
        with self.assertRaises(ValueError):
            manifest_shapes(dict(meta,lags=[0]),CACHE,'fixture')
        p=demo(0)
        def pack(values):
            buffer=io.BytesIO(); np.savez(buffer,**values); buffer.seek(0); return buffer
        for k,v in read_pack(pack(p),REQUIRED,retain=True).items():
            np.testing.assert_array_equal(p[k],v)
        wrong = p.pop('S_amp_db_m4')
        with self.assertRaises(ValueError):
            read_pack(pack(p),REQUIRED)
        wrong[0,0]=np.nan; p['S_amp_db_m4']=wrong
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            read_pack(pack(p),REQUIRED)

    def test_03_bn_and_in_forbidden(self):
        for arm in ARMS:
            check_no_norm(Decoder(arm,proto_fixture() if arm==PROTO else None))
        for norm in (torch.nn.BatchNorm2d(2),torch.nn.InstanceNorm1d(2)):
            with self.assertRaises(AssertionError):
                check_no_norm(torch.nn.Sequential(norm))

    @torch.no_grad()
    def test_04_pelvis_and_batch_independence_all_arms(self):
        c=Clips([demo(i) for i in range(3)],cpu()); ix=torch.arange(3); mu=torch.randn(17,3)
        for arm in ARMS:
            scale=fit_scale(c,ix,arm)
            m=Decoder(arm,proto_fixture() if arm==PROTO else None).eval()
            one=m(*c.inputs(ix[1:2],arm,scale),mu)[0]
            batch=m(*c.inputs(ix,arm,scale),mu)[0]
            self.assertEqual(torch.count_nonzero(batch[:,:,0]).item(),0)
            self.assertLessEqual((one-batch[1:2]).abs().max().item(),1e-5)

    @torch.no_grad()
    def test_05_convex_weights_and_zero_mean_dynamic(self):
        proto=proto_fixture(); model=Decoder(PROTO,proto).eval()
        pred,d,w=model(torch.randn(3,50,40),torch.randn(3,50,50,5),torch.randn(17,3))
        self.assertTrue(torch.all(w>=0))
        torch.testing.assert_close(w.sum(-1),torch.ones(3),rtol=0,atol=2e-7)
        self.assertLessEqual(d.mean(1).abs().max().item(),1e-6)
        anchor=pred-d
        self.assertTrue(torch.all(anchor>=proto.amin(0)-1e-6) and torch.all(anchor<=proto.amax(0)+1e-6))
        self.assertFalse(model.prototypes.requires_grad)
        self.assertNotIn('prototypes',dict(model.named_parameters()))

    def test_06_no_held_out_or_label_dependence(self):
        clips=Clips([demo(i) for i in range(13)],cpu()); ix=torch.arange(12)
        before=fit_scale(clips,ix,MAIN)
        y=fold_targets(clips,ix); mu=train_anchor(y,cpu())
        p,n=fit_prototypes(centers(y),42,cpu()); self.assertEqual(len(n),4)
        for v in clips.data.values():
            v[12].fill_(1e6)
        after=fit_scale(clips,ix,MAIN)
        y=fold_targets(clips,ix)
        q,m=fit_prototypes(centers(y),42,cpu())
        self.assertEqual(n,m); self.assertTrue(torch.equal(p,q))
        self.assertTrue(torch.equal(mu,train_anchor(y,cpu())))
        self.assertTrue(torch.equal(before.mean,after.mean) and torch.equal(before.std,after.std))
        for f in (fit_prototypes,fit_scale,fit,Decoder.forward):
            self.assertNotIn('action_id',inspect.signature(f).parameters)
        for room,train,test in folds([k[0] for k in inventory()]):
            self.assertEqual((len(train),len(test)),(540,270))
            self.assertTrue(all(inventory()[i][0]!=room for i in train))

    def test_07_distance_loss_rejects_micro_motion(self):
        obj=Objective(DIST)
        y=torch.zeros(1,50,17,3); y[0,:,1:,0]=torch.linspace(-.2,.2,50)[:,None]
        self.assertEqual(obj.dist_term(y,y).item(),0.)
        self.assertGreater(obj.dist_term(y*.01,y).item(),.08)
        for pred in (y.clone(),torch.zeros_like(y)):
            pred.requires_grad_()
            obj.dist_term(pred,torch.zeros_like(y)).backward()
            self.assertTrue(torch.isfinite(pred.grad).all())

    def test_08_static_and_dynamic_decomposition(self):
        gt=np.zeros((1,50,17,3)); gt[:,:,1:,0]=np.arange(-25,25)[None,:,None]+.5
        const=np.zeros_like(gt); const[:,:,1:,0]=11.3
        s=measure(const,gt)[0]
        self.assertEqual((s['pred_dyn_rms_mm'],s['dyn_rms_ratio']),(0.,0.))
        self.assertAlmostEqual(s['static_err_mm'],11.3*16/17,places=12)
        self.assertAlmostEqual(s['dyn_res_err_mm'],12.5*16/17,places=12)
        s=measure(gt+const,gt)[0]
        self.assertAlmostEqual(s['static_err_mm'],11.3*16/17,places=10)
        self.assertAlmostEqual(s['dyn_res_err_mm'],0.,places=10)
        s=measure(gt*2,gt)[0]
        self.assertAlmostEqual(s['static_err_mm'],0.,places=12)
        self.assertAlmostEqual(s['dyn_res_err_mm'],12.5*16/17,places=12)
        self.assertAlmostEqual(s['pred_dyn_rms_mm'],2*np.sqrt(np.mean((np.arange(50)-24.5)**2)))

    @torch.no_grad()
    def test_09_synchronous_permutations_and_no_s(self):
        c=Clips([demo(0)],cpu()); ix=torch.tensor([0]); spec,ss=c.physical(ix,MAIN)
        for p in (torch.arange(49,-1,-1),torch.arange(50).roll(25),
                  torch.tensor(np.random.default_rng(42).permutation(50))):
            ns,nss=c.physical(ix,MAIN,p)
            self.assertTrue(torch.equal(ns,spec[:,p])); self.assertTrue(torch.equal(nss,ss[:,:,p][:,:,:,p]))
        scale=fit_scale(c,ix,SPEC); mu=torch.zeros(17,3); model=Decoder(SPEC).eval()
        x,p=c.inputs(ix,SPEC,scale); self.assertEqual(p.shape[-1],1)
        a=model(x,p,mu)[0]
        for key in ('S_dyn_cir_m4','S_unit_full_m4','S_amp_db_m4'):
            c.data[key].fill_(1e4)
        b=model(*c.inputs(ix,SPEC,scale),mu)[0]
        self.assertTrue(torch.equal(a,b))

    def test_10_swa_sign_flip_and_holm(self):
        model=torch.nn.Linear(1,1,bias=False); model.register_buffer('fixed',torch.tensor(9.))
        average=WeightAverage()
        for v in (1.,2.,6.):
            with torch.no_grad(): model.weight.fill_(v)
            average.add(model)
        average.apply(model)
        self.assertEqual(model.weight.item(),3.); self.assertEqual(model.fixed.item(),9.)
        self.assertEqual(paired(np.ones(30))['p'],1/10001)
        self.assertEqual(paired(np.zeros(30))['p'],1.)
        result=holm([{'p':.04},{'p':.01},{'p':.02}])
        np.testing.assert_allclose([r['holm_p'] for r in result],[.04,.03,.04])


    def test_11_full_action_output_keeps_seed_and_mean_rows(self):
        clips=(('E01','S01','A01'),('E01','S02','A01'))
        rows=[dict(clip_index=i,arm=MAIN,condition='normal',seed=seed,rel_mpjpe_mm=float(value))
              for i,seed,value in ((0,42,10),(0,43,14),(1,42,24),(1,43,32))]
        with patch('evaluation.csv_out') as save:
            subjects,_=output(OUT,rows,clips,smoke=False)
        files={path.name:table for (path,table),_ in save.call_args_list}
        action=files['loro_per_action.csv']
        self.assertEqual([(r['seed'],r['rel_mpjpe_mm'],r['n_rows']) for r in action],
                         [(42,17.,2),(43,23.,2),('mean',20.,2)])
        self.assertTrue(any(r['seed']==42 for r in subjects))


def run_tests():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Acceptance)
    total=suite.countTestCases()
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    passed=result.testsRun-len(result.errors)-len(result.failures)-len(result.skipped)
    body=stream.getvalue().replace(' ... ok',' ... PASS').replace(' ... ERROR',' ... FAIL')
    return result.wasSuccessful() and not result.skipped,f'PASS {passed}/{total}; SKIP {len(result.skipped)}\n'+body
