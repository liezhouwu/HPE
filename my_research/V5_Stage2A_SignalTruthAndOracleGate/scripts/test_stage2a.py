import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core import OUT, TARGET_FRAMES, DENSE_FRAMES, REVERSE, HALF_ROLL, guard, permute_ssm, window_indices
from features import Cache, SHAPES, ssm, velocity_trace
from frozen_math import align_pose, conjugates, decode, geomed, paired, holm
from retrieval import (Ranker, STARTS, SUB_TRI, W, assembled, best_shifts, candidate_pool, pose_errors,
                       sub_features, sub_scores)
from truth import active_frames, masks, mpjpe_matrix, nn_errors


class Stage2A(unittest.TestCase):
    def test_scope_blocks_forbidden_paths(self):
        for path in ('root/E04/S01','root/E01/S31','root/S40', 'root/csi_cache/test','root/env_lag4/test','root/../path'):
            with self.subTest(path=path), self.assertRaises(RuntimeError):
                guard(path)
        self.assertEqual(guard('root/E01/S01/A01/wifi-csi/frame040.mat').name,'frame040.mat')
        with self.assertRaises(RuntimeError): guard('root/E04/S01/wifi-csi/frame040.mat')

    def test_negative_four_window_center_and_edges(self):
        self.assertEqual(window_indices(np.array([10]),-4,128)[0,64],145)
        for n in (10,32,128):
            for lag in (0,-4):
                ix = window_indices(DENSE_FRAMES,lag,n)
                self.assertEqual(ix.shape,(276,n)); self.assertGreaterEqual(ix.min(),0); self.assertLess(ix.max(),2970)
        with self.assertRaises(ValueError): window_indices(np.array([296]),-4,128)
        with self.assertRaises(ValueError): window_indices(np.array([0]),0,128)

    def test_corrected_weiszfeld_overlap_and_outlier(self):
        x = np.array([[1,2,3],[1,2,3],[1,2,3],[1,2,3],[100,50,90]],float)
        np.testing.assert_allclose(geomed(x),[1,2,3],atol=1e-6,rtol=0)
        np.testing.assert_array_equal(geomed(x[:4]),x[0])
        np.testing.assert_allclose(geomed(np.array([[2,0,0],[-2,0,0],[0,0,0.]])),0.,atol=1e-10)

    def test_scaled_and_rigid_alignment(self):
        x = np.random.default_rng(42).normal(size=(50,17,3))
        y = 2*x+3
        ref = x[None]
        a = pose_errors(ref,y)[0]
        self.assertLess(a[1],1e-12); self.assertGreater(a[2],.5)
        for scale,value in zip((True,False),a[1:]):
            self.assertAlmostEqual(np.linalg.norm(align_pose(x,y,scale=scale)-y,axis=-1).mean(),value,places=12)
        reflected = x*np.array([-1,1,1]); self.assertGreater(np.linalg.norm(align_pose(x,reflected)-reflected),.1)

    def test_ground_truth_distance_active_masks_and_small_skip(self):
        x = np.zeros((50,17,3)); x[20,:,0] = 100
        d = mpjpe_matrix(x); self.assertEqual(-d[20,4],-100.)
        self.assertTrue(np.all(np.diag(d)==0))
        class GT: d_init = np.arange(50)*3.
        mask = active_frames(GT.d_init,'active_only_clipmed')
        self.assertEqual(np.flatnonzero(mask).tolist(),list(range(25,45)))
        good,up,n = masks(GT,'active_only_60mm')
        i,j = np.where(up); self.assertTrue(np.all((j-i)>=10)); self.assertTrue(np.all((i>=20)&(j<=44)))
        self.assertEqual(n,120)
        GT.d_init = np.zeros(50); self.assertEqual(masks(GT,'active_only_60mm')[2],0)
        self.assertEqual(nn_errors(-d,masks(GT,'active_only_60mm')[0],d,d)['nn1_rel_mm'],'')

    def test_permutation_consistency(self):
        y = np.random.default_rng(3).normal(size=(50,17,3))
        m = -mpjpe_matrix(y)
        for p in (REVERSE,HALF_ROLL):
            np.testing.assert_array_equal(permute_ssm(m,p),-mpjpe_matrix(y[p]))
            np.testing.assert_array_equal(permute_ssm(permute_ssm(m,p),p),m)

    def test_candidates_and_test_metadata_never_pass_to_ranker(self):
        keys = [('E01','S01','A01'),('E01','S02','A02'),('E02','S11','A01'),('E03','S21','A02')]
        p = candidate_pool(keys)
        self.assertEqual(np.flatnonzero(p['LORO'][0]).tolist(),[2,3])
        self.assertEqual(np.flatnonzero(p['LORO_x_LOAO'][0]).tolist(),[3])
        rng = np.random.default_rng(9)
        bank = Ranker({'S':rng.normal(size=(4,50,50))},rng.normal(size=(4,276)),wifi=False)
        for ranks in bank.lists(0,np.flatnonzero(p['LORO_x_LOAO'][0])).values():
            self.assertEqual(ranks.tolist(),[3])

    def test_subwindow_vectorization_and_stitching(self):
        rng = np.random.default_rng(11)
        a = sub_features(rng.normal(size=(3,50,50)),rng.normal(size=(3,50)))
        score = sub_scores(a[0],a[1:]); flat = a[1:].reshape(-1,121)
        expected = np.array([[np.dot(q,c) for c in flat] for q in a[0]])
        self.assertEqual(len(SUB_TRI[0]),105); self.assertLessEqual(np.max(abs(score-expected)),1e-5)
        self.assertEqual(STARTS[-1]+W,50)
        pose = rng.normal(size=(3,50,17,3))
        ids = (len(STARTS)+np.arange(len(STARTS)))[:,None]
        np.testing.assert_allclose(assembled(pose,ids)[0],pose[1],atol=1e-12,rtol=0)

    def test_sign_flip_holm(self):
        a,b = paired(np.arange(1,31)),paired(np.zeros(30))
        self.assertEqual(a,paired(np.arange(1,31))); self.assertEqual(a['wins'],30); self.assertEqual(b['p'],1.)
        holm([a,b]); self.assertAlmostEqual(a['holm_p'],2*a['p']); self.assertEqual(b['holm_p'],1.)

    def test_doppler_flip_and_bad_amplitude(self):
        rng = np.random.default_rng(14)
        amp = rng.uniform(0,20,(2970,3,114)); phase = rng.normal(size=amp.shape)
        amp[0,0,0] = -np.inf; phase[0,0,0] = np.nan
        db,h,corrected = decode(amp,phase)
        self.assertEqual((db[0,0,0],h[0,0,0],corrected[0,0,0]),(0.,0j,0.))
        u,log = conjugates(h)
        for a,b in zip(ssm(db,u,log,-4)[0],ssm(db,u.conj(),log.conj(),-4)[0]):
            self.assertLessEqual(np.max(abs(a-b)),1e-12)
        for w in (32,128):
            self.assertLessEqual(np.max(abs(velocity_trace(log,w)-velocity_trace(log.conj(),w))),1e-12)

    def test_cache_scope_identity_and_idempotent_resume(self):
        with self.assertRaises(RuntimeError): Cache(OUT.parent/'outside_cache')
        with tempfile.TemporaryDirectory(dir=OUT/'smoke') as tmp:
            root = Path(tmp)/'own'; c = Cache(root)
            key = ('E01','S01','A01'); self.assertIsNone(c.load(key))
            arrays = {k:np.zeros(shape,np.float32) for k,shape in SHAPES.items()}
            c.save(key,arrays,dict(extract_wall_s=1.,flip_max_abs=0.))
            paths = c.paths(key); orig = tuple(p.stat().st_mtime_ns for p in paths)
            for k,v in Cache(root).load(key)[0].items(): np.testing.assert_array_equal(v,arrays[k])
            self.assertEqual(orig,tuple(p.stat().st_mtime_ns for p in paths))
            copied = Path(tmp)/'copied'; copied.mkdir()
            (copied/'manifest.json').write_bytes((root/'manifest.json').read_bytes())
            with self.assertRaisesRegex(RuntimeError,'manifest mismatch'): Cache(copied)
            meta = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
            meta['lags'] = [0]; (root/'manifest.json').write_text(json.dumps(meta),encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError,'manifest mismatch'): Cache(root)

    def test_speed_shift_sign(self):
        q = np.random.default_rng(10).normal(size=50)
        v = np.r_[np.zeros(4),q[:-4]]
        self.assertEqual(best_shifts(q,v[None]).tolist(),[4])
