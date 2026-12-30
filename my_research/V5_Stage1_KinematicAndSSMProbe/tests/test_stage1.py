import unittest
from pathlib import Path
import numpy as np


class Stage1(unittest.TestCase):
    def test_guard_path_blocks_e04_and_old_caches(self):
        from config import DATA_ROOT, guard_path
        for token in ('E04', 'S31', 'S39', 'S40', 'env_lag4', 'csi_cache'):
            with self.subTest(token=token), self.assertRaises(RuntimeError):
                guard_path(Path(f'diagnostic_{token}_file.mat'))
        for i in range(1, 298):
            name = f'frame{i:03d}.mat'
            with self.subTest(name=name):
                self.assertEqual(guard_path(DATA_ROOT / 'E01/S01/A01/wifi-csi' / name).name, name)
        with self.assertRaises(RuntimeError):
            guard_path(DATA_ROOT / 'E04/S31/A01/wifi-csi/frame040.mat')

    def test_joint_mapping_anatomy(self):
        from config import DATA_ROOT, checked_path
        from gt_kinematics import anatomy, JOINTS
        with checked_path(DATA_ROOT/'E01/S01/A01/ground_truth.npy').open('rb') as f:
            y = np.load(f, allow_pickle=False)*1000.
        result = anatomy(y)
        self.assertEqual(JOINTS.index('pelvis'), 0)
        self.assertEqual(len(JOINTS), 17)
        self.assertTrue(result['passed'], result)
        from stats_utils import align_pose
        a = y[0].astype(float)
        rotation = np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        variants = np.stack([a,2.*a@rotation + 300.,a*.5-50.])
        aligned = align_pose(variants[None,:], variants[:,None])
        np.testing.assert_allclose(aligned,np.broadcast_to(variants[:,None],(3,3,17,3)),atol=1e-9)

    def test_window_bounds_and_lag_shift(self):
        from config import TARGET_FRAMES, DENSE_FRAMES, window_indices
        for frames in (TARGET_FRAMES,DENSE_FRAMES):
            for lag, center in ((0,105),(-4,145)):
                for n in (32,64,128):
                    idx = window_indices(frames,lag,n)
                    self.assertEqual(idx[0,n//2],center)
                    self.assertEqual(idx[-1,n//2],center+2750)
                    self.assertTrue((idx>=0).all() and (idx<2970).all())
        self.assertEqual(window_indices(DENSE_FRAMES,-4,128).max(),2958)

    def test_db_to_linear_and_nonfinite_phase(self):
        from io_and_csi import decode
        legacy, h, phase = decode(np.array([20.,-np.inf,-20.,0.]), np.array([0.,np.nan,0.,np.pi/2]))
        np.testing.assert_allclose(h,[10,0,.1,1j],atol=1e-14)
        np.testing.assert_allclose(legacy,[20,0,0,0])
        self.assertEqual(phase[1],0.)
        self.assertEqual(h.dtype,np.complex128)
        self.assertTrue(np.isfinite(h).all())

    def test_conj_global_phase_invariance(self):
        from config import TARGET_FRAMES
        from io_and_csi import conjugates, cir_sequences, sym64_sequence
        rng = np.random.default_rng(42)
        h = rng.normal(size=(2970,3,114))+1j*rng.normal(size=(2970,3,114))
        drift = np.exp(1j*rng.uniform(-np.pi,np.pi,(len(h),1,1)))
        a,b = conjugates(h),conjugates(h*drift)
        for x,y in zip(a,b):
            np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)
        for f in (lambda c:cir_sequences(c,TARGET_FRAMES,0)[0],lambda c:sym64_sequence(c,TARGET_FRAMES,0)):
            np.testing.assert_allclose(f(a[1]),f(b[1]),atol=1e-10,rtol=0)

    def test_doppler_flip_invariance(self):
        from config import TARGET_FRAMES
        from io_and_csi import doppler_bands, summarize_long, summarize_short
        rng = np.random.default_rng(42)
        sig = rng.normal(size=(2970,3,114))+1j*rng.normal(size=(2970,3,114))
        for width,reduce in ((128,summarize_long),(32,summarize_short)):
            np.testing.assert_allclose(reduce(doppler_bands(sig,TARGET_FRAMES,0,width)),
                                       reduce(doppler_bands(sig.conj(),TARGET_FRAMES,0,width)),atol=1e-6,rtol=0)

    def test_partial_spearman_and_retrieval_mask(self):
        from mod1_ssm import partial_spearman, retrieval_indices
        from scipy.stats import spearmanr
        rng = np.random.default_rng(42)
        z = rng.normal(size=(3000,2))
        base = z[:,0]+z[:,1]
        x,y = base+rng.normal(0,.3,len(base)),base+rng.normal(0,.3,len(base))
        self.assertGreater(spearmanr(x,y).statistic,.9)
        # A confound with the actual composite rank and another nuisance.
        self.assertLess(abs(partial_spearman(x,y,np.c_[base,z[:,1]])),.12)
        sim = -abs(np.subtract.outer(np.arange(50),np.arange(50)))
        pred = retrieval_indices(sim,10,3)
        self.assertEqual(pred.shape,(50,3))
        self.assertTrue((abs(pred-np.arange(50)[:,None])>=10).all())
        self.assertEqual(pred[0].tolist(),[10,11,12])

    def test_loao_loro_zero_leakage(self):
        from config import keys
        from mod2_loao import folds, inner_folds, FoldTargets, Scaler, train_predict
        from stats_utils import geomed
        k = np.array(keys('full'))
        all_folds = list(folds(k,'loro_loao'))
        self.assertEqual(len(all_folds),81)
        for room,action,tr,te in all_folds:
            self.assertEqual((len(tr),len(te)),(520,10))
            self.assertTrue((k[tr,0]!=room).all() and (k[tr,2]!=action).all())
            for a,b in inner_folds(k,tr):
                self.assertEqual(len(set(k[a,0])&set(k[b,0])),0)
                self.assertTrue(set(a).issubset(tr) and set(b).issubset(tr))
        room,action,tr,te = all_folds[0]
        rng = np.random.default_rng(42)
        attrs = rng.normal(size=(810,11)); speed = rng.uniform(size=(810,8))
        x = rng.normal(size=(810,3)); y = rng.normal(size=(810,3))
        attrs2,speed2,x2,y2 = (v.copy() for v in (attrs,speed,x,y))
        for v in (attrs2,speed2,x2,y2): v[te] = 1e6
        a,b = (FoldTargets(u,v,k[:,0],tr) for u,v in ((attrs,speed),(attrs2,speed2)))
        self.assertEqual(a.q25,b.q25)
        self.assertEqual(a.heights,b.heights)
        np.testing.assert_array_equal(Scaler(x[tr]).mean,Scaler(x2[tr]).mean)
        np.testing.assert_array_equal(geomed(y[tr]),geomed(y2[tr]))
        va = train_predict(x,tr,te,tuple(inner_folds(k,tr)),lambda a,b:y[b])[1]
        vb = train_predict(x2,tr,te,tuple(inner_folds(k,tr)),lambda a,b:y2[b])[1]
        self.assertEqual(va,vb)

    def test_dense_lag_windows_share_exact_band_extraction(self):
        from config import DENSE_FRAMES, LAGS, window_indices
        from io_and_csi import dense_band_cache, doppler_bands
        rng = np.random.default_rng(43)
        db = rng.normal(size=(2970,3,114))
        conj = db + 1j*rng.normal(size=db.shape)
        cache, reverse = dense_band_cache(db,conj,with_reverse=True)
        for width in (32,128):
            centers = [window_indices(DENSE_FRAMES,lag,width)[:,width//2] for lag in LAGS]
            self.assertEqual(len(np.intersect1d(*centers)),272)
            for by_lag, direction in ((cache,1),(reverse,-1)):
                for lag in LAGS:
                    for kind,signal in (('db',db),('conj',conj)):
                        expected = doppler_bands(signal[::direction],DENSE_FRAMES,lag,width)
                        for actual,reference in zip(by_lag[lag][width,kind],expected):
                            self.assertLess(np.max(np.abs(actual-reference)),1e-10)

    def test_pose_main_errors_use_all_50_target_frames(self):
        from config import TARGET_FRAMES
        from gt_kinematics import describe
        from mod2_loao import sequence_pose_errors
        rng = np.random.default_rng(44)
        skeleton = np.r_[np.zeros((1,3)),rng.normal(0,100,(16,3))]
        gt = np.repeat(skeleton[None],297,axis=0)
        # The dense median is unchanged. Only one evaluated frame moves one joint.
        gt[TARGET_FRAMES[7],2,0] += 85.
        pose = describe(gt)
        result = sequence_pose_errors(pose.yrel[None],pose.median.reshape(1,-1),skeleton.reshape(1,-1))[0]
        self.assertAlmostEqual(result[0],85./(50*17),places=10)
        self.assertGreater(result[1],0.)
        self.assertAlmostEqual(result[2],0.,places=7)
        self.assertAlmostEqual(result[3],0.,places=7)
