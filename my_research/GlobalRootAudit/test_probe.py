import unittest
from pathlib import Path
import numpy as np
import run_probe as probe


class GlobalRootTests(unittest.TestCase):
    def test_guard_path(self):
        self.assertEqual(probe.guard_path(Path('E01/S01/A01/x')).parts[-3:], ('S01','A01','x'))
        for bad in ('E04/x', 'E01/S31/A01', 'E01/S40/A01', 'env_lag4/x', 'csi_cache/x'):
            with self.assertRaises(ValueError): probe.guard_path(Path(bad))
        with self.assertRaises(ValueError): probe.validate_key(('E04','S01','A01'))

    def test_absolute_relative_algebra_and_vertical_axis(self):
        rng=np.random.default_rng(42); n=8
        root=np.repeat(rng.normal(size=(n,1,3))*10,50,axis=1)
        rel=rng.normal(size=(n,16,3)); rel_gt=rng.normal(size=(n,16,3))
        gt=np.concatenate([root[:,:,None,:], root[:,:,None,:]+rel_gt[:,None]],axis=2)
        a,_,_=probe.metric_arrays(root.mean(1), rel, gt)
        b=probe.rel_metric(rel, rel_gt)
        self.assertAlmostEqual(float(a.mean()), float(b.mean()), places=10)
        pose=np.zeros((n,50,17,3)); pose[:,:,0]=root
        pose[:,:,1]=root+np.array([0,0,1.0]); pose[:,:,2]=root+np.array([0,0,-1.0]); pose[:,:,3]=root+np.array([0,0,2.0])
        axis, sign, _=probe.vertical_axis(pose)
        self.assertEqual(axis,2); self.assertEqual(sign,1)
        perm=[2,0,1]; p=pose[...,perm]; axis2,_,_=probe.vertical_axis(p); self.assertEqual(axis2,perm.index(2))

    def test_tof_raw_frequency_phase_and_neighborhoods(self):
        rng=np.random.default_rng(7); cir=np.zeros((3,128,297),complex)
        cir[:,0,:]=1; cir[:,3,:]=.2; cir[:,7,:]=.1
        H=np.fft.fft(cir,axis=1)[:,:114,:]
        base=probe.tof_proxy(H)
        shifted=H*np.exp(-2j*np.pi*np.arange(114)[:,None]*3/128)
        shifted_out=probe.tof_proxy(shifted)
        # PDP/energy summaries remain shift-invariant; raw adjacent phase is not.
        np.testing.assert_allclose(base.reshape(3,13)[:,:6],shifted_out.reshape(3,13)[:,:6],atol=1e-5,rtol=0)
        for row in base.reshape(3,13):
            self.assertGreaterEqual(row[3],0.0)
            self.assertLessEqual(row[3],row[4])
            self.assertLessEqual(row[4],row[5])
            self.assertLessEqual(row[5],1.0+1e-6)
        # A pure single-path linear phase recovers its adjacent-subcarrier slope.
        tau=5; k=np.arange(114)[:,None]; x=np.exp(-2j*np.pi*k*tau/128)*np.ones((1,40))
        out=probe.tof_proxy(np.stack([x,x,x],axis=0)).reshape(3,13)
        expected=-2*np.pi*tau/128
        np.testing.assert_allclose(out[:,12],expected,atol=1e-5,rtol=0)

    def test_aoa_common_phase_and_angle_response(self):
        rng=np.random.default_rng(9); base=np.exp(1j*rng.normal(size=(1,114,297)))
        H=np.concatenate([base,base*np.exp(1j*.35),base*np.exp(1j*.7)],axis=0)
        phase=np.exp(1j*rng.uniform(-np.pi,np.pi,size=(297,)))[None,None,:]
        np.testing.assert_allclose(probe.aoa_proxy(H),probe.aoa_proxy(H*phase),atol=1e-5,rtol=0)
        altered=H.copy(); altered[1]*=np.exp(1j*.9)
        self.assertGreater(float(np.linalg.norm(probe.aoa_proxy(H)-probe.aoa_proxy(altered))),1e-3)

    def test_zero_leakage_ridge_and_positive_control(self):
        rng=np.random.default_rng(3); n=36
        rooms=np.repeat(['E01','E02','E03'],12); x=rng.normal(size=(n,4)); y=np.column_stack([2*x[:,0],rng.normal(size=n),rng.normal(size=n)])
        source=np.flatnonzero(rooms!='E03'); alpha,_=probe.select_ridge(x[source],y[source],rooms[source])
        x2=x.copy(); y2=y.copy(); x2[~np.isin(rooms,['E01','E02'])]=1e9; y2[~np.isin(rooms,['E01','E02'])]=-1e9
        alpha2,_=probe.select_ridge(x2[source],y2[source],rooms[source]); np.testing.assert_array_equal(alpha,alpha2)
        p,_=probe.fit_predict_ridge(x[source],y[source],x[source],alpha)
        self.assertGreater(probe.r2_score(y[source,0],p[:,0]),.95)
        self.assertTrue(alpha[1] <= 1e6)

    def test_metric_root_rmse_is_pelvis_only(self):
        root=np.zeros((2,3)); rel=np.zeros((2,16,3)); gt=np.zeros((2,50,17,3)); gt[:,:,1:,0]=100.
        _,_,xyz=probe.metric_arrays(root,rel,gt)
        np.testing.assert_allclose(xyz,0.0)

    def test_route_root_separates_oof_selection_and_held_inference(self):
        rng=np.random.default_rng(123); n=len(probe.KEYS); abs_root=np.zeros((n,50,3))
        labels=np.array([probe.geo.prior.ACTION_MAP[a] for a in probe.ACTION])
        # Source/held observations have a stable action-coded root signal.
        abs_root[:,:,0]=labels[:,None]*10.0
        logits=np.zeros((n,27)); logits[np.arange(n),labels]=10.0
        held_room='E03'; split=probe.shared.split_fold(held_room)
        fit=np.flatnonzero(np.isin(probe.PERSON,split['fit'])); held=np.flatnonzero(np.isin(probe.PERSON,split['held']))
        source=np.sort(np.r_[fit,np.flatnonzero(np.isin(probe.PERSON,split['select']))])
        pred1,g1,c1,d1=probe.route_root(abs_root,logits.copy(),logits.copy(),fit,source,held)
        held_logits=logits.copy(); held_logits[held]=0.; held_logits[held, (labels[held]+1)%27]=10.
        abs_mut=abs_root.copy(); abs_mut[held]+=1e9
        pred2,g2,c2,d2=probe.route_root(abs_mut,logits.copy(),held_logits,fit,source,held)
        self.assertEqual(g1,g2)
        np.testing.assert_array_equal(c1,c2); np.testing.assert_array_equal(d1,d2)
        self.assertGreater(float(np.linalg.norm(pred1-pred2)),1e-6)
        # Mutating held rows in the OOF source array cannot affect either params or output.
        oof_mut=logits.copy(); oof_mut[held]=rng.normal(size=(len(held),27))*1e6
        pred3,g3,c3,d3=probe.route_root(abs_root,oof_mut,logits.copy(),fit,source,held)
        self.assertEqual(g1,g3); np.testing.assert_array_equal(c1,c3); np.testing.assert_array_equal(d1,d3)
        np.testing.assert_allclose(pred1,pred3,atol=0,rtol=0)

    def test_decompose_five_layers_conserve_variance(self):
        rng=np.random.default_rng(44); n=len(probe.KEYS)
        room_eff={r:rng.normal(size=3) for r in probe.ROOMS}; subj={s:rng.normal(size=3) for s in np.unique(probe.PERSON)}
        act={a:rng.normal(size=3) for a in probe.ACTIONS}; spot={(s,a):rng.normal(size=3)*.1 for s in np.unique(probe.PERSON) for a in probe.ACTIONS}
        x=np.empty((n,50,3))
        for i,(r,s,a) in enumerate(probe.KEYS):
            mean=room_eff[r]+subj[s]+act[a]+spot[(s,a)]
            x[i]=mean+rng.normal(size=(50,3))*.01
        result=probe.decompose(x); comps={k:np.asarray(v) for k,v in result['components'].items()}
        total=x-x.mean((0,1)); summed=sum(comps.values())
        np.testing.assert_allclose(summed,total,atol=1e-6,rtol=0)
        np.testing.assert_allclose(np.sum(np.asarray(list(result['variance_mm2'].values())),axis=0),np.mean(total**2,axis=(0,1)),atol=1e-6,rtol=0)


if __name__=='__main__': unittest.main(verbosity=2)


