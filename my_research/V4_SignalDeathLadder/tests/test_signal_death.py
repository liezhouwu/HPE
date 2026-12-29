from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import DATA, FRAMES, assert_allowed_path
import numpy as np
import pytest
from evaluation import grid_predict, outer_splits, scale
from physics import decompose,lag_corr
from raw_and_features import f7_windows,official_f3


def test_path_guard():
    for name in ('E04','S31','S40','env_lag4','old_csi_cache_v1'):
        with pytest.raises(RuntimeError): assert_allowed_path(DATA/name/'file.mat')
    assert assert_allowed_path(DATA/'E03/S30/A27/frame040.mat').name=='frame040.mat'


def test_lag_recovery():
    # +4 native-frame delay: CSI at tick 10*t sees GT[t-4].
    seq=np.random.default_rng(42).normal(size=297); csi_100hz=np.repeat(np.roll(seq,4),10)
    csi_bins=csi_100hz.reshape(297,10).mean(1)
    profile=lag_corr(csi_bins,seq,FRAMES)
    assert max(profile,key=profile.get)==-4 and profile[-4]>.999999


def test_mse_decomp_identity():
    x=np.random.default_rng(2).normal(size=(3,10,27,50,3))*1000
    for r,a in ((True,True),(False,True),(True,False),(False,False)):
        rows=decompose(x,r,a); assert max(d['identity_error_mm2'] for d in rows)<1e-6


def test_f7_parity():
    rng=np.random.default_rng(42); h=(rng.normal(size=(8,31,3,114))+1j*rng.normal(size=(8,31,3,114))).astype('complex64'); h[1,:,1]=0
    ref=official_f3().spatial(h)[2]
    actual=f7_windows(h)
    print(f"test_f7_parity max_abs_error={np.max(np.abs(actual-ref)):.12g}")
    np.testing.assert_allclose(actual,ref,rtol=0,atol=1e-5)


def test_anti_leak_scaler():
    rng=np.random.default_rng(42); x=rng.normal(size=(15,7)); y=rng.normal(size=(15,3)); fit=np.arange(8); te=np.arange(8,11)
    changed=x.copy(); changed[12:]*=1e5; result=scale(x,fit,te,pca=4)
    for a,b in zip(result,scale(changed,fit,te,pca=4)): np.testing.assert_array_equal(a,b)
    changed=x.copy(); changed[te]+=1000
    np.testing.assert_array_equal(result[0],scale(changed,fit,te,pca=4)[0]); yy=y.copy(); yy[te]=1e10
    for (i,p),(j,q) in zip(grid_predict(x,y,fit,te,'Ridge'),grid_predict(x,yy,fit,te,'Ridge')):
        assert i==j; np.testing.assert_array_equal(p,q)
    with pytest.raises(ValueError): scale(x,fit,np.arange(7,10))


def test_split_scope():
    p=np.repeat(np.arange(30),27); r=p//10; a=np.tile(np.arange(27),30); counts={}
    from evaluation import folds
    for name,fit,test,inner_group in outer_splits(r,p,a):
        counts[name]=counts.get(name,0)+1
        assert not set(fit)&set(test)
        if name.startswith('within_person'): assert len(set(p[np.r_[fit,test]]))==1 and not set(a[fit])&set(a[test])
        if name=='within_room_loso': assert len(set(r[np.r_[fit,test]]))==1 and not set(p[fit])&set(p[test])
        if name=='cross_room_loro': assert not set(r[fit])&set(r[test]) and not set(p[fit])&set(p[test])
        if name in ('within_room_loso','cross_room_loro'):
            np.testing.assert_array_equal(inner_group,p if name=='within_room_loso' else r)
            for itr,iva in folds(fit,inner_group,3,42):
                assert not set(p[itr])&set(p[iva]) and not set(test)&set(np.r_[itr,iva])
                if name=='cross_room_loro': assert len(set(r[itr]))==len(set(r[iva]))==1 and not set(r[itr])&set(r[iva])
    assert list(counts.values())==[150,90,30,3]


def test_clip_mean_and_frame_error_not_confused():
    from evaluation import values
    gt=np.zeros((2,50,17,3)); gt[:,::2,:,0]=10.; gt[:,1::2,:,0]=-10.
    x=values(np.zeros((2,3)),gt,np.zeros((17,3)),np.zeros((2,2)))
    np.testing.assert_array_equal(x[:,4],100.)
    np.testing.assert_array_equal(x[:,7:11],0.)


def test_nested_loro_two_source_rooms():
    from evaluation import choose
    rng=np.random.default_rng(42); rooms=np.repeat(range(3),10); x=rng.normal(size=(30,4)); y=x[:,:3]*30
    fit=np.flatnonzero(rooms!=2); q=np.flatnonzero(rooms==2)
    for name in ('Ridge','RBF'):
        pick,a=choose(x,y,fit,q,rooms,name,[42])
        poisoned=y.copy(); poisoned[q]=np.nan
        alt,b=choose(x,poisoned,fit,q,rooms,name,[42]); assert pick==alt and a.shape==(10,3)
        np.testing.assert_array_equal(a,b)


def test_db_features_no_second_log():
    from raw_and_features import feature_set
    db = np.broadcast_to(np.array([-6., 0., 6.], np.float32)[None, :, None], (2970, 3, 114))
    h = (10**(db/20)*np.exp(1j*np.array([.4, -.2, .8])[None, :, None])).astype(np.complex64)
    features, cross, _, _ = feature_set(db, h, 0, linear=10**(db/20), legacy_h=np.zeros_like(h))
    np.testing.assert_allclose(features['F1_power_3'], [-6., 0., 6.], atol=1e-6)
    np.testing.assert_allclose(features['F4_cov_raw'][-3:], 10**(np.array([-6., 0., 6.])/10), rtol=2e-5)
    np.testing.assert_allclose(cross[0,0,0], 10**(-6/20)*np.exp(.6j), atol=1e-6)



def test_db_decode_deagc_and_legacy():
    from raw_and_features import PACKETS,cleanup,feature_set
    raw=np.broadcast_to(np.array([-6., 0., 6.],np.float32)[:,None,None],(3,114,10)).copy()
    raw+=np.arange(10,dtype=np.float32)[None,None,:].clip(0,4)
    phase=np.broadcast_to(np.array([.4,-.2,.8],np.float32)[:,None,None],raw.shape)
    db,amp,h,legacy,bad_amp,bad_phase=cleanup(raw,phase)
    assert bad_amp==bad_phase==0 and db[0,0,0]==-6 and amp[0,0,0]>0
    np.testing.assert_allclose(amp[0,0,0],10**(-6/20),rtol=1e-6)
    np.testing.assert_allclose(h[0,0,0]*h[0,1,0].conj(),10**(-6/20)*np.exp(.6j),atol=1e-6)
    centered=db-db.mean((1,2),keepdims=True)
    np.testing.assert_allclose(10**(centered/20),amp/np.exp(np.log(amp).mean((1,2),keepdims=True)),atol=1e-6)
    prior=np.maximum(raw,0.)*np.exp(1j*phase)
    np.testing.assert_array_equal(legacy,prior.transpose(2,0,1))
    repeat=lambda x:np.tile(x,(297,1,1))
    out=feature_set(repeat(db),repeat(h),0,linear=repeat(amp),legacy_h=repeat(legacy))[0]
    np.testing.assert_allclose(out['F2_amp_raw'][:342],repeat(db).mean(0).ravel(),atol=1e-5)
    np.testing.assert_allclose(out['F3_amp_deagc'][:342],centered.mean(0).ravel(),atol=1e-6)
    np.testing.assert_allclose(out['F5_cov_ratio'][0],np.cos(.6),atol=1e-4)
    np.testing.assert_allclose(out['F7_F3_locked'],official_f3().spatial(repeat(legacy)[PACKETS])[2].mean(0),atol=1e-5,rtol=0)
    assert all(np.isfinite(v).all() for v in out.values())


def test_rung0_never_reads_query_targets_for_fit():
    from physics import RUNG0_ALPHAS, fit_frame_probe
    rng=np.random.default_rng(42); x=rng.normal(size=(50,12)); gt=rng.normal(size=(50,17,3)); idx=rng.permutation(50)
    for tr,te,kwargs in [(np.arange(25),np.arange(25,50),{'blocked':True}), (idx[:40],idx[40:],{}), (idx[:40],idx[40:],{'shuffle_seed':42})]:
        out=fit_frame_probe(x,gt,tr,te,**kwargs); poisoned=gt.copy(); poisoned[te]=np.nan
        alt=fit_frame_probe(x,poisoned,tr,te,**kwargs)
        assert out[-1]==alt[-1] and out[-1] in RUNG0_ALPHAS and max(RUNG0_ALPHAS)==1e6
        for a,b in zip(out[:2],alt[:2]): np.testing.assert_array_equal(a,b)


def test_room_controls_are_train_only():
    from positive_control import room_baselines
    gt=np.broadcast_to(np.array([10.,90.,30.,100.,0.,0.,0.])[:,None,None,None],(7,50,17,3)).copy()
    room=np.array([0,0,1,1,0,0,2]); action=np.array([0,0,1,1,0,1,0]); tr=np.arange(4); te=np.arange(4,7)
    gt[te]=np.nan; ref=np.full((17,3),-1.)
    out=room_baselines(gt,room,action,tr,te,ref)
    for p in out.values(): np.testing.assert_allclose(p[:,0,0,0],[50.,50.,-1.])


def test_f7_linear_fixed_true_amplitude_parity():
    from raw_and_features import PACKETS,cleanup,feature_set
    rng=np.random.default_rng(42)
    power=np.exp(rng.normal(size=(297,3,114,10))).astype(np.float32)
    db=10*np.log10(power); phi=rng.uniform(-np.pi,np.pi,db.shape).astype(np.float32)
    phi[30,1,7,3]=np.nan; phi[100,0,2,1]=np.inf
    parts=[cleanup(d,p) for d,p in zip(db,phi)]
    raw,amp,h,legacy=[np.concatenate([z[j] for z in parts],axis=0) for j in range(4)]
    valid=np.isfinite(phi)
    true_h=np.where(valid,np.sqrt(power)*np.exp(1j*np.where(valid,phi,0)),0).transpose(0,3,1,2).reshape(2970,3,114)
    ref=official_f3().spatial(true_h[PACKETS])[2].mean(0)
    features=feature_set(raw,h,0,linear=amp,legacy_h=legacy)[0]
    fixed=features['F7_linear_fixed']
    print(f'test_f7_linear_fixed_true_amplitude_parity max_abs_error={np.max(np.abs(fixed-ref)):.12g}')
    np.testing.assert_allclose(fixed,ref,atol=1e-5,rtol=0)
    np.testing.assert_array_equal(features['F7_F3_locked'],f7_windows(legacy[PACKETS]).mean(0))
    assert np.max(np.abs(features['F7_F3_locked']-fixed))>1e-5


def test_amp_nonfinite_and_same_position_phase_audit():
    from raw_and_features import cleanup,neg_inf_phase_audit,nonfinite_count
    amp=np.full((3,114,10),12.,dtype=np.float32); phase=np.zeros_like(amp)
    amp[0,1,:4]=[-np.inf,-np.inf,-np.inf,np.inf]; amp[1,1,2]=np.nan
    amp[:,8,:]=-np.inf
    phase[0,1,:4]=[0.,.5,np.nan,np.inf]; phase[1,1,2]=-np.inf
    repaired,*_=cleanup(amp,phase)
    np.testing.assert_array_equal(nonfinite_count(amp),[1,33,1]); np.testing.assert_array_equal(nonfinite_count(phase),[1,1,1])
    counts,sample=neg_inf_phase_audit(amp,phase,repaired,11,64)
    np.testing.assert_array_equal(counts,[31,1,1,0,0])
    points={(s['antenna'],s['tone'],s['packet']):s for s in sample}
    assert points[0,1,1]['phase_rad']==.5 and points[0,1,1]['repaired_db']==12 and points[0,1,1]['replacement']=='tone_median'
    assert points[0,1,2]['phase_rad'] is None and points[0,8,1]['replacement']=='zero_db_fallback'


def test_rung0_static_mean_null_shuffle():
    from physics import fit_frame_probe,static_mean_pose,rung0
    from types import SimpleNamespace
    rng=np.random.default_rng(42); gt=rng.normal(size=(297,17,3)); tr=np.arange(40); te=np.arange(40,50)
    train=gt[FRAMES][tr]; expected=train[:,0].mean(0)+(train-train[:,:1]).mean(0)
    np.testing.assert_allclose(static_mean_pose(train),expected,atol=1e-12)
    model=lambda y: fit_frame_probe(np.ones((50,4)),y,tr,te,shuffle_seed=42)[0]
    poison=gt[FRAMES].copy(); poison[te]=np.nan
    np.testing.assert_allclose(model(poison),np.broadcast_to(expected,(len(te),17,3)),atol=1e-12)
    record=dict(key=('E01','S01','A01'),row=0,phase_coherence=[1.,1.,1.],lag=(np.ones((297,4)),rng.normal(size=(297,2)),gt))
    harness=SimpleNamespace(procrustes_recording=lambda a,b:np.zeros(len(a)))
    result=rung0([record],harness)
    assert {v['method'] for v in result['metrics'] if v['method'].endswith('/static_mean')}=={a+'/static_mean' for a in ('block50','random80','frame_shuffle')}
    assert abs(result['frame_shuffle_minus_static_mean'][0]['root_err_mm'])<1e-12


def test_standalone_acquisition_switches(monkeypatch):
    import raw_and_features as raw
    rows=np.arange(2); keys=[('E01','S01','A01'),('E01','S01','A02')]
    monkeypatch.setattr(raw,'validate_actions',lambda k:None)
    def physics(row,key,inspect,probe,amp_out,frames,is_train):
        assert amp_out is None and frames is None and not is_train
        return 'physics'
    def neural(key,amp_out,frames,is_train):
        assert len(frames)==(64 if is_train else 50)
        assert len(amp_out)==len(frames) and amp_out.dtype==np.float32
        return 'neural'
    monkeypatch.setattr(raw,'read_record',physics); monkeypatch.setattr(raw,'read_rung3_record',neural)
    assert raw.acquire(rows,keys,set(),set(),1)==(['physics','physics'],None)
    rec,packs=raw.acquire(rows,keys,set(),set(),1,(rows[:1],rows[1:]),physics=False)
    assert rec==['neural','neural'] and len(packs)==2


def test_stage_cli_defaults_and_bench_scope():
    from run_signal_death_ladder import parse_args,output_dir
    a=parse_args(['--mode','full']); assert (a.stage,a.rung3_arms,a.rung3_bench_one_epoch)==('all','both',False)
    a=parse_args(['--mode','full','--stage','step0_to_2']); assert output_dir(a.mode,a.stage,a.rung3_arms,False).name=='step0_to_2'
    a=parse_args(['--mode','full','--stage','rung3','--rung3-bench-one-epoch']); assert a.rung3_arms=='normal_only'
    assert output_dir(a.mode,a.stage,a.rung3_arms,True).name=='bench_one_epoch'
    with pytest.raises(SystemExit): parse_args(['--mode','smoke','--stage','rung3','--rung3-bench-one-epoch'])


@pytest.mark.parametrize('stage',['all','step0_to_2','rung3'])
def test_stage_dispatch_and_manifest_without_dataset(monkeypatch,stage):
    import run_signal_death_ladder as runner
    import raw_and_features as raw
    import positive_control as pc
    do_physics=stage!='rung3'; do_rung3=stage!='step0_to_2'
    n=81; files=n*297 if do_physics else 65*64+16*50
    manifest=dict(mat_unique=files,mat_open_events=files,mat_recordings=n,gt_recordings=n,zero_violations=True)
    saved={}
    class Audit:
        def manifest(self): return manifest
    def acquire(rows,keys,probes,inspections,workers,split,*,physics):
        assert physics==do_physics and (split is not None)==do_rung3
        return [{'gt':np.empty((50,17,3))} for _ in rows],(np.zeros(4),np.zeros(4)) if do_rung3 else None
    def physics(*args):
        assert do_physics
        return dict(step0=dict(variance=[],within_person_clip_drift_sd_xyz_mm={},action_y_top10={},segment_boundary={},inspected=[],
                               nonfinite_by_kind=dict(CSIamp={},CSIphase={},amp_neg_inf_paired_phase={})),
                    rung0=dict(metrics=[],lag_curve=[],frame_shuffle_minus_static_mean=[]),ladder=[],classification=[],collision=[],f7_linear_minus_locked=[]),[]
    def rung3(*args,**kw):
        assert do_rung3
        z=dict(pred_mean_mm=0.,gt_mean_mm=0.,pred_rmse_mm=0.,zero_rmse_mm=0.)
        return dict(metrics=[],arms=kw['arms'],bench_one_epoch=kw['bench_one_epoch'],epochs=2,batches_per_epoch=3,
                    timing={'MetaFi++':dict(epoch_log=[],z_diagnostic=z)})
    monkeypatch.setattr(runner,'Audit',Audit); monkeypatch.setattr(runner.sys,'addaudithook',lambda a:None)
    monkeypatch.setattr(runner,'module',lambda *args:None)
    monkeypatch.setattr(runner,'save',lambda path,obj:saved.update({path.name:obj}))
    monkeypatch.setattr(runner,'write',lambda path,obj:saved.update({path.name:obj}))
    monkeypatch.setattr(runner,'table',lambda path,obj:saved.update({path.name:obj}))
    monkeypatch.setattr(type(runner.OUT),'mkdir',lambda *args,**kw:None)
    monkeypatch.setattr(runner,'physics_stage',physics); monkeypatch.setattr(raw,'acquire',acquire); monkeypatch.setattr(pc,'run',rung3)
    runner.work('smoke','cpu',1,stage)
    report=saved['report.md']; summary=saved['metrics_summary.json']
    assert ('## Step 0' in report)==do_physics and ('## Rung 3' in report)==do_rung3
    assert (summary['amp_pack_bytes']>0)==do_rung3 and summary['expected_mat_opens']==files
    assert saved['opened_files_manifest.json']==manifest



def test_physics_stage_synthetic_report_tables(monkeypatch):
    import run_signal_death_ladder as runner
    from config import GEMINI,KEYS,module
    from raw_and_features import NAMES
    rng=np.random.default_rng(42); keys=KEYS[:81]; rooms,people,_=keys.T; gt=rng.normal(size=(81,50,17,3))
    rec=[]
    for i,k in enumerate(keys):
        rec.append(dict(key=k,row=i,features={f:rng.normal(size=3 if f=="F1_power_3" else 4) for f in NAMES},raw_fields={},ends=gt[i,[0,-1]],native_speed=1.,
                        phase=np.ones(3),phase_coherence=np.ones(3),cross_magnitude=np.ones(3),nonfinite=np.zeros((2,3),np.int64),
                        neg_inf_phase_counts=np.zeros(5,np.int64),neg_inf_samples=[]))
    rec[0]['lag']=rng.normal(size=(297,4)),rng.normal(size=(297,2)),rng.normal(size=(297,17,3))
    harness=module('death_ladder_test_harness',GEMINI/'UnifiedDualHeadRouter/eval_harness.py')
    saved={}
    monkeypatch.setattr(runner,'table',lambda path,rows:saved.update({path.name:rows}))
    monkeypatch.setattr(runner,'figures',lambda *args:None)
    summary,rows=runner.physics_stage(rec,gt,rooms,people,np.arange(81)%27,harness,runner.OUT,True,lambda s:None)
    assert all('F7_linear_fixed' in {r['feature'] for r in rows if r['rung']==n} for n in (1,2))
    assert {'F7_linear_fixed','F7_F3_locked'}<={r['feature'] for r in saved['collision_curve.csv']}
    assert all(np.isfinite(r['delta_root_err_mm']) for r in saved['f7_linear_minus_locked.csv'])
    assert summary['step0']['nonfinite_by_kind']['CSIamp']==dict(nan=0,neg_inf=0,pos_inf=0)

