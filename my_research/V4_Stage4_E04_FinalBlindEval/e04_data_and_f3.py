"""Read-only historical replay and original Probe F packet/feature functions."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import sys
from time import perf_counter

from config import (ARCHIVE, DATA_ROOT, FRAMES, GEMINI, KEYS, LOCK_SHA, METRICS, OUT, PERSONS, PROBE,
                    RAW_TARGET, SOURCE_EB, STEP21, STEP22, atomic, frozen, module, safe)
import numpy as np


def source_eb_values():
    history=module('s4_source_recon',GEMINI/'FewShotRoomAnchorCalib/run_room_anchor_calib.py')
    np.testing.assert_array_equal(history.KEYS,KEYS[:810]); np.testing.assert_array_equal(history.FRAMES,FRAMES)
    gt,pred,_,_=history.reconstruction()
    g=np.asarray(gt[:,:,0,:],dtype=np.float32).reshape(3,10,27,50,3)
    p=np.asarray(pred['ours_v2'][:,:,0,:],dtype=np.float32).reshape(g.shape)
    means=g.mean(axis=(2,3),dtype=np.float64)
    centered=means-means.mean(axis=1,keepdims=True)
    v=np.sum(centered**2,axis=(0,1))/27
    prior=(g.astype(np.float64)-p).mean(axis=(0,1,2,3))
    if not np.isfinite(np.r_[prior,v]).all() or not (v>0).all():
        raise ValueError('Invalid source EB prior or variance')
    return dict(preregistered_sha256=LOCK_SHA,source_rooms=['E01','E02','E03'],subjects=30,clips=810,df=27,
                prior_mm=prior.tolist(),variance_mm2=v.tolist())


def source_eb():
    frozen()
    obj=json.loads(safe(SOURCE_EB).read_text(encoding='utf8'))
    expected=source_eb_values()
    for k in ('preregistered_sha256','source_rooms','subjects','clips','df'):
        if obj.get(k)!=expected[k]:
            raise ValueError(f'Invalid frozen EB metadata: {k}')
    for k in ('prior_mm','variance_mm2'):
        np.testing.assert_allclose(obj[k],expected[k],rtol=0,atol=1e-8,err_msg=f'Source EB freeze mismatch: {k}')
    return obj


def historical(guard):
    if not guard.released:
        raise PermissionError('Target replay is locked')
    # Reuse Step 22's loader, which verifies the Step 21 source freeze, keys,
    # frames, seed membership and archive metadata before returning tensors.
    prev=module('s4_step22_readonly',STEP22/'run_e04_anchor_calib.py')
    safe(ARCHIVE)
    gt,pred,archive=prev.read_e04()
    history=module('s4_eval_harness',GEMINI/'FewShotRoomAnchorCalib/run_room_anchor_calib.py')
    harness=history.history_eval()
    refs={'ours_v2':[353.179,326.645,114.709,97.514],'const_sentinel':[357.575,329.616,117.966,101.548]}
    flat={}; replay={}
    for name,x in pred.items():
        m=harness.metric_arrays(x,gt)
        values=np.column_stack([*[m[k] for k in METRICS],m['root_mse_xyz_mm2']]).reshape(10,27,7).mean(axis=1)
        actual=values.mean(axis=0); actual=np.r_[actual[:4],np.sqrt(actual[4:])]
        saved=archive['scores'][name]['overall']
        ref=np.r_[[saved[k] for k in METRICS],saved['root_rmse_xyz_mm']]
        error=max(np.max(np.abs(actual-ref)),np.max(np.abs(actual[:4]-refs[name])))
        if not error<.001:
            raise ValueError(f'{name} historical replay mismatch: actual={actual}, archive={ref}, max={error}')
        flat[name]=values
        replay[name]=dict(observed_mm=actual.tolist(),archive_mm=ref.tolist(),max_delta_mm=float(error))
        print(f'{name} replay PASS: {actual[:4].round(6)} (max Δ={error:.6f} mm)',flush=True)
    return gt.reshape(10,27,50,17,3),{k:v.reshape(10,27,50,17,3) for k,v in pred.items()},flat,replay


def extractor():
    sys.path.insert(0,str(safe(PROBE)))
    try:
        m=module('s4_probe_f_spatial',PROBE/'spatial.py')
    finally:
        sys.path.pop(0)
    cfg=frozen()['f3']
    if m.VERSION!=cfg['version'] or m.DIMS[2]!=cfg['raw_dim'] or m.DATA_ROOT!=DATA_ROOT:
        raise ValueError('F3 extractor mismatches preregistration')
    np.testing.assert_array_equal(m.FRAMES,FRAMES)
    # Bind only the private imported instance; never invoke the historical
    # acquire() writer. Exactly the same read_recording()/spatial() functions.
    m.ALLOWED=RAW_TARGET
    m.safe_input=safe
    return m


def load_f3(guard,gt,workers):
    if not guard.released:
        raise PermissionError('Target features are locked')
    started=perf_counter(); m=extractor()
    path=OUT/'cache'/'f3_E04.npz'
    src_sha=sha256(safe(PROBE/'spatial.py').read_bytes()).hexdigest()
    g=gt.reshape(270,50,17,3).astype(np.float32)
    def array_check(a):
        if a.shape!=(270,50,168) or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError('Invalid E04 F3 array')
        return a
    if path.exists():
        with np.load(safe(path),allow_pickle=False) as z:
            for k,v in dict(keys=KEYS[810:],frames=FRAMES,version=m.VERSION,extractor_sha256=src_sha,
                            preregistered_sha256=LOCK_SHA,gt_xyz=g).items():
                np.testing.assert_array_equal(z[k],v)
            return array_check(z['F3']),dict(cache_hit=True,seconds=perf_counter()-started)
    def one(i):
        key=KEYS[810+i]
        a=m.read_recording(key)[2].astype(np.float32)
        if a.shape!=(50,168) or not np.isfinite(a).all():
            raise ValueError(f'Invalid F3 for {key}')
        return a
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows=[]
        for i,a in enumerate(pool.map(one,range(270)),1):
            rows.append(a)
            if i%30==0: print(f'Raw F3 extracted: {i}/270 ({perf_counter()-started:.1f}s)',flush=True)
    f3=array_check(np.stack(rows))
    atomic(path,lambda f:np.savez(f,keys=KEYS[810:],frames=FRAMES,version=m.VERSION,extractor_sha256=src_sha,
                                  preregistered_sha256=LOCK_SHA,gt_xyz=g,F3=f3))
    return f3,dict(cache_hit=False,seconds=perf_counter()-started)
