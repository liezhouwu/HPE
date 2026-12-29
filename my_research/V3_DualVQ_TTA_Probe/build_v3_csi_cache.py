"""Build only the V3 source CSI cache, straight from raw MAT and GT."""
from concurrent.futures import ThreadPoolExecutor
import sys
import time

from scipy.io import loadmat
import numpy as np

from protocol import (ACTION_ID,CACHE,FRAMES,KEYS,ROOM_ID,SUBJ_ID,VERSION,atomic,bounded,safe,source_clip,validate)

K = np.linspace(-1.,1.,114)
K2 = K@K


def clean_phase(phase):
    phi = np.unwrap(phase,axis=-1)
    center = phi-phi.mean(-1,keepdims=True)
    return center-(np.sum(center*K,axis=-1,keepdims=True)/K2)*K


def packet_features(a,p):
    if a.shape!=(3,114,10) or p.shape!=a.shape: raise ValueError('Unexpected raw CSI dimensions')
    valid=np.isfinite(a)
    a=np.where(valid,a,0.)
    am=a.sum(-1)/np.maximum(valid.sum(-1),1)
    p=p.transpose(0,2,1)
    good=np.isfinite(p).all(-1,keepdims=True)
    z=(np.exp(1j*clean_phase(np.where(good,p,0.)))*good).sum(1)/np.maximum(good.sum(1),1)
    return am,z,float(np.square(a).sum()),int(valid.sum()),int(valid.size-valid.sum()),int(good.size-good.sum())


def clip(key):
    folder=source_clip(key)
    y=np.load(safe(folder/'ground_truth.npy'),allow_pickle=False)
    if y.shape!=(297,17,3) or not np.isfinite(y).all(): raise ValueError(f'Invalid pose: {folder}')
    data=np.empty((50,9,114),np.float32); energy=0.; count=bad_amp=bad_phase=0
    for j,t in enumerate(FRAMES):
        path=safe(folder/'wifi-csi'/f'frame{t+1:03d}.mat')
        d=loadmat(path,variable_names=('CSIamp','CSIphase'))
        a,z,e,n,b,c=packet_features(d['CSIamp'],d['CSIphase'])
        energy+=e; count+=n; bad_amp+=b; bad_phase+=c
        data[j,:3]=a; data[j,3::2]=z.real; data[j,4::2]=z.imag
    if count==0 or energy<=0.: raise ValueError(f'No positive clip RMS: {folder}')
    data[:,:3]/=np.sqrt(energy/count)
    return data.astype(np.float16),(y[FRAMES]*1000.).astype(np.float32),(bad_amp,bad_phase)


def run():
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows=list(ex.map(clip,KEYS[:10]))
        pilot=time.monotonic()-start
        estimate=81*pilot
        print(f'Pilot: 10 clips {pilot:.3f}s, extrapolated {estimate:.2f}s for 810 clips (noise-sensitive short pilot)',flush=True)
        # Validate using the requested initial pilot; small startup overhead may inflate its extrapolation.
        for i,row in enumerate(ex.map(clip,KEYS[10:]),11):
            rows.append(row)
            if i%135==0: print(f'Build: {i}/810 clips, {time.monotonic()-start:.2f}s',flush=True)
    x,y,bad=zip(*rows)
    payload=dict(csi=np.stack(x),gt_xyz=np.stack(y),keys=KEYS,version=VERSION,target_frames=FRAMES,
                 room_ids=ROOM_ID,subject_ids=SUBJ_ID,action_ids=ACTION_ID,invalid_counts=np.sum(bad,axis=0),pilot_seconds=pilot,estimate_seconds=estimate)
    validate(payload)
    atomic(CACHE,lambda h:np.savez(h,**payload))
    with np.load(safe(CACHE),allow_pickle=False) as z: validate(z)
    print(f'{CACHE}: {CACHE.stat().st_size/1e6:.2f} MB; {time.monotonic()-start:.2f}s; masked amp cells / phase packets {payload["invalid_counts"].tolist()}',flush=True)


if __name__=='__main__':
    if not sys.argv[1:]: raise SystemExit(bounded('build_v3_csi_cache.py',['--worker']))
    if sys.argv[1:]!=['--worker']: raise SystemExit('Unsupported arguments')
    run()
