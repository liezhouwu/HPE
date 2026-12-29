"""MAT-only recording acquisition, no historical cached features."""
from concurrent.futures import ThreadPoolExecutor
import sys
from time import perf_counter
from config import ACTIONS, DATA, FRAMES, KEYSET, LAGS, PROBE, module, safe
import numpy as np
from scipy.io import loadmat
from scipy import fft

PAIRS=((0,1),(0,2),(1,2)); BANDS=(0.,.9,2.5,6.,15.)
NAMES=('F0_clip_idx','F1_power_3','F2_amp_raw','F3_amp_deagc','F4_cov_raw','F5_cov_ratio','F6_dyn_psd_wide','F7_F3_locked','F8_concat_all','F7_linear_fixed')
PACKETS=FRAMES[:,None]*10+5+np.arange(-15,16)
NONFINITE_KINDS=('nan','neg_inf','pos_inf')
NEG_INF_PHASE_KINDS=('zero','finite_nonzero',*NONFINITE_KINDS)
TRAIN_FRAMES=(lambda e:(e[:-1]+e[1:])//2)(np.linspace(0,297,65,dtype=int))


def opener(path):
    # Resolve the recording folder once; reject redirection again at each file.
    return safe(path).open('rb')


def official_f3():
    sys.path.append(str(safe(PROBE)))
    return module('death_ladder_probe_f',PROBE/'spatial.py')


def f7_windows(h):
    """Independent minimal replica of Probe F spatial()[2]."""
    amp=np.abs(h)
    norm=np.sqrt(np.square(amp).sum((-1,-2),keepdims=True))
    divide=lambda x,d: np.divide(x,d,out=np.zeros_like(x),where=d>0)
    h=divide(h,norm); power=np.square(np.abs(h)); w=np.hanning(114)
    cross=np.stack([h[:,:,a]*h[:,:,b].conj() for a,b in PAIRS],axis=2)
    cir=np.square(np.abs(fft.ifft(cross*w,axis=-1))).mean(axis=1)
    cir=divide(cir,cir.sum(-1,keepdims=True))
    ac=np.abs(fft.ifft((power-power.mean(-1,keepdims=True))*w,axis=-1)).mean(axis=1)
    ac=divide(ac,ac.sum(-1,keepdims=True))
    return np.column_stack((np.log1p(np.concatenate((cir[...,:16],cir[...,-16:]),axis=-1)).reshape(len(h),96),
                            ac[...,:24].reshape(len(h),72)))


def repair_amp(amp):
    amp=np.asarray(amp,dtype=np.float32).copy()
    if amp.shape!=(3,114,10): raise ValueError('Expected [3 antennas,114 tones,10 packets]')
    finite=np.isfinite(amp)
    for sub in np.flatnonzero(~finite.all((0,2))):
        v,g=amp[:,sub,:],finite[:,sub,:]; v[~g]=np.median(v[g]) if g.any() else 0.
    return amp,int((~finite).sum())


def cleanup(amp,phase):
    """Repair signed stored dB and build physical and legacy complex CSI."""
    amp,invalid_amp=repair_amp(amp); phase=np.asarray(phase,dtype=np.float32)
    if phase.shape!=amp.shape: raise ValueError('Expected [3 antennas,114 tones,10 packets]')
    valid=np.isfinite(phase)
    phasor=np.where(valid,np.exp(1j*np.where(valid,phase,0.)),0.)
    linear=np.power(10.,amp/20.)
    physical=linear*phasor
    legacy=np.maximum(amp,0.)*phasor
    return tuple(x.transpose(2,0,1) for x in (amp,linear,physical,legacy))+(invalid_amp,int((~valid).sum()))


def nonfinite_count(x):
    return np.array([np.count_nonzero(f(x)) for f in (np.isnan,np.isneginf,np.isposinf)],np.int64)


def neg_inf_phase_audit(raw_db,raw_phase,repaired_db,frame,sample_limit):
    """Check paired raw phase and record what the existing repair wrote."""
    idx=np.nonzero(np.isneginf(raw_db)); p=raw_phase[idx]
    zero=np.count_nonzero(p==0)
    counts=np.r_[zero,np.count_nonzero(np.isfinite(p))-zero,nonfinite_count(p)]
    samples=[]
    for ant,tone,pkt in zip(*(v[:sample_limit] for v in idx)):
        phase=float(raw_phase[ant,tone,pkt]); finite=np.isfinite(phase)
        label=('zero' if phase==0 else 'finite_nonzero') if finite else ('nan' if np.isnan(phase) else ('neg_inf' if phase<0 else 'pos_inf'))
        samples.append(dict(mat_frame=frame,antenna=int(ant),tone=int(tone),packet=int(pkt),phase_kind=label,
                            phase_rad=phase if finite else None,repaired_db=float(repaired_db[pkt,ant,tone]),
                            replacement='tone_median' if np.isfinite(raw_db[:,tone,:]).any() else 'zero_db_fallback'))
    return counts,samples


def psd(x):
    n=len(x); w=np.hanning(n).astype(np.float32)
    z=fft.rfft((x-x.mean(0))*w[:,None,None],axis=0,workers=1)
    p=np.square(np.abs(z))/(100*np.square(w).sum()); p[1:-1]*=2
    f=fft.rfftfreq(n,.01)
    return np.stack([p[(f>=a)&(f<b)].sum(0)*(100./n) for a,b in zip(BANDS[:-1],BANDS[1:])])


def feature_set(db,h,action,*,linear,legacy_h):
    cross=np.stack([h[:,i]*h[:,j].conj() for i,j in PAIRS],axis=1)
    mag=np.abs(cross); unit=np.divide(cross,mag,out=np.zeros_like(cross),where=mag>0)
    def mom(x):
        q=np.quantile(x,[.25,.75],axis=0); return np.r_[x.mean(0).ravel(),x.std(0).ravel(),(q[1]-q[0]).ravel()]
    f1=db.mean((0,2),dtype=np.float64); f2=mom(db); f3=mom(db-db.mean((1,2),keepdims=True))
    cov=cross.mean(0); f4=np.r_[cov.real.ravel(),cov.imag.ravel(),np.square(linear).mean((0,2),dtype=np.float64)]
    phase=unit.mean(0); f5=np.r_[phase.real.ravel(),phase.imag.ravel()]
    f6=np.log1p(np.concatenate([psd(x).mean(-1).ravel() for x in (linear,unit.real,unit.imag)]))
    f7=f7_windows(legacy_h[PACKETS]).mean(0); f8=np.r_[f2,f4,f6,f7]
    f7_linear=f7_windows(h[PACKETS]).mean(0)
    features=dict(zip(NAMES,(np.array([action],float),f1,f2,f3,f4,f5,f6,f7,f8,f7_linear)))
    return features,cross,phase,mag


def describe(raw):
    out={}
    for k,v in raw.items():
        if k.startswith('__'): continue
        x=np.asarray(v); item=dict(shape=list(x.shape),dtype=str(x.dtype))
        if x.dtype.kind in 'biufc':
            finite=np.isfinite(x); y=np.abs(x[finite]) if x.dtype.kind=='c' else x[finite]
            item.update(nan=int(np.isnan(x).sum()),inf=int(np.isinf(x).sum()),minimum=float(np.min(y)) if y.size else None,
                        maximum=float(np.max(y)) if y.size else None,range_is_magnitude=x.dtype.kind=='c')
        out[k]=item
    return out


def validate_actions(keys):
    for r,s in sorted({tuple(k[:2]) for k in keys}):
        files=[x.name for x in safe(DATA/r/s).iterdir() if x.is_dir()]
        observed=sorted(x for x in files if x.casefold().startswith('a'))
        if observed!=list(ACTIONS): raise ValueError(f'{r}/{s}: noncanonical actions: {observed}')


def recording_inputs(key):
    key=tuple(key)
    if key not in KEYSET: raise RuntimeError(key)
    root=safe(DATA.joinpath(*key)); folder=safe(root/'wifi-csi')
    with opener(root/'ground_truth.npy') as f: gt=np.load(f,allow_pickle=False).astype(np.float64)*1000.
    if gt.shape!=(297,17,3) or not np.isfinite(gt).all(): raise ValueError(f'Invalid GT {key}')
    return key,folder,gt


def normalize_pack(amp_out):
    np.maximum(amp_out,0.,out=amp_out)
    low=amp_out.min((1,2,3),keepdims=True); amp_out-=low
    span=amp_out.max((1,2,3),keepdims=True); np.divide(amp_out,span,out=amp_out,where=span>0)


def read_rung3_record(key,amp_out,amp_frames,is_train):
    key,folder,gt=recording_inputs(key)
    for pos,t in enumerate(amp_frames):
        with opener(folder/f'frame{t+1:03d}.mat') as f: raw=loadmat(f,variable_names=('CSIamp',))
        amp_out[pos],_=repair_amp(raw['CSIamp'])
    normalize_pack(amp_out)
    return dict(key=key,gt=gt[FRAMES],train_gt=(gt[amp_frames]/1000.).astype(np.float32) if is_train else None)


def read_record(row,key,inspect,lag_probe,amp_out=None,amp_frames=None,is_train=False):
    key,folder,gt=recording_inputs(key)
    a=np.empty((297,10,3,114),np.float32); linear=np.empty_like(a)
    h=np.empty_like(a,dtype=np.complex64); legacy=np.empty_like(h); meta={}
    nonfinite=np.zeros((2,3),np.int64); neg_phase=np.zeros(len(NEG_INF_PHASE_KINDS),np.int64); neg_samples=[]
    for t in range(297):
        with opener(folder/f'frame{t+1:03d}.mat') as f:
            raw=loadmat(f,variable_names=None if inspect and t==FRAMES[0] else ('CSIamp','CSIphase'))
        if inspect and t==FRAMES[0]:
            meta=describe(raw)
            db=np.asarray(raw['CSIamp'],dtype=np.float64); db=db[np.isfinite(db)]
            power=np.power(10.,db/10.); residue=np.abs(power-np.rint(power)); on_integer=(residue<=1e-6)&(power>=.5)
            meta['CSIamp']['db_integer_power_evidence']=dict(n=len(db),n_near_positive_integer=int(on_integer.sum()),
                max_residue=float(residue.max()) if len(db) else None,negative_db_count=int((db<0).sum()),
                exact_db_power2=int((db==10*np.log10(2)).sum()),exact_db_power49=int((db==10*np.log10(49)).sum()))
        db,phi=raw['CSIamp'],raw['CSIphase']
        a[t],linear[t],h[t],legacy[t],na,np_=cleanup(db,phi)
        if na:
            counts=nonfinite_count(db); nonfinite[0]+=counts
            if counts[1]:
                phase_counts,samples=neg_inf_phase_audit(db,phi,a[t],t+1,8-len(neg_samples))
                neg_phase+=phase_counts; neg_samples.extend(samples)
        if np_: nonfinite[1]+=nonfinite_count(phi)
    flat=lambda x:x.reshape(-1,3,114)
    f,c,phase,mag=feature_set(flat(a),flat(h),int(key[2][1:])-1,linear=flat(linear),legacy_h=flat(legacy))
    # Keep the historical MetaFi++ stored-CSIamp preprocessing, separate from physics.
    if amp_out is not None:
        amp_out[:]=a[amp_frames].transpose(0,2,3,1)
        normalize_pack(amp_out)
    z={k:np.asarray(v,dtype=np.float64) for k,v in f.items()}
    if not all(np.isfinite(v).all() for v in z.values()): raise ValueError(f'Non-finite features {key}')
    result=dict(row=row,key=key,gt=gt[FRAMES],ends=gt[[0,-1]],native_speed=float(np.linalg.norm(np.diff(gt[:,0],axis=0),axis=-1).mean()),
                raw_fields=meta,nonfinite=nonfinite,neg_inf_phase_counts=neg_phase,neg_inf_samples=neg_samples,
                features=z,phase=phase.mean(-1),phase_coherence=np.abs(phase).mean(-1),
                cross_magnitude=mag.mean((0,2)),train_gt=(gt[amp_frames]/1000.).astype(np.float32) if is_train else None)
    if lag_probe:
        val=c.reshape(297,10,3,114)
        avg=np.column_stack([x.mean(1).reshape(297,-1) for x in (linear,val.real,val.imag)])
        # RMS packet-to-packet change in physical units; pair phase stays complex
        # rather than differencing wrapped angles. Summarize CSI at native 10 Hz.
        ac=np.diff(linear.reshape(-1,3,114),axis=0,prepend=linear[0,:1]).reshape(a.shape)
        cc=np.diff(c,axis=0,prepend=c[:1]).reshape(val.shape)
        energy=np.column_stack([np.sqrt(np.square(np.abs(x)).mean((1,2,3))) for x in (ac,cc)])
        result['lag']=(avg,energy,gt)
    return result


def acquire(rows,keys,probes,inspections,workers,split=None,*,physics=True):
    validate_actions(keys); started=perf_counter(); packs=None; loc={}
    if split is not None:
        packs=tuple(np.empty((len(idx),len(frames),3,114,10),np.float32) for idx,frames in zip(split,(TRAIN_FRAMES,FRAMES)))
        # Threads fill disjoint positions in the only resident input packs.
        loc={int(i):(m,j) for m,ids in enumerate(split) for j,i in enumerate(ids)}
    elif not physics:
        raise ValueError('At least one acquisition path must be enabled')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        out=[]
        def run(i):
            r=int(rows[i]); amp_out=frames=None; is_train=False
            if packs is not None:
                m,j=loc[i]; amp_out=packs[m][j]; is_train=m==0
                frames=TRAIN_FRAMES if is_train else FRAMES
            if not physics: return read_rung3_record(keys[i],amp_out,frames,is_train)
            return read_record(r,keys[i],r in inspections,r in probes,amp_out,frames,is_train)
        for i,record in enumerate(pool.map(run,range(len(rows))),1):
            out.append(record)
            if i%9==0 or i==len(rows): print(f'Raw recordings {i}/{len(rows)} ({perf_counter()-started:.1f}s)',flush=True)
    return out,packs
