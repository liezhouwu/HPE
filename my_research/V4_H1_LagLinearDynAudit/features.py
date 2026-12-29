"""Scoped MAT reader and fixed-window spectral operators."""
import ast
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from scipy import fft,stats
from scipy.io import loadmat
from config import DATA,FRAMES,GEMINI,KEYSET,LAGS,safe

PACKETS=2970
FIT=np.flatnonzero(FRAMES<=140); QUERY=np.flatnonzero(FRAMES>=156)
PAIRS=((0,1),(1,2),(0,2))
NATIVE_START=np.linspace(0,PACKETS-128,50).round().astype(int)
ARMS={'B0':(False,None),'B0_tf':(False,0),'B1':(False,-4),'B2':(True,0),'B3':(True,-4)}


def windows(lag,n):
    c=10*(FRAMES-lag)+5
    idx=c[:,None]-n//2+np.arange(n)
    if idx.min()<0 or idx.max()>=PACKETS: raise ValueError((lag,n,'out of range'))
    return idx


def check_overlap():
    assert len(FIT)==24 and len(QUERY)==23 and FRAMES[QUERY[0]]-FRAMES[FIT[-1]]==22
    for n in (31,64):
        for lag in LAGS:
            idx=windows(lag,n)
            assert np.intersect1d(idx[FIT],idx[QUERY]).size==0
    # Even across different lag candidates, train and query raw windows stay disjoint.
    union=np.stack([windows(l,31) for l in LAGS]); assert not np.intersect1d(union[:,FIT],union[:,QUERY]).size
    assert (windows(-4,128).min(),windows(-4,128).max()+1)==(81,2959)


def decode(amp,phase,linear):
    dtype=np.float64 if linear else np.float32
    db=np.array(amp,dtype=dtype,copy=True); ph=np.asarray(phase,dtype=dtype)
    if db.shape!=ph.shape or db.shape[:2]!=(3,114) or db.ndim!=3: raise ValueError('Bad CSI shape')
    bad=~np.isfinite(db); zeros=np.isneginf(db) if linear else np.zeros_like(db,dtype=bool)
    for f in np.flatnonzero((bad & ~zeros).any((0,2))):
        raw=db[:,f,:]; good=~bad[:,f,:]; raw[(bad & ~zeros)[:,f,:]]=np.median(raw[good]) if good.any() else (-np.inf if linear else 0.)
    A=np.power(10.,db/20.) if linear else np.maximum(db,0.)
    valid=np.isfinite(ph); H=np.where(valid,A*np.exp(1j*np.where(valid,ph,0.)),0.)
    C=np.stack([H[i]*H[j].conj() for i,j in PAIRS])
    if not (np.isfinite(A).all() and np.isfinite(H).all() and np.isfinite(C).all()): raise ValueError('Nonfinite CSI after decode')
    return A,H,C


@lru_cache(None)
def spectral_constants(n,bands):
    w=np.hanning(n); k=np.arange(1,n//2+1); edges=[0]
    for i,e in enumerate(np.geomspace(1,len(k)+1,bands+1)[1:],1):
        edges.append(int(np.clip(round(e)-1,edges[-1]+1,len(k)-(bands-i))))
    return w,k,np.asarray(edges[:-1]),n*np.dot(w,w)


def fold_power(x):
    n=x.shape[-1]; w,k,_,d=spectral_constants(n,1)
    x=np.asarray(x,dtype=np.complex128)
    z=fft.fft((x-x.mean(-1,keepdims=True))*w,axis=-1,workers=1)
    p=(np.abs(z[...,k])**2+np.abs(z[...,-k])**2)/d
    if n%2==0: p[...,-1]*=.5
    return p


def spectra(signals,idx,bands=24):
    """Output [5, bands, windows]; no conversion before moments/log1p."""
    n=idx.shape[-1]; edge=spectral_constants(n,bands)[2]; rows=[]
    for x,spread in ((signals[1],True),(signals[2],True),(signals[0],False)):
        x=x.reshape(-1,x.shape[-1]); avg=[]; sd=[]
        for ii in np.array_split(idx,max(1,(len(idx)+7)//8)):
            power=np.add.reduceat(fold_power(x[:,ii]),edge,axis=-1)
            avg.append(np.log1p(power.mean(0)))
            if spread: sd.append(np.log1p(power.std(0)))
        rows.append(np.concatenate(avg).T)
        if spread: rows.append(np.concatenate(sd).T)
    out=np.asarray(rows,dtype=np.float32)
    if not np.isfinite(out).all(): raise ValueError('Nonfinite spectrum')
    return out


def a_features(signals):
    # Frequency aggregation is local to each packet, no time support expansion.
    small=tuple(x.reshape(3,6,19,PACKETS).mean(2) for x in signals)
    all_idx=np.stack([windows(l,31) for l in LAGS]); starts,inv=np.unique(all_idx[:,:,0],return_inverse=True)
    ix=starts[:,None]+np.arange(31)
    out=[]
    for j in (ix,ix[:,:15],ix[:,16:]):
        spec=spectra(small,j,bands=6).reshape(30,-1).T
        out.append(spec[inv].reshape(len(LAGS),len(FRAMES),30))
    return np.stack(out)


@lru_cache(None)
def tf_functions():
    # Load only pure historical feature functions, not the module's I/O/imports.
    p=safe(GEMINI/'TimeFreqProtoProbe/run_probe.py'); tree=ast.parse(p.read_text(encoding='utf8'),filename=str(p))
    tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('folded_doppler','envelope_rhythm')]
    ns=dict(np=np,fft=fft,stats=stats,BANDS=np.geomspace(.1,50.,13),raw=SimpleNamespace(PACKETS=2970,FRAMES=297,PER_FRAME=10))
    exec(compile(tree,str(p),'exec'),ns)
    return ns['folded_doppler'],ns['envelope_rhythm']


def read_clip(key,do_a,do_b,do_c):
    key=tuple(map(str,key))
    if key not in KEYSET: raise RuntimeError(key)
    folder=safe(DATA.joinpath(*key,'wifi-csi'))
    with safe(folder.parent/'ground_truth.npy').open('rb') as f: y=np.load(f,allow_pickle=False)
    if y.shape!=(297,17,3) or not np.isfinite(y).all(): raise ValueError(key)
    a=np.empty((297,3,114,10),np.float64); ph=np.empty_like(a)
    for t in range(297):
        with safe(folder/f'frame{t+1:03d}.mat').open('rb') as f: mat=loadmat(f,variable_names=('CSIamp','CSIphase'))
        a[t]=mat['CSIamp']; ph[t]=mat['CSIphase']
    flat=lambda x:x.transpose(1,2,0,3).reshape(3,114,2970)
    out={'y':(y[FRAMES].astype(np.float64)*1000.),'A':{},'grid':{}}
    for linear in (False,True):
        # Repair per MAT frame, not across time. Complex products precede STFT in the same dtype.
        dtype=np.float64 if linear else np.float32
        vals=[np.empty(a.shape,dt) for dt in (dtype,np.complex128 if linear else np.complex64,np.complex128 if linear else np.complex64)]
        for t in range(297):
            for dest,v in zip(vals,decode(a[t],ph[t],linear)): dest[t]=v
        sig=tuple(map(flat,vals)); del vals
        if do_a: out['A']['linear_amp' if linear else 'legacy_db']=a_features(sig)
        if do_b or do_c:
            win=[]; names=[]
            for name,(lin,lag) in ARMS.items():
                if lin!=linear or (name=='B0' and not do_b):continue
                names.append(name); win.append(NATIVE_START[:,None]+np.arange(128) if lag is None else windows(lag,128))
            if win:
                start,iv=np.unique(np.concatenate(win)[:,0],return_inverse=True)
                sp=spectra(sig,start[:,None]+np.arange(128))
                for name,inds in zip(names,iv.reshape(-1,50)): out['grid'][name]=sp[:,:,inds].copy()
        if do_b and not linear:
            folded,env=tf_functions(); a_env,r=env(sig[0]); out['tf']=np.r_[folded(sig[1]),folded(sig[2]),a_env,r]
            assert out['tf'].shape==(105,) and np.isfinite(out['tf']).all()
    return out


def acquire(keys,a_mask,do_b,do_c,workers):
    t=perf_counter()
    if do_b: tf_functions()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        out=[]
        def one(i): return read_clip(keys[i],bool(a_mask[i]),do_b,do_c)
        for i,r in enumerate(pool.map(one,range(len(keys))),1):
            out.append(r)
            if i%9==0 or i==len(keys): print(f'Extracted {i}/{len(keys)} clips ({perf_counter()-t:.1f}s)',flush=True)
    return out
