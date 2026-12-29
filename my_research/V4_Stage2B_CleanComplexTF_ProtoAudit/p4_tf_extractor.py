"""Recording-local broadband complex projection and folded 10 Hz spectra."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
from scipy import fft
from guard_and_io import KEYS, OUT, RAW, atomic, output, safe, rows, module

VERSION='stage2b-p4-broad-fold-v1'
CACHE=OUT/'cache/p4_symtf_E01_E03.npz'
SHAPE=(810,6,24,297)


def raw_api():
    import sys
    directory=str(safe(RAW))
    if directory not in sys.path: sys.path.append(directory)
    return module('raw_audit_signal_readonly',RAW/'signal_pipelines.py')


def repair(h):
    x=np.array(h,copy=True).reshape(len(h),-1)
    valid=np.isfinite(x)
    for j in np.flatnonzero(~valid.all(0)):
        a=np.flatnonzero(valid[:,j]); b=np.flatnonzero(~valid[:,j])
        x[b,j]=np.interp(b,a,x[a,j]) if len(a) else 0
    return x.reshape(h.shape)


def symtf(h,api):
    if h.shape!=(2970,3,114): raise ValueError('Expected fixed 100 Hz recording shape')
    x=api.ratio(repair(h)).reshape(len(h),342)
    _,z=api.projection(x)
    # projection returns the *unfiltered* broadband projection as second output.
    padded=np.pad(z,((64,64),(0,0)),mode='reflect')
    w=np.lib.stride_tricks.sliding_window_view(padded,128,axis=0)[np.arange(297)*10+5]
    f=fft.fft(w*api.HANN,axis=-1,workers=1)
    p=(np.abs(f[...,1:25])**2+np.abs(f[...,-1:-25:-1])**2)/(100*np.dot(api.HANN,api.HANN))
    return np.log1p(p).transpose(1,2,0)


def extract(i,api):
    a,p,*_=api.read(tuple(KEYS[i])); valid=np.isfinite(a)&np.isfinite(p)&(a>=0)
    h=np.where(valid,a,0)*np.exp(1j*np.where(valid,p,0)); h[~valid]=np.nan
    y=symtf(h,api).astype('float16')
    if not np.isfinite(y).all(): raise ValueError(f'Nonfinite spectrum: {KEYS[i]}')
    return y


def build(ids,workers,progress):
    start=perf_counter(); active=rows(ids); output(CACHE.parent).mkdir(exist_ok=True)
    if CACHE.exists():
        with np.load(safe(CACHE),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['keys'],KEYS)
            if z['version'].item()!=VERSION: raise ValueError('Invalid P4 cache version')
            x,done=z['p4_symtf'],z['done']
        if x.shape!=SHAPE or x.dtype!=np.float16 or done.shape!=(810,) or done.dtype!=bool or not np.isfinite(x[done]).all():
            raise ValueError('Invalid P4 cache')
    else: x,done=np.zeros(SHAPE,dtype='float16'),np.zeros(810,bool)
    todo=active[~done[active]]
    if len(todo):
        api=raw_api()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for k,(i,y) in enumerate(zip(todo,pool.map(lambda i:extract(i,api),todo)),1):
                x[i],done[i]=y,True
                if k%54==0 or k==len(todo):
                    atomic(CACHE,lambda f:np.savez(f,version=VERSION,keys=KEYS,p4_symtf=x,done=done))
                    progress('p4 cache',int(done.sum()),810)
    return x,dict(seconds=perf_counter()-start,extracted=len(todo),remaining=int((~done).sum()))
