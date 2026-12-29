"""Recording-local signed FFT and validated Probe F spatial inputs."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from scipy import fft, io

from probe_protocol import ALLOWED, DATA_ROOT, FRAMES, GEMINI, KEYS, OUT, safe_input, write

VERSION = 'stage2a-signed128-v1'
CACHE = OUT/'cache/signed_E01_E03.npz'
SPATIAL = GEMINI/'V4_ProbeF_FewShotCKM/cache/ckm_E01_E03.npz'
WINDOW = np.hanning(128).astype(np.float32)
BINS = np.r_[np.arange(-24,0),np.arange(1,25)]
PACKETS = FRAMES[:,None]*10+5+np.arange(-64,64)
MAT_FRAMES = np.unique(PACKETS//10)
INDEX = np.searchsorted(MAT_FRAMES,PACKETS//10)*10+PACKETS%10


def signed(windows):
    """[frame, antenna, link, packet] -> [frame, antenna, signed frequency]."""
    z = fft.fft((windows-windows.mean(-1,keepdims=True))*WINDOW,axis=-1,workers=1)
    z = z[...,BINS]
    p = (z.real**2+z.imag**2).mean(-2)/(128*np.dot(WINDOW,WINDOW))
    value = np.log1p(p)
    return (value-np.quantile(value,.1)).astype(np.float32)


def extract(key):
    key = tuple(key)
    if key not in ALLOWED:
        raise ValueError(f'Out-of-scope recording {key}')
    folder = safe_input(DATA_ROOT.joinpath(*key,'wifi-csi'))
    samples = np.empty((3,114,len(MAT_FRAMES)*10),np.complex64)
    for j,t in enumerate(MAT_FRAMES):
        path = safe_input(folder/f'frame{t+1:03}.mat')
        raw = io.loadmat(path,variable_names=('CSIamp','CSIphase'))
        amp = np.asarray(raw['CSIamp'],np.float32)
        phase = np.asarray(raw['CSIphase'],np.float32)
        if amp.shape != (3,114,10) or phase.shape != amp.shape:
            raise ValueError(f'Invalid CSI layout at {path}')
        valid = np.isfinite(amp)
        for s in np.flatnonzero(~valid.all((0,2))):
            slab,mask = amp[:,s,:],valid[:,s,:]
            slab[~mask] = np.median(slab[mask]) if mask.any() else 0.
        np.maximum(amp,0,out=amp)
        phase_ok = np.isfinite(phase)
        samples[...,j*10:(j+1)*10] = np.where(phase_ok,amp*np.exp(1j*np.where(phase_ok,phase,0.)),0.)
    return signed(samples[...,INDEX].transpose(2,0,1,3))


def load(active,workers):
    start = perf_counter()
    if not np.isin(active,np.arange(810)).all() or len(np.unique(active))!=len(active):
        raise ValueError('Invalid recording list')
    dyn = np.zeros((810,50,3,48),np.float32)
    done = np.zeros(810,bool)
    if CACHE.exists():
        with np.load(safe_input(CACHE),allow_pickle=False) as file:
            np.testing.assert_array_equal(file['keys'],KEYS)
            np.testing.assert_array_equal(file['frames'],FRAMES)
            if file['version'].item()!=VERSION:
                raise ValueError('Unexpected signed cache version')
            dyn,done = file['dyn'],file['done']
    if dyn.shape!=(810,50,3,48) or dyn.dtype!=np.float32 or done.shape!=(810,) or done.dtype!=bool:
        raise ValueError('Invalid signed cache')
    todo = active[~done[active]]
    if len(todo):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for j,(row,feature) in enumerate(zip(todo,pool.map(extract,KEYS[todo])),1):
                dyn[row],done[row] = feature,True
                if j==10 or j%50==0:
                    print(f'Signed CSI {j}/{len(todo)} in {perf_counter()-start:.1f}s',flush=True)
        write(CACHE,lambda f:np.savez(f,version=VERSION,keys=KEYS,frames=FRAMES,done=done,dyn=dyn))
    with np.load(safe_input(SPATIAL),allow_pickle=False) as file:
        np.testing.assert_array_equal(file['keys'],KEYS)
        np.testing.assert_array_equal(file['frames'],FRAMES)
        np.testing.assert_array_equal(file['done'],np.ones(810,bool))
        if file['version'].item()!='ckm-packet31-v1':
            raise ValueError('Unexpected Probe F feature version')
        f3,f1 = file['F3'],file['F1']
    if f3.shape!=(810,50,168) or f1.shape!=(810,50,171) or not done[active].all():
        raise ValueError('Unexpected feature axes or completion mask')
    spa = np.concatenate((f3,f1),axis=-1)
    if any(not np.isfinite(x[active]).all() for x in (dyn,spa)):
        raise ValueError('Nonfinite feature input')
    return dyn,spa,dict(seconds=perf_counter()-start,extracted=len(todo))
