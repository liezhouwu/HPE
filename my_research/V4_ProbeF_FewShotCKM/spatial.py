"""Guarded packet ingestion and recording-local spatial features."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from scipy import fft, io

from probe_protocol import ALLOWED, DATA_ROOT, FRAMES, KEYS, OUT, safe_input, write

VERSION = 'ckm-packet31-v1'
PAIRS = ((0, 1), (0, 2), (1, 2))
WINDOW = np.hanning(114)
PACKETS = FRAMES[:, None]*10+5+np.arange(-15, 16)
MAT_FRAMES = np.unique(PACKETS//10)
INDICES = np.searchsorted(MAT_FRAMES, PACKETS//10)*10+PACKETS%10
FEATURES = ('F1', 'F2', 'F3', 'F4', 'F5')
DIMS = (171, 171, 168, 225)


def normalize(x, norm):
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def covariances(v):
    centered = v-v.mean(axis=-2, keepdims=True)
    c = centered.swapaxes(-1, -2) @ centered/(v.shape[-2]-1)
    trace = np.trace(c, axis1=-2, axis2=-1)/v.shape[-1]
    return c + np.maximum(1.e-3*trace, 1.e-12)[..., None, None]*np.eye(v.shape[-1])


def symvec(matrix):
    i, j = np.triu_indices(matrix.shape[-1])
    return matrix[..., i, j]*np.where(i==j, 1., np.sqrt(2.))


def logm(c):
    eig, vec = np.linalg.eigh(c)
    if np.min(eig) <= 0:
        raise ValueError('Expected SPD covariance')
    return (vec*np.log(eig)[..., None, :]) @ vec.swapaxes(-1, -2)


def spatial(h):
    """h is [window, packets, antenna, subcarrier]."""
    amp = np.abs(h)
    h = normalize(h, np.sqrt((amp*amp).sum(axis=(-2,-1), keepdims=True)))
    amp = np.abs(h)
    bands = amp.reshape(*h.shape[:-1],19,6).mean(-1)
    mu = bands.mean(1)
    sd = bands.std(1)
    log_amp = np.log(np.maximum(bands, 1.e-12))
    ratios = np.stack([(log_amp[:,:,a]-log_amp[:,:,b]).mean(1) for a,b in PAIRS], axis=1)
    f1 = np.concatenate((mu.reshape(len(h), -1), sd.reshape(len(h), -1), ratios.reshape(len(h), -1)), axis=1)
    unit = normalize(h, amp)
    cross_unit = np.stack([unit[:,:,a]*unit[:,:,b].conj() for a,b in PAIRS], axis=2)
    corr = cross_unit.reshape(len(h), h.shape[1], 3,19,6).mean(axis=(1,4)).reshape(len(h), -1)
    f2 = np.concatenate((corr.real, corr.imag, np.abs(corr)), axis=1)
    cross = np.stack([h[:,:,a]*h[:,:,b].conj() for a,b in PAIRS], axis=2)
    cir = np.square(np.abs(fft.ifft(cross*WINDOW, axis=-1))).mean(1)
    cir = normalize(cir, cir.sum(axis=-1, keepdims=True))
    power = amp*amp
    ac = np.abs(fft.ifft((power-power.mean(-1, keepdims=True))*WINDOW, axis=-1)).mean(1)
    ac = normalize(ac, ac.sum(axis=-1, keepdims=True))
    f3 = np.log1p(np.concatenate((cir[...,:16],cir[...,-16:]), axis=-1)).reshape(len(h), -1)
    f3 = np.concatenate((f3, ac[...,:24].reshape(len(h), -1)), axis=1)
    broad = amp.reshape(len(h),h.shape[1],3,6,19).mean(-1).reshape(len(h),h.shape[1],18)
    c = covariances(normalize(broad, np.linalg.norm(broad, axis=-1, keepdims=True)))
    complex_broad = cross.reshape(len(h),h.shape[1],3,6,19).mean(axis=(1,4))
    diagonal = power.reshape(len(h),h.shape[1],3,6,19).mean(axis=(1,4))
    hermitian = np.concatenate((diagonal, np.sqrt(2)*complex_broad.real, np.sqrt(2)*complex_broad.imag), axis=1)
    f4 = np.column_stack((symvec(logm(c)), hermitian.reshape(len(h),-1)))
    return f1, f2, f3, f4


def read_recording(key):
    key = tuple(key)
    if key not in ALLOWED:
        raise ValueError(f'Recording outside room/subject allowlist: {key}')
    folder = safe_input(DATA_ROOT.joinpath(*key, 'wifi-csi'))
    packets = np.empty((len(MAT_FRAMES)*10,3,114), np.complex64)
    for i, t in enumerate(MAT_FRAMES):
        name = safe_input(folder/f'frame{t+1:03d}.mat')
        mat = io.loadmat(name, variable_names=('CSIamp','CSIphase'))
        amp = np.asarray(mat['CSIamp'], dtype=np.float32)
        phase = np.asarray(mat['CSIphase'], dtype=np.float32)
        if amp.shape != (3,114,10) or phase.shape != amp.shape:
            raise ValueError(f'Invalid MAT axes in {name}')
        valid = np.isfinite(amp)
        for sub in np.flatnonzero(~valid.all((0,2))):
            slab, good = amp[:,sub,:], valid[:,sub,:]
            slab[~good] = np.median(slab[good]) if good.any() else 0.
        np.maximum(amp, 0, out=amp)
        valid_phase = np.isfinite(phase)
        value = amp*np.exp(1j*np.where(valid_phase,phase,0.))
        packets[i*10:(i+1)*10] = np.where(valid_phase,value,0.).transpose(2,0,1)
    return spatial(packets[INDICES])


def acquire(active, workers):
    start = perf_counter()
    path = OUT/'cache/ckm_E01_E03.npz'
    done = np.zeros(810, bool)
    block = [np.zeros((810,50,d), np.float32) for d in DIMS]
    if path.exists():
        with np.load(safe_input(path),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['keys'], KEYS)
            np.testing.assert_array_equal(z['frames'], FRAMES)
            if z['version'].item() != VERSION:
                raise ValueError('Feature version mismatch')
            done = z['done']
            block = [z[name] for name in FEATURES[:4]]
    if done.shape != (810,) or done.dtype != bool or any(x.shape != (810,50,d) or x.dtype != np.float32 for x,d in zip(block,DIMS)):
        raise ValueError('Invalid feature cache layout')
    todo = active[~done[active]]
    if len(todo):
        with ThreadPoolExecutor(workers) as pool:
            for i, (row, features) in enumerate(zip(todo, pool.map(read_recording,KEYS[todo])),1):
                for dst,src in zip(block,features):
                    dst[row] = src
                done[row] = True
                if i==10 or i%100==0:
                    print(f'CSI {i}/{len(todo)} in {perf_counter()-start:.1f}s',flush=True)
        write(path, lambda f:np.savez(f, version=VERSION, keys=KEYS, frames=FRAMES, done=done,
                                    **dict(zip(FEATURES[:4],block))))
    if not done[active].all() or any(not np.isfinite(x[active]).all() for x in block):
        raise ValueError('Invalid cache data')
    return block, dict(seconds=perf_counter()-start, extracted=len(todo), workers=workers)
