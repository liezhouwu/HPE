"""Frozen numerical primitives copied verbatim from the audited Stage 1 source."""


from functools import lru_cache
import numpy as np
from scipy import fft
from core import window_indices

PAIRS = ((0,1),(0,2),(1,2))


def decode(amp, phase):
    amp, phase = np.asarray(amp,np.float64), np.asarray(phase,np.float64)
    valid = np.isfinite(amp)
    phase = np.where(valid,phase,0.)
    with np.errstate(over='raise', invalid='raise',under='ignore'):
        amplitude = np.where(valid,10.**(np.where(valid,amp,0.)/20.),0.)
        h = amplitude*np.exp(1j*phase)
    if not np.isfinite(h).all():
        raise ValueError('Nonfinite complex CSI on a valid-amplitude packet')
    return np.where(valid,np.maximum(amp,0.),0.), h, phase


def conjugates(h):
    cross = np.stack([h[:,i]*h[:,j].conj() for i,j in PAIRS],axis=1)
    mag = np.abs(cross)
    unit = cross/(mag+1e-12)
    return unit,np.log1p(mag)*unit


def real_features(x):
    x = x.reshape(len(x),-1)
    return np.concatenate([x.real,x.imag],axis=1) if np.iscomplexobj(x) else x


def cir_sequences(c,frames,lag):
    mean = c[window_indices(frames,lag,10)].mean(1)
    cir = fft.ifft(mean*np.hanning(114),axis=-1,workers=1)
    x = real_features(cir)
    return x,x-x.mean(0)


def folded(window, power=False):
    n = window.shape[-1]
    taper = np.hanning(n).astype(window.real.dtype)
    centered = (window-window.mean(-1,keepdims=True))*taper
    mag = np.abs(fft.fft(centered,axis=-1,workers=1))
    if power:
        mag *= mag
    return np.concatenate((mag[...,1:n//2]+mag[...,n//2+1:][...,::-1],mag[...,n//2:n//2+1]),axis=-1)


@lru_cache(None)
def cached_windows(frames,lag,n):
    return window_indices(np.array(frames),lag,n)


def _dense_bands(signal, frames, n):
    # Dense Module 2 only. Keep Module 1's frozen folded() and feature path intact.
    indices = cached_windows(tuple(frames),0,n)
    samples = np.ascontiguousarray(np.moveaxis(signal,0,-1))
    windows = np.lib.stride_tricks.sliding_window_view(samples,n,axis=-1)
    real = not np.iscomplexobj(signal)
    taper = np.hanning(n)
    cuts = np.searchsorted(np.arange(1,n//2+1)*100/n,[0,5,15,50.01],side='right')
    powers, dc = [], []
    for chunk in np.array_split(indices[:,0],(len(indices)+31)//32):
        # Each chunk consists of adjacent 10 Hz centers; use a strided view then copy once.
        win = windows[:,:,chunk[0]:chunk[-1]+1:10].transpose(2,0,1,3).copy()
        avg = win.mean(-1,keepdims=True)
        dc.append(np.mean(np.abs(avg[...,0])**2,axis=(1,2)))
        win -= avg
        win *= taper
        spectrum = fft.rfft(win,axis=-1,workers=1) if real else fft.fft(win,axis=-1,overwrite_x=True,workers=1)
        positive = np.abs(spectrum[...,1:n//2+1])
        positive *= positive
        if real:
            positive[...,:-1] *= 2.
        else:
            negative = np.abs(spectrum[...,n//2+1:][...,::-1])
            negative *= negative
            positive[...,:-1] += negative
        positive /= n**2
        powers.append(np.stack([positive[:,:,sub,a:b].sum(-1).mean(-1)
                                for sub in (slice(0,57),slice(57,114))
                                for a,b in zip(cuts,cuts[1:])],axis=-1).reshape(len(chunk),-1))
    return np.concatenate(powers),np.concatenate(dc)


def similarity(x):
    x = real_features(x)
    z = x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-12)
    return z@z.T


def geomed(x, tol=1e-6, max_iter=200):
    x = np.asarray(x, dtype=float)
    y = x.mean(0)
    for _ in range(max_iter):
        delta = x-y
        distances = np.linalg.norm(delta, axis=-1)
        valid = distances > 1e-12
        weights = np.divide(1, distances, out=np.zeros_like(distances), where=valid)
        gradient = (weights[..., None]*delta).sum(0)
        norm = np.linalg.norm(gradient, axis=-1)
        shrink = 1-np.minimum(1, np.divide((~valid).sum(0), norm, out=np.ones_like(norm), where=norm>0))
        total = weights.sum(0)[..., None]
        step = np.divide(gradient, total, out=np.zeros_like(gradient), where=total>0)*shrink[..., None]
        y += step
        if np.max(np.linalg.norm(step, axis=-1)) <= tol:
            break
    return y


def align_pose(x, y, scale=True):
    """Similarity transform of x into y, with proper rotations only."""
    a, b = x-x.mean(-2, keepdims=True), y-y.mean(-2, keepdims=True)
    u, s, vt = np.linalg.svd(a.swapaxes(-1, -2)@b)
    sign = np.where(np.linalg.det(u@vt) < 0, -1, 1)
    u[..., :, -1] *= sign[..., None]
    z = a@(u@vt)
    if scale:
        var = (a*a).sum(axis=(-1, -2))
        numerator = s[..., :2].sum(-1)+s[..., 2]*sign
        factor = np.divide(numerator, var,
                           out=np.zeros_like(numerator), where=var>1e-20)
        z *= factor[..., None, None]
    return z+y.mean(-2, keepdims=True)


def corr(x, y):
    a, b = x-x.mean(), y-y.mean()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denominator) if denominator > 1e-12 else 0.0


def paired(delta):
    delta = np.asarray(delta, float)
    signs = np.random.default_rng(42).choice((-1., 1.), (10000,len(delta)))
    statistic = delta.mean()
    exceed = np.count_nonzero(np.abs(signs@delta/len(delta)) >= abs(statistic)-1e-12)
    return dict(n=len(delta), delta=float(statistic), wins=int((delta>0).sum()), p=(1+int(exceed))/10001)


def holm(rows):
    running = 0.
    for i, row in enumerate(sorted(rows, key=lambda r:r['p'])):
        running = min(1., max(running, (len(rows)-i)*row['p']))
        row['holm_p'] = running
    return rows
