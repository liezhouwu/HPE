"""Read each recording once and extract all CSI arms and temporal controls in memory."""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
import numpy as np
from scipy import fft
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from config import checked_path, TARGET_FRAMES, DENSE_FRAMES, LAGS, window_indices
from gt_kinematics import describe, envelope_spectrum, entropy

PAIRS = ((0,1),(0,2),(1,2))
ARMS = ('ssm_amp_db_env','ssm_conj_unit_full','ssm_conj_log_cir_full',
        'ssm_conj_log_cir_dyn','ssm_sym_doppler_64')
CONTROLS = ('normal','recording_frame_shuffle','time_reverse','doppler_flip')
W0, W1, W2, W3, W4 = ('W0_binary_energy_ctrl','W1_sym_doppler_long128_db','W2_10hz_burst_short32_db',
                     'W3_ssm_graph_summary','W4_combined')
FRAME_ARMS = ('32_conj','128_conj','32_conj_plus_db','128_conj_plus_db')


def clip_paths(root, key):
    path = root.joinpath(*key)
    return (path/'ground_truth.npy',*(path/'wifi-csi'/f'frame{i:03d}.mat' for i in range(1,298)))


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


def sym64_sequence(c,frames,lag):
    x = c[window_indices(frames,lag,64)].transpose(0,2,3,1)
    return real_features(np.log1p(folded(x)))


@lru_cache(None)
def cached_windows(frames,lag,n):
    return window_indices(np.array(frames),lag,n)


def doppler_bands(signal, frames, lag, n):
    """Two subcarrier groups per RX/pair and three positive frequency bands."""
    idx = cached_windows(tuple(frames),lag,n)
    per_band, dc = [], []
    limits = (0,5,15,50.01)
    f = np.arange(1,n//2+1)*100/n
    for chunk in np.array_split(idx, max(1,(len(idx)+31)//32)):
        win = np.ascontiguousarray(signal[chunk].transpose(0,2,3,1))
        dc.append(np.mean(np.abs(win.mean(-1))**2,axis=(1,2)))
        p = folded(win,power=True)/n**2
        # Adjacent frequencies in different subcarrier regions are kept distinct.
        per_band.append(np.stack([p[:,:,sub,:][..., (f>low)&(f<=high)].sum(-1).mean(-1)
                                  for sub in (slice(0,57),slice(57,114))
                                  for low,high in zip(limits,limits[1:])],axis=-1).reshape(len(chunk),-1))
    return np.concatenate(per_band),np.concatenate(dc)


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


def dense_band_cache(legacy, log, *, with_reverse=False):
    """Extract each physical dense window once per signal and width, then map to lag."""
    normal = {lag:DENSE_FRAMES-lag for lag in LAGS}
    # For even-length windows, reversal maps 10*f+5 to 10*(296-f)+5.
    # DC and folded spectral power are invariant to reversing samples within a window.
    reverse = {lag:296-f for lag,f in normal.items()} if with_reverse else {}
    frames = np.unique(np.concatenate((*normal.values(),*reverse.values())))
    bands = {(width,kind):_dense_bands(signal,frames,width)
             for width in (32,128) for kind,signal in (('db',legacy),('conj',log))}
    def select(mapping):
        return {lag:{key:(power[ix],dc[ix]) for key,(power,dc) in bands.items()}
                for lag,f in mapping.items() for ix in (np.searchsorted(frames,f),)}
    return select(normal), select(reverse)


def summarize_long(data):
    power,_ = data
    x = np.log1p(power)
    return np.concatenate([x.mean(0),x.std(0),np.quantile(x,.9,axis=0)])


def summarize_short(data):
    power,_ = data
    # Small complementary envelopes: total and one per RX/pair.
    e = np.column_stack((power.mean(1),power.reshape(len(power),3,-1).mean(-1)))
    x = np.log1p(e)
    q = np.quantile(x,[.1,.25,.5,.75,.9,.95,.99],axis=0)
    c = x-x.mean(0)
    lags = (2,4,8,12,20,30)
    acf = np.stack([(c[:-l]*c[l:]).mean(0)/(np.mean(c*c,0)+1e-12) if l<len(x) else np.zeros(x.shape[1]) for l in lags])
    fs,p = envelope_spectrum(x,.25,4.5)
    bands = [p[(fs>a)&(fs<=b)].sum(0) for a,b in ((0,.89),(.89,2),(2,4.5))]
    energy = np.stack(bands)/(p.sum(0)+1e-12)
    return np.concatenate([q[[0,2,4,5,6]].ravel(),q[3]-q[1],acf.ravel(),energy.ravel(),
                           bands[1]/(bands[0]+1e-12),bands[2]/(bands[0]+1e-12),entropy(p),x.mean(0),x.std(0)])


def similarity(x):
    x = real_features(x)
    z = x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-12)
    return z@z.T


def topology(s):
    i,j = np.triu_indices(len(s),10)
    v = s[i,j]
    quantiles = np.quantile(v,[.1,.25,.5,.75,.9])
    rec = [np.mean(v>threshold) for threshold in (.5,.8,.95)]
    recurrence = [np.diag(s,k).mean() for k in range(10,41)]
    k = int(np.argmax(recurrence))
    spec = np.linalg.eigvalsh(s).clip(0)
    e = entropy(spec)
    return np.r_[quantiles,rec,(k+10)/len(s),recurrence[k],e,np.exp(e*np.log(len(s)))]


@dataclass
class Features:
    ssm: dict
    euclid: dict
    energy: np.ndarray
    w: dict
    frame: dict
    root: np.ndarray


def feat(legacy,unit,log,lag,primary,dense):
    idx = window_indices(TARGET_FRAMES,lag,10)
    db10 = legacy[idx].mean(1)
    cir,dyn = cir_sequences(log,TARGET_FRAMES,lag)
    raw = (db10,real_features(unit[idx].mean(1)) if primary else None,cir,dyn,
           sym64_sequence(log,TARGET_FRAMES,lag))
    ssm = {name:similarity(x) for name,x in zip(ARMS,raw) if x is not None and (primary or name in (ARMS[2],ARMS[4]))}
    euclid = {name:-cdist(real_features(x),real_features(x)) for name,x in zip(ARMS,raw) if primary}
    # W1: 2 signs (amplitude/complex) x (18 bands x summaries) compressed to 90.
    long_db, long_conj = dense[128,'db'], dense[128,'conj']
    def db_channels(power):
        return power.reshape(len(DENSE_FRAMES),3,2,3).mean(axis=2).reshape(len(DENSE_FRAMES),9)
    long_amp = db_channels(long_db[0])
    w1 = np.r_[summarize_long(long_conj),summarize_long((long_amp,None))]
    short = dense[32,'conj']
    w2 = summarize_short(short)
    w3 = np.r_[topology(ssm[ARMS[2]]),topology(ssm[ARMS[4]])]
    envelope = long_db[0].mean(1)
    ratio = envelope/(long_db[1]+1e-12)
    w0 = np.array([np.log1p(envelope.mean()),np.log1p(envelope.std()),np.log1p(ratio.mean()),np.mean(ratio>.01)])
    frame = dict(zip(FRAME_ARMS,(np.log1p(short[0]),np.log1p(long_conj[0]),
                                 np.log1p(np.c_[short[0],db_channels(dense[32,'db'][0])]),
                                 np.log1p(np.c_[long_conj[0],long_amp]))))
    return Features(ssm,euclid,np.mean(db10.astype(float)**2,axis=(1,2)),{W0:w0,W1:w1,W2:w2,W3:w3,W4:np.r_[w1,w2,w3]},
                    frame,np.log1p(long_db[0]))


@dataclass
class Recording:
    key: tuple
    pose: object
    wifi: dict
    flip_max_diff: float
    invalid_amplitude: int
    bad_phase_on_invalid: int
    mat_io_s: float
    feature_extract_s: float


def extract(root,key,seed):
    gt,*mat = clip_paths(root,key)
    with checked_path(gt).open('rb') as f:
        y = np.load(f,allow_pickle=False).astype(np.float64)*1000.
    if y.shape != (297,17,3) or not np.isfinite(y).all():
        raise ValueError(f'Unexpected GT: {key}')
    mat_start = perf_counter()
    a,p = np.empty((2,297,10,3,114), dtype=float)
    for i,path in enumerate(mat):
        with checked_path(path).open('rb') as stream:
            raw = loadmat(stream, variable_names=('CSIamp','CSIphase'))
        if any(raw[name].shape != (3,114,10) for name in ('CSIamp','CSIphase')):
            raise ValueError(f'Unexpected CSI shape: {path}')
        a[i],p[i] = raw['CSIamp'].transpose(2,0,1),raw['CSIphase'].transpose(2,0,1)
    feature_start = perf_counter()
    valid = np.isfinite(a)
    legacy,h,_ = decode(a.reshape(2970,3,114),p.reshape(2970,3,114))
    unit,log = conjugates(h)
    wifi = {}
    permutation = np.random.default_rng(seed).permutation(297)
    packets = (10*permutation[:,None]+np.arange(10)).ravel()
    normal, reverse = dense_band_cache(legacy,log,with_reverse=True)
    shuffled_legacy, shuffled_unit, shuffled_log = legacy[packets],unit[packets],log[packets]
    shuffled, _ = dense_band_cache(shuffled_legacy,shuffled_log)
    for lag in LAGS:
        # Module 1 still uses the original per-lag CSI representations and temporal indexing.
        wifi[lag,'normal'] = feat(legacy,unit,log,lag,True,normal[lag])
        wifi[lag,'recording_frame_shuffle'] = feat(shuffled_legacy,shuffled_unit,shuffled_log,lag,False,shuffled[lag])
        wifi[lag,'time_reverse'] = feat(legacy[::-1],unit[::-1],log[::-1],lag,False,reverse[lag])
    # Conjugation preserves all folded powers, and conjugation + delay-bin reversal preserves CIR cosine.
    # Check both re-extracted spectral/topology blocks at each lag on the first clip of every run.
    flip_max = 0.
    if seed == 42:
        flipped_unit, flipped_log = unit.conj(),log.conj()
        flipped_dense, _ = dense_band_cache(legacy,flipped_log)
        for lag in LAGS:
            flipped = feat(legacy,flipped_unit,flipped_log,lag,False,flipped_dense[lag])
            for block in (W0,W1,W2,W3,W4):
                flip_max = max(flip_max,float(np.max(np.abs(flipped.w[block]-wifi[lag,'normal'].w[block]))))
    pose = describe(y)
    return Recording(key,pose,wifi,flip_max,int((~valid).sum()),int(np.count_nonzero(p[~valid])),
                     feature_start-mat_start,perf_counter()-feature_start)
