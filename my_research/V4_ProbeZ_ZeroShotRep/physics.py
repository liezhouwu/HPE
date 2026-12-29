"""Recording-local folded spectra, temporal transforms and fixed summaries."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from scipy import fft, io, ndimage, signal

from probe_protocol import ALLOWED, DATA_ROOT, FRAMES, KEYS, OUT, safe_input, write

NFFT, PACKETS, HOP = 128, 2970, 10
RATE = 100/HOP
STARTS = np.arange(0, PACKETS-NFFT+1, HOP)
CENTERS = STARTS+(NFFT-1)/2
TARGET = FRAMES*10+4.5
HIGH = np.searchsorted(CENTERS, TARGET)
FRACTION = ((TARGET-CENTERS[HIGH-1])/(CENTERS[HIGH]-CENTERS[HIGH-1]))[:, None]
WINDOW = np.hanning(NFFT).astype(np.float32)
FREQ = np.arange(1, 65)*100/NFFT
VERSION = 'probez-sym128-hop10-v1'
NAMES = ('Z0', 'Z1a', 'Z1b', 'Z2', 'Z3', 'Z4')
EPS = 1e-12


def linear_map(points, knots):
    """Deposit each source bin into at most two adjacent target centers."""
    pos = np.interp(points, knots, np.arange(len(knots)))
    lower = pos.astype(int)
    result = np.zeros((len(points), len(knots)))
    result[np.arange(len(pos)), lower] = 1-(pos-lower)
    result[np.arange(len(pos)), np.minimum(lower+1, len(knots)-1)] += pos-lower
    np.testing.assert_allclose(result.sum(1), 1, atol=1e-15, rtol=0)
    return result


BAND = FREQ <= 30
PASS_FREQ = FREQ[BAND]
LINEAR = linear_map(PASS_FREQ, np.linspace(PASS_FREQ[0], PASS_FREQ[-1], 24))
LOG = linear_map(np.log(PASS_FREQ), np.linspace(np.log(PASS_FREQ[0]), np.log(PASS_FREQ[-1]), 24))
LOG_FREQ = np.exp(np.linspace(np.log(PASS_FREQ[0]), np.log(PASS_FREQ[-1]), 24))
RHYTHM_BANDS = np.digitize(FREQ, np.geomspace(FREQ[0], FREQ[-1], 5)[1:-1])
SCAT_BANDS = np.digitize(FREQ, np.geomspace(FREQ[0], FREQ[-1], 4)[1:-1])
SOS = signal.butter(2, (.3, min(8., .42*RATE)), btype='bandpass', fs=RATE, output='sos')


def raw_csi(key):
    key = tuple(key)
    if key not in ALLOWED:
        raise ValueError(f'Outside E01–E03 allowlist: {key}')
    folder = safe_input(DATA_ROOT.joinpath(*key, 'wifi-csi'))
    out = np.empty((3, 114, PACKETS), dtype=np.complex64)
    for i in range(297):
        file = folder / f'frame{i+1:03}.mat'
        # Folder and individual file junction or symlink redirects are forbidden.
        mat = io.loadmat(safe_input(file), variable_names=('CSIamp', 'CSIphase'))
        amp = np.asarray(mat['CSIamp'], dtype=np.float32)
        phase = np.asarray(mat['CSIphase'], dtype=np.float32)
        if amp.shape != (3, 114, 10) or phase.shape != amp.shape:
            raise ValueError(f'Unexpected MAT shape: {file}')
        finite = np.isfinite(amp)
        for sub in np.flatnonzero(~finite.all(axis=(0, 2))):
            slab, mask = amp[:, sub, :], finite[:, sub, :]
            slab[~mask] = np.median(slab[mask]) if mask.any() else 0.
        np.maximum(amp, 0, out=amp)
        finite_phase = np.isfinite(phase)
        h = amp*np.exp(np.complex64(1j)*np.where(finite_phase, phase, 0.))
        out[..., i*10:(i+1)*10] = np.where(finite_phase, h, 0.)
    return out.reshape(342, PACKETS)


def folded_power(csi, check_flip=False):
    windows = np.lib.stride_tricks.sliding_window_view(csi, NFFT, axis=-1)[:, ::HOP, :]
    power = np.empty((len(STARTS), 64), dtype=np.float32)
    norm = np.float32(NFFT*np.dot(WINDOW, WINDOW))
    # Chunk primarily to cap memory across concurrent recordings.
    for start in range(0, len(STARTS), 32):
        block = windows[:, start:start+32]
        aligned = (block-block.mean(axis=-1, keepdims=True))*WINDOW
        z = fft.fft(aligned, axis=-1, workers=1, overwrite_x=True)
        del aligned
        p = z.real**2+z.imag**2
        pos, neg = p[..., 1:64], p[..., :64:-1]
        combined = pos+neg
        if check_flip and not np.array_equal(combined, neg+pos):
            raise FloatingPointError('Doppler reversal changed the folded bins')
        sl = power[start:start+len(z[0])]
        sl[:, :63] = combined.mean(axis=0)/norm
        sl[:, 63] = p[..., 64].mean(axis=0)/norm
    if not np.isfinite(power).all() or (power < 0).any():
        raise ValueError('Invalid folded spectra')
    return power


def extract(row):
    return folded_power(raw_csi(KEYS[row]), check_flip=True)


def get_spectra(active, workers):
    start = perf_counter()
    folder = OUT/'cache'
    file = folder/'e01_e03_sym128_hop10.npz'
    spectra = np.zeros((810, len(STARTS), 64), np.float32)
    done = np.zeros(810, bool)
    if file.exists():
        with np.load(safe_input(file), allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored['keys'], KEYS)
            np.testing.assert_array_equal(stored['starts'], STARTS)
            if stored['version'].item() != VERSION:
                raise ValueError('Spectrum version mismatch')
            spectra, done = stored['power'], stored['done']
        if spectra.shape != (810, len(STARTS), 64) or done.shape != (810,) or done.dtype != bool:
            raise ValueError('Invalid spectrum cache layout')
    todo = active[~done[active]]
    if len(todo):
        with ThreadPoolExecutor(workers) as pool:
            for i, (row, result) in enumerate(zip(todo, pool.map(extract, todo)), 1):
                spectra[row] = result
                done[row] = True
                if i == 10 or i%50 == 0:
                    elapsed = perf_counter()-start
                    print(f'Spectra {i}/{len(todo)} in {elapsed:.1f}s, 810-clip projection {elapsed/i*810:.1f}s', flush=True)
        write(file, lambda f: np.savez(f, keys=KEYS, starts=STARTS, power=spectra, done=done, version=VERSION))
    if not np.isfinite(spectra[active]).all() or (spectra[active] < 0).any() or not done[active].all():
        raise ValueError('Invalid selected spectra')
    return spectra, dict(seconds=perf_counter()-start, extracted=len(todo), workers=workers)


def mellin(x):
    return np.abs(fft.rfft(x-x.mean(axis=-1, keepdims=True), axis=-1))[..., 1:]


def rasta(p):
    return signal.sosfiltfilt(SOS, np.log(p+EPS), axis=0)


def rasta_features(p):
    # Filter each native bin before mixing bins with potentially different gains.
    modulation = np.abs(rasta(p[:, BAND]))
    return (modulation @ LINEAR)/LINEAR.sum(axis=0)


def scattering(envelopes):
    """Analytic Morlet filters and 0.35s Gaussian averaging on a reflected clip."""
    pad = int(6*RATE)
    x = np.pad(envelopes, ((pad, pad), (0, 0)), mode='reflect')
    frequencies = fft.fftfreq(len(x), 1/RATE)[:, None]
    def low(a):
        return ndimage.gaussian_filter1d(a, .35*RATE, axis=0)[pad:-pad]
    filters = []
    for hz in (3.2, 1.6, .8, .4):
        v = np.exp(-.5*((frequencies-hz)/(.3*hz))**2)
        dc = np.exp(-.5/.3**2)*np.exp(-.5*(frequencies/(.3*hz))**2)
        filters.append(np.where(frequencies > 0, v-dc, 0.))
    spectrum = fft.fft(x, axis=0)
    paths = [low(x)]
    for j, first in enumerate(filters):
        mod = np.abs(fft.ifft(spectrum*first, axis=0))
        paths.append(low(mod))
        if j+1 < len(filters):
            mod_spec = fft.fft(mod, axis=0)
            paths.extend(low(np.abs(fft.ifft(mod_spec*second, axis=0))) for second in filters[j+1:])
    return np.log1p(np.maximum(np.concatenate(paths, axis=1), 0.))


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def rhythm(p):
    energy = p.sum(1)
    distribution = ratio(p, energy[:, None])
    f = FREQ/50
    centroid = distribution @ f
    dist = f-centroid[:, None]
    var = (distribution*dist**2).sum(1)
    bandwidth = np.sqrt(var)
    entropy = -np.sum(distribution*np.log(np.maximum(distribution, EPS)), axis=1)/np.log(64)
    kurtosis = ratio((distribution*dist**4).sum(1), var**2)
    bands = [distribution[:, RHYTHM_BANDS == i].sum(1) for i in range(4)]
    frames = np.column_stack((centroid, bandwidth, ratio(bandwidth, centroid), entropy, kurtosis, *bands))
    x = energy-energy.mean()
    autocorr = signal.correlate(x, x, mode='full', method='fft')[len(x)-1:]
    autocorr = ratio(autocorr, autocorr[0])
    grid = np.round(np.arange(.2, 6.0001, .2)*RATE).astype(int)
    peaks, _ = signal.find_peaks(autocorr[grid[0]-1:grid[-1]+2])
    peaks = peaks+grid[0]-1
    peaks = peaks[autocorr[peaks] > 0]
    order = peaks[np.argsort(-autocorr[peaks], kind='stable')[:2]]
    peak_features = np.zeros((2, 2))
    peak_features[:len(order)] = np.column_stack((autocorr[order], order/RATE))
    periodicity = 0.
    if order.size:
        spectrum = np.abs(fft.rfft(x*np.hanning(len(x))))**2
        spectrum[0] = 0.
        frequencies = fft.rfftfreq(len(x), 1/RATE)
        harmonic = np.arange(1, 4)*RATE/order[0]
        in_peak = (np.abs(frequencies[:, None]-harmonic) <= RATE/len(x)).any(axis=1)
        periodicity = float(ratio(spectrum[in_peak].sum(), spectrum.sum()))
    return frames, np.r_[autocorr[grid], peak_features.ravel(), periodicity]


def summarize(x):
    return np.concatenate((x.mean(0), x.std(0), np.quantile(x, (.25,.5,.75), axis=0).ravel(),
                           *(part.mean(0) for part in np.array_split(x, 4))))


def features(p):
    p = p.astype(np.float64)
    lin = p[:, BAND] @ LINEAR
    log = p[:, BAND] @ LOG
    fm = mellin(np.log1p(log))
    low = LOG_FREQ <= 5
    mellin_full = np.column_stack((fm, np.log1p(log.sum(1)),
                                   ratio(log[:, low] @ LOG_FREQ[low], log[:, low].sum(1))/5))
    scat_input = np.column_stack((p.sum(1), *(p[:, SCAT_BANDS == i].sum(1) for i in range(3))))
    moments, acf = rhythm(p)
    arrays = dict(zip(NAMES, (np.log1p(lin), np.log1p(log), mellin_full, rasta_features(p),
                              scattering(scat_input), moments)))
    arrays['Z1b_pure'] = fm
    frame, clip = {}, {}
    for name, a in arrays.items():
        frame[name] = (1-FRACTION)*a[HIGH-1]+FRACTION*a[HIGH]
        clip[name] = summarize(a)
    clip['Z4'] = np.r_[clip['Z4'], acf]
    return frame, clip


def transform(power, active, mode='normal'):
    frame_lists, clip_lists = {}, {}
    rng = np.random.default_rng(42)
    for row in active:
        p = power[row]
        if mode == 'time_reverse':
            p = p[::-1]
        # Swapping positive and negative STFT bins was checked before caching.
        frame, clip = features(p)
        if mode == 'recording_frame_shuffle':
            order = rng.permutation(50)
            shuffled = p[rng.permutation(len(p))]
            _, clip = features(shuffled)
            frame = {k:v[order] for k,v in frame.items()}
        for key, value in frame.items():
            frame_lists.setdefault(key, []).append(value)
            clip_lists.setdefault(key, []).append(clip[key])
    def pack(items):
        out = {}
        for name, values in items.items():
            value = np.stack(values)
            if not np.isfinite(value).all():
                raise ValueError(f'Nonfinite features: {name}, {mode}')
            out[name] = np.zeros((810, *value.shape[1:]))
            out[name][active] = value
        return out
    return pack(frame_lists), pack(clip_lists)
