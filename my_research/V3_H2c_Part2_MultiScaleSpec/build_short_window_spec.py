"""Build the packet-centered 32-bin-FFT counterpart of the frozen 128-packet spectra."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import fft, io

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT / 'gemini'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI / 'V3_H2c_Part2_MultiScaleSpec'
CACHE = OUT / 'e01_e03_spec32_cache.npz'
VERSION = 'h2c-spec32-long-centered-v1'
ROOMS = ('E01', 'E02', 'E03')
KEYS = np.array([(r, f'S{s:02}', f'A{a:02}') for i, r in enumerate(ROOMS)
                 for s in range(10*i+1, 10*i+11) for a in range(1, 28)])
ALLOWED_KEYS = frozenset(map(tuple, KEYS))
PACKETS, NFFT = 2970, 32
LONG_STARTS = np.linspace(0, PACKETS-128, 50).round().astype(int)
STARTS = LONG_STARTS + (128-NFFT)//2
PACKET_INDEX = STARTS[:, None] + np.arange(NFFT)
REQUIRED_FRAMES = np.unique(PACKET_INDEX//10)
FRAME_INDEX = np.searchsorted(REQUIRED_FRAMES, PACKET_INDEX//10)*10 + PACKET_INDEX%10
WINDOW = np.hanning(NFFT)
K = np.arange(1, 17)
PAIRS = ((0, 1), (1, 2), (0, 2))


def folded_power(windows):
    """Input layout [time, link, packet], with one bin per folded frequency."""
    x = np.asarray(windows, dtype=np.complex128)
    z = fft.fft((x-x.mean(-1, keepdims=True))*WINDOW, axis=-1, workers=1)
    p = (np.abs(z[..., K])**2 + np.abs(z[..., -K])**2)/(NFFT*np.dot(WINDOW, WINDOW))
    p[..., -1] *= .5
    return p


def spectrum(amplitude, complex_csi, cross):
    stats = []
    for signal, spread in ((complex_csi, True), (cross, True), (amplitude, False)):
        p = folded_power(signal.reshape(50, 342, NFFT))
        stats.append(np.log1p(p.mean(axis=1)).T)
        if spread:
            stats.append(np.log1p(p.std(axis=1)).T)
    return np.asarray(stats, dtype=np.float32)


def read_recording(key):
    key = tuple(key)
    if key not in ALLOWED_KEYS:
        raise ValueError(f'Outside E01–E03 allowlist: {key}')
    folder = DATA_ROOT.joinpath(*key, 'wifi-csi')
    amp = np.empty((3, 114, len(REQUIRED_FRAMES)*10), np.float32)
    csi = np.empty(amp.shape, np.complex64)
    cross = np.empty_like(csi)
    for i, frame in enumerate(REQUIRED_FRAMES):
        path = folder / f'frame{frame+1:03d}.mat'
        if path.resolve(strict=True) != path:
            raise ValueError(f'Redirected input {path}')
        record = io.loadmat(path, variable_names=('CSIamp', 'CSIphase'))
        a = np.asarray(record['CSIamp'], dtype=np.float32)
        phase = np.asarray(record['CSIphase'], dtype=np.float32)
        if a.shape != (3, 114, 10) or phase.shape != a.shape:
            raise ValueError(f'Invalid CSI shape in {path}')
        finite = np.isfinite(a)
        for sub in np.flatnonzero(~finite.all(axis=(0, 2))):
            slab, valid = a[:, sub, :], finite[:, sub, :]
            slab[~valid] = np.median(slab[valid]) if valid.any() else 0.
        np.maximum(a, 0, out=a)
        valid_phase = np.isfinite(phase)
        h = np.where(valid_phase, a*np.exp(np.complex64(1j)*np.where(valid_phase, phase, 0.)), 0.)
        interval = slice(i*10, (i+1)*10)
        amp[..., interval], csi[..., interval] = a, h
        cross[..., interval] = np.stack([h[j]*h[k].conj() for j, k in PAIRS])
    windows = [x[..., FRAME_INDEX].transpose(2, 0, 1, 3) for x in (amp, csi, cross)]
    grid = spectrum(*windows)
    if not np.isfinite(grid).all():
        raise ValueError(f'Nonfinite spectrum for {key}')
    return grid


def load_cache():
    if CACHE.resolve(strict=True) != CACHE:
        raise ValueError(f'Redirected cache {CACHE}')
    with np.load(CACHE, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['keys'], KEYS)
        np.testing.assert_array_equal(data['starts'], STARTS)
        if data['version'].item() != VERSION or Path(data['dataset_root'].item()) != DATA_ROOT:
            raise ValueError('Short-window cache provenance mismatch')
        grid = data['features']
    if grid.shape != (810, 5, 16, 50) or grid.dtype != np.float32 or not np.isfinite(grid).all():
        raise ValueError('Invalid short-window cache')
    return grid


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=8)
    cli.add_argument('--rebuild', action='store_true')
    args = cli.parse_args()
    if args.workers < 1:
        cli.error('--workers must be positive')
    if OUT.resolve(strict=True) != OUT:
        raise ValueError(f'Redirected output {OUT}')
    if CACHE.exists() and not args.rebuild:
        print(f'Validated existing short-window cache {load_cache().shape}')
        return
    start = perf_counter()
    grid = np.empty((810, 5, 16, 50), np.float32)
    for i, key in enumerate(KEYS[:10]):
        grid[i] = read_recording(key)
    elapsed = perf_counter()-start
    workers = args.workers if elapsed*81 > 180 else 1
    print(f'First 10 clips: {elapsed:.2f}s, serial estimate {elapsed*81:.1f}s, workers={workers}')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, features in enumerate(pool.map(read_recording, KEYS[10:]), 10):
            grid[i] = features
            if (i+1)%100 == 0:
                print(f'{i+1}/810 clips, {perf_counter()-start:.1f}s', flush=True)
    temporary = CACHE.with_suffix('.npz.tmp')
    if temporary.resolve() != temporary or CACHE.resolve() != CACHE:
        raise ValueError('Redirected output cache')
    with temporary.open('wb') as stream:
        np.savez(stream, features=grid, keys=KEYS, starts=STARTS, version=VERSION,
                 dataset_root=str(DATA_ROOT))
    temporary.replace(CACHE)
    print(f'Cache ready {load_cache().shape} in {perf_counter()-start:.2f}s')


if __name__ == '__main__':
    main()
