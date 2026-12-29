"""Build the Step 12 recording-local cache from allowlisted raw recordings."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.DopplerPhysicalAudit.audit import DATASET_ROOT, read_recording
from my_method.ComplexSpatialProbe.probe import TARGET_FRAMES, STATIC, complex_spectrum, features
from my_method.StructuralInvarianceProbe.probe import FEATURES, cosine_ssm

ROOMS = ('E01', 'E02', 'E03')
PEOPLE = {r: tuple(f'S{i:02d}' for i in range(1 + 10*j, 11 + 10*j)) for j, r in enumerate(ROOMS)}
ACTIONS = tuple(f'A{i:02d}' for i in range(1, 28))
KEYS = tuple((r, s, a) for r in ROOMS for s in PEOPLE[r] for a in ACTIONS)
CACHE = HERE / 'ssm_cache'
VERSION = 'ssm-v1'
LAGS = (0, 4)
T = len(TARGET_FRAMES)
SHAPES = {**{f'ssm_lag{k}': (4, T, T) for k in LAGS},
          **{f'env_lag{k}': (T, 5) for k in LAGS}, 'y_rel': (T, 16, 3), 'y_root_dyn': (T, 3)}


def validate_key(key):
    room, person, action = key
    if person not in PEOPLE.get(room, ()) or action not in ACTIONS:
        raise ValueError(f'Outside E01–E03 allowlist: {key}')


def split_fold(held):
    if held not in ROOMS:
        raise ValueError(held)
    sources = [PEOPLE[r] for r in ROOMS if r != held]
    return dict(fit=tuple(s for p in sources for s in p[:8]),
                select=tuple(s for p in sources for s in p[8:]), held=PEOPLE[held])


def envelope(d):
    if d.shape[1:] != (3, 114, 32) or not np.iscomplexobj(d):
        raise ValueError('Expected complex [T,3,114,32]')
    power = np.abs(d.astype(np.complex128))**2
    paired = power[..., :16][..., ::-1] + power[..., 16:]
    bands = paired.reshape(*paired.shape[:-1], 4, 4).sum(-1).mean((1, 2))
    return np.log1p(np.column_stack((bands.sum(-1), bands))).astype(np.float32)


def build_ssm(blocks):
    return np.stack([cosine_ssm(blocks[f], f == 'feat_combined') for f in FEATURES]).astype(np.float32)


def cache_path(cache, key):
    validate_key(key)
    r, s, a = key
    return cache / r / s / f'{a}.npz'


def load_record(cache, key, source=None):
    path = cache_path(cache, key)
    with np.load(path, allow_pickle=False) as z:
        if (z['version'].item() != VERSION or tuple(z['key']) != key
                or (source is not None and z['source'].item() != str(source))):
            raise ValueError(f'Invalid cache metadata: {path}')
        data = {name: z[name] for name in SHAPES}
    for name, arr in data.items():
        if arr.shape != SHAPES[name] or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f'Invalid {name} in {path}')
    return data


def build_record(root, cache, key):
    path = cache_path(cache, key)
    if path.exists():
        load_record(cache, key, root)
        return False
    recording = root.joinpath(*key)
    if recording.resolve() != recording or (recording / 'wifi-csi').resolve() != recording / 'wifi-csi':
        raise ValueError(f'Redirected raw path: {key}')
    _, conj, gt = read_recording(root, key)
    if gt.shape != (297, 17, 3) or not np.isfinite(gt).all():
        raise ValueError(f'Invalid labels: {key}')
    gt = gt.astype(np.float64)
    target = gt[TARGET_FRAMES]
    data = dict(y_rel=(target[:, 1:] - target[:, :1]).astype(np.float32),
                y_root_dyn=(target[:, 0] - gt[:, 0].mean(0)).astype(np.float32))
    for lag in LAGS:
        d = complex_spectrum(conj, lag)
        data[f'ssm_lag{lag}'] = build_ssm(features(d))
        data[f'env_lag{lag}'] = envelope(d)
    if any(not np.isfinite(a).all() for a in data.values()):
        raise ValueError(f'Nonfinite cache data: {key}')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        np.savez(handle, **data, version=VERSION, source=str(root), key=key)
    tmp.replace(path)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--cache', type=Path, default=CACHE)
    args = parser.parse_args()
    root = args.dataset_root.resolve(strict=True)
    start = time.perf_counter()
    built = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, fresh in enumerate(pool.map(lambda key: build_record(root, args.cache, key), KEYS), 1):
            built += fresh
            if i % 54 == 0:
                print(f'Cache {i}/{len(KEYS)} ({built} new)', flush=True)
    size = sum(cache_path(args.cache, key).stat().st_size for key in KEYS)
    if size >= 150_000_000:
        raise ValueError(f'Cache exceeds 150 MB: {size} bytes')
    print(f'Validated {len(KEYS)} recordings, {size/1e6:.2f} MB, {time.perf_counter()-start:.1f} s', flush=True)


if __name__ == '__main__':
    main()
