"""Build Step 13 features from the 50 lag-aligned raw CSI frames per recording."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.SSMDecodeScreen import build_cache as source
from my_method.SSMDecodeScreen.train_eval import atomic_json
from my_method.DopplerPhysicalAudit.audit import frame_signals

CACHE = HERE / 'tta_cache'
VERSION = 'tta-v1'
CSI_FRAMES = source.TARGET_FRAMES + 4
SSM_NAME = 'feat_cross_phase'
SSM_CHANNEL = source.FEATURES.index(SSM_NAME)
SHAPES = {'x': (50, 171), 'energy': (), 'target': (50, 50), 'y': (50, 16, 3)}


def allowed_path(path):
    path = Path(path)
    if any(p.upper() == 'E04' or p.lower() == 'csi_cache' or re.fullmatch(r'S(?:3[1-9]|40)', p, re.I)
           for p in path.parts):
        raise ValueError(f'Forbidden path: {path}')
    return path


def checked_path(root, key, *suffix):
    source.validate_key(key)
    root = allowed_path(root).absolute()
    path = root.joinpath(*key, *suffix)
    if allowed_path(path.resolve()) != path:
        raise ValueError(f'Redirected path: {path}')
    return path


def frame_feature(amp, phase):
    amp, products = frame_signals(amp, phase)
    # The shared cleaner returns 01,12,02; Step 13 specifies 01,02,12.
    a = np.log1p(amp).mean(-1).reshape(3, 19, 6).mean(-1).ravel()
    c = products[[0, 2, 1]].mean(-1).reshape(3, 19, 6).mean(-1).ravel()
    return np.concatenate((a, c.real, c.imag))


def recording_feature(frames):
    dyn = frames.astype(np.float64) - frames.mean(0, dtype=np.float64)
    energy = np.mean(dyn**2)
    return (dyn / (np.sqrt(energy) + 1e-6)).astype(np.float32), np.float32(energy)


def read_record(cache, key, fields=tuple(SHAPES)):
    path = cache_file(cache, key)
    with np.load(path, allow_pickle=False) as z:
        if (z['version'].item() != VERSION or tuple(z['key']) != key
                or not np.array_equal(z['csi_frames'], CSI_FRAMES)
                or not np.array_equal(z['label_frames'], source.TARGET_FRAMES)
                or int(z['ssm_channel']) != SSM_CHANNEL):
            raise ValueError(f'Invalid metadata: {path}')
        data = {k: z[k] for k in fields}
    for k, value in data.items():
        if value.shape != SHAPES[k] or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f'Invalid {k}: {path}')
    return data


def cache_file(cache, key):
    source.validate_key(key)
    path = allowed_path(cache).absolute() / key[0] / key[1] / f'{key[2]}.npz'
    if allowed_path(path.resolve()) != path:
        raise ValueError(f'Redirected cache file: {path}')
    return path


def build_record(root, cache, key):
    out = cache_file(cache, key)
    if out.exists():
        read_record(cache, key)
        return False
    prior = cache_file(source.CACHE, key)
    # Read only the two needed arrays; do not load any cached envelope or root labels.
    with np.load(prior, allow_pickle=False) as z:
        if tuple(z['key']) != key or z['version'].item() != source.VERSION or Path(z['source'].item()) != root:
            raise ValueError(f'Mismatched Step 12 metadata: {prior}')
        y, ssm = z['y_rel'], z['ssm_lag4']
    if y.shape != SHAPES['y'] or ssm.shape != (4, 50, 50) or not (np.isfinite(y).all() and np.isfinite(ssm).all()):
        raise ValueError(f'Mismatched Step 12 frame count or values: {prior}')
    features = []
    for t in CSI_FRAMES:
        path = checked_path(root, key, 'wifi-csi', f'frame{t+1:03d}.mat')
        raw = loadmat(path, variable_names=('CSIamp', 'CSIphase'))
        features.append(frame_feature(raw['CSIamp'], raw['CSIphase']))
    x, energy = recording_feature(np.stack(features))
    tmp = out.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, version=VERSION, key=key, label_frames=source.TARGET_FRAMES, csi_frames=CSI_FRAMES,
                 ssm_channel=SSM_CHANNEL, x=x, energy=energy, target=ssm[SSM_CHANNEL], y=y)
    tmp.replace(out)
    return True


def ridge_check(cache):
    rows = []
    for key in source.KEYS[:81]:
        rec = read_record(cache, key)
        x, y = rec['x'].astype(np.float64), rec['y'].reshape(50, 48).astype(np.float64)
        m, s = x[:35].mean(0), x[:35].std(0).clip(1e-6)
        x = (x - m) / s
        anchor = y[:35].mean(0)
        xfit = x[:35]
        weights = xfit.T @ np.linalg.solve(xfit @ xfit.T + 10 * np.eye(35), y[:35]-anchor)
        pred, gt = (x[35:] @ weights + anchor).reshape(15, 16, 3), y[35:].reshape(15, 16, 3)
        p, g = pred - pred.mean(0), gt - gt.mean(0)
        err, zero = np.linalg.norm(p-g, axis=-1).mean(), np.linalg.norm(g, axis=-1).mean()
        rows.append(dict(key=key, recovery_pct=float(100*(1-err/zero)) if zero > 1e-12 else None,
                         err=float(err), zero=float(zero)))
    valid = [r for r in rows if r['recovery_pct'] is not None]
    recover = float(np.mean([r['recovery_pct'] for r in valid]))
    return dict(alpha=10, fit_frames=35, eval_frames=15, recordings=len(rows),
                recording_recovery_pct=recover, pooled_recovery_pct=100*(1-sum(r['err'] for r in valid)/sum(r['zero'] for r in valid)),
                above_expected_10_pct=recover > 10, records=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset-root', type=Path, default=source.DATASET_ROOT)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    root = allowed_path(allowed_path(args.dataset_root).resolve())
    start = time.perf_counter()
    # Stabilize parent resolution on Windows before concurrent writers run.
    for room, people in source.PEOPLE.items():
        for person in people:
            cache_file(CACHE, (room, person, 'A01')).parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(lambda k: build_record(root, CACHE, k), source.KEYS), 1):
            if i % 90 == 0:
                print(f'Cache {i}/810 ({time.perf_counter()-start:.1f}s)', flush=True)
    check = ridge_check(CACHE)
    atomic_json(CACHE/'cache_meta.json', dict(version=VERSION, recordings=len(source.KEYS), lag=4,
                label_frames=source.TARGET_FRAMES.tolist(), csi_frames=CSI_FRAMES.tolist(),
                ssm_source='ssm_lag4', ssm_channel=SSM_CHANNEL, ssm_name=SSM_NAME,
                dataset_root=str(root), ridge=check))
    print(f"Ridge held-suffix recovery {check['recording_recovery_pct']:+.2f}% (expected > +10%; diagnostic only)", flush=True)


if __name__ == '__main__':
    main()
