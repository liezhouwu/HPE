"""Step 6: source-only aligned Doppler screen, with recording-local raw reads."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import random
import sys

import numpy as np
from scipy import fft
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.AlignedDopplerScreen.model import TemporalDetrendPose
from my_method.DopplerPhysicalAudit.audit import DATASET_ROOT, PACKETS, read_recording, recording_keys
from my_method.TemporalDetrendScreen.screen import ROOMS, SOURCE_SUBJECTS, ALL_ACTIONS, split_fold, metrics

TARGET_FRAMES = np.linspace(10, 285, 50, dtype=int)
ARMS = ('conj_lag0', 'conj_lag4', 'amp_lag4')
BASELINES = ('constant_mean', 'constant_geom_median')
CONTROLS = ('doppler_flip', 'recording_frame_shuffle')
EPOCHS, BATCH, LR, EPS = 12, 128, 1e-3, 1e-6
SPEC_SHAPE = (50, 3, 114, 32)
CACHE_VERSION = 'aligned-doppler-64-v1'
HANN = np.hanning(64).astype(np.float32)
DYN = 'recording_dynamic_recovery_pct'


def window_indices(lag):
    if lag not in (0, 4):
        raise ValueError('Only CSI offsets 0 and +4 are allowed')
    return (10 * (TARGET_FRAMES + lag) + 5)[:, None] + np.arange(-32, 32)


def spectrum(seq, lag):
    if seq.shape != (3, 114, PACKETS):
        raise ValueError('Spectrum input must contain exactly one 2970-packet recording')
    windows = np.ascontiguousarray(seq[..., window_indices(lag)])
    windows -= windows.mean(axis=-1, keepdims=True)
    windows *= HANN
    if np.iscomplexobj(seq):
        spec = fft.fftshift(fft.fft(windows, axis=-1, workers=1), axes=-1)
        spec = np.concatenate((spec[..., 16:32], spec[..., 33:49]), axis=-1)
    else:
        spec = fft.rfft(windows, axis=-1, workers=1)[..., 1:33]
    return np.ascontiguousarray(np.log1p(np.abs(spec)).transpose(2, 0, 1, 3), dtype=np.float32)


def cache_path(cache, key):
    room, subject, action = key
    if room not in ROOMS or subject not in SOURCE_SUBJECTS or action not in ALL_ACTIONS or not key in recording_keys((subject,)):
        raise ValueError(f'Invalid source recording {key}')
    return cache / room / subject / f'{action}.npz'


def cache_recording(root, cache, key):
    path = cache_path(cache, key)
    source = str(root)
    if path.is_file():
        with np.load(path, allow_pickle=False) as old:
            if old['version'].item() != CACHE_VERSION or old['source'].item() != source or tuple(old['key']) != key:
                raise ValueError(f'Stale cache at {path}; choose a fresh --spectra-root')
        return False
    amp, conj, gt = read_recording(root, key)
    if gt.shape != (297, 17, 3) or not np.isfinite(gt).all():
        raise ValueError(f'Invalid labels: {key}')
    gt = gt[TARGET_FRAMES].astype(np.float32)
    data = dict(conj_lag0=spectrum(conj, 0), conj_lag4=spectrum(conj, 4), amp_lag4=spectrum(amp, 4),
                y=gt-gt[:, :1], version=CACHE_VERSION, source=source, key=key)
    if any(not np.isfinite(data[k]).all() for k in (*ARMS, 'y')):
        raise ValueError(f'Invalid spectra: {key}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.savez(f, **data)
    temporary.replace(path)
    return True


def load_split(cache, subjects, arm):
    keys = recording_keys(subjects)
    x = np.empty((len(keys), *SPEC_SHAPE), dtype=np.float32)
    y = np.empty((len(keys), 50, 17, 3), dtype=np.float32)
    for i, key in enumerate(keys):
        with np.load(cache_path(cache, key), allow_pickle=False) as item:
            x[i], y[i] = item[arm], item['y']
    return {'x': torch.from_numpy(x), 'y': torch.from_numpy(y), 'keys': keys}


def labels(cache, subjects):
    rows = []
    for key in recording_keys(subjects):
        with np.load(cache_path(cache, key), allow_pickle=False) as item:
            rows.append(item['y'])
    return np.stack(rows)


def geometric_median(samples, tol=1e-6, max_iter=200):
    """Modified Weiszfeld per joint, including iterates coinciding with samples."""
    samples = np.asarray(samples, dtype=np.float64).reshape(-1, 17, 3)
    pose = samples.mean(axis=0)
    for _ in range(max_iter):
        delta = samples - pose
        distances = np.linalg.norm(delta, axis=-1)
        nonzero = distances > np.finfo(np.float64).eps
        weights = np.divide(1., distances, out=np.zeros_like(distances), where=nonzero)
        total = weights.sum(axis=0)
        grad = (weights[..., None] * delta).sum(axis=0)
        grad_norm = np.linalg.norm(grad, axis=-1)
        hits = (~nonzero).sum(axis=0)
        factor = 1 - np.divide(hits, grad_norm, out=np.ones_like(grad_norm), where=grad_norm > 0).clip(0, 1)
        move = np.divide(grad, total[:, None], out=np.zeros_like(grad), where=total[:, None] > 0) * factor[:, None]
        pose += move
        if np.linalg.norm(move, axis=-1).max() <= tol:
            break
    return pose.astype(np.float32)


def fit_scale(fit_x):
    flat = fit_x.numpy().reshape(-1, *SPEC_SHAPE[1:])
    totals, squares = np.zeros(3), np.zeros(3)
    for start in range(0, len(flat), 256):
        x = flat[start:start+256].astype(np.float64)
        totals += x.sum(axis=(0, 2, 3))
        squares += np.square(x).sum(axis=(0, 2, 3))
    count = len(flat)*114*32
    mean = totals/count
    sigma = np.sqrt(np.maximum(squares/count - mean**2, 0))
    return tuple(torch.tensor(v.reshape(1, 3, 1, 1), dtype=torch.float32) for v in (mean, sigma))


def standardize(batch, scale):
    mean, sigma = scale
    return (batch-mean)/(sigma+EPS)


def shuffle_frames(n, seed):
    rng = np.random.default_rng(seed)
    perm = np.stack([rng.permutation(50) for _ in range(n)])
    return torch.from_numpy((np.arange(n)[:, None]*50 + perm).reshape(-1))


@torch.inference_mode()
def predict(model, data, scale, device, mode=None, seed=42):
    model.eval()
    x = data['x'].flatten(0, 1)
    batches = x.split(BATCH) if mode != 'recording_frame_shuffle' else (
        x[i] for i in shuffle_frames(len(data['x']), seed).split(BATCH))
    out = []
    for batch in batches:
        z = standardize(batch.to(device), scale)
        if mode == 'doppler_flip':
            z = torch.flip(z, dims=(-1,))
        out.append(model(z).cpu())
    return torch.cat(out).reshape(len(data['x']), 50, 17, 3).numpy()


def train(fit, select, scale, median, device, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = TemporalDetrendPose().to(device)
    model.mean_pose.copy_(torch.from_numpy(median).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    rng = torch.Generator().manual_seed(seed)
    x, y = fit['x'].flatten(0, 1), fit['y'].flatten(0, 1)
    best, state, history = float('inf'), None, []
    for epoch in range(1, EPOCHS+1):
        model.train()
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(x), generator=rng).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            pred = model(standardize(x[idx].to(device), scale))
            loss = (pred-y[idx].to(device)).norm(dim=-1).mean()
            loss.backward()
            optimizer.step()
            total += loss.detach()*len(idx)
        val = predict(model, select, scale, device)
        score = float(np.linalg.norm(val.astype(np.float64)-select['y'].numpy(), axis=-1).mean()*1000)
        if not np.isfinite(score):
            raise ValueError('Nonfinite validation loss')
        row = dict(epoch=epoch, train_relative_mpjpe_mm=float(total)*1000/len(x), select_relative_mpjpe_mm=score)
        history.append(row)
        print(f'  {epoch:02d}/{EPOCHS} fit={row["train_relative_mpjpe_mm"]:.2f} select={score:.2f}', flush=True)
        if score < best:
            best, best_epoch = score, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, dict(history=history, best_epoch=best_epoch, parameters=sum(p.numel() for p in model.parameters()))


def individual_dynamic(pred, y):
    p, y = np.asarray(pred, dtype=np.float64), np.asarray(y, dtype=np.float64)
    dp, dy = p-p.mean(1, keepdims=True), y-y.mean(1, keepdims=True)
    zero = np.linalg.norm(dy, axis=-1).mean((1, 2))
    err = np.linalg.norm(dp-dy, axis=-1).mean((1, 2))
    return np.divide(100*(zero-err), zero, out=np.zeros_like(zero), where=zero > 0)


def deltas(a, b):
    return {k: a[k]-b[k] for k in a}


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def exploratory_inference(folds):
    # A sampled subject is the unit; repeated select subjects are averaged.
    # These are conditional on the trained folds, not independent seed replicates.
    rows = {}
    for split in ('select', 'held'):
        candidates = [('lag4_vs_zero', 'original', None), ('lag4_vs_lag0', 'original', 'conj_lag0'),
                      ('lag4_vs_amp', 'original', 'amp_lag4')]
        if split == 'held':
            candidates += [(f'lag4_vs_{c}', 'original', c) for c in CONTROLS]
        for label, a, b in candidates:
            by_subject = {}
            for fold in folds.values():
                arms = fold['learning']
                left = arms['conj_lag4']['subject_dynamic'][split][a]
                if b in ARMS:
                    right = arms[b]['subject_dynamic'][split]['original']
                elif b in CONTROLS:
                    right = arms['conj_lag4']['subject_dynamic'][split][b]
                else:
                    right = dict.fromkeys(left, 0.)
                for s, val in left.items():
                    by_subject.setdefault(s, []).append(val-right[s])
            vals = np.array([np.mean(x) for x in by_subject.values()])
            observed = float(vals.mean())
            exact = len(vals) <= 16
            signs = (np.asarray(list(product((-1, 1), repeat=len(vals)))) if exact else
                     np.random.default_rng(42).choice((-1, 1), size=(50000, len(vals))))
            count = np.count_nonzero(np.abs(signs @ vals / len(vals)) >= abs(observed)-1e-10)
            rows[f'{split}/{label}'] = dict(subjects=len(vals), mean_delta_pp=observed,
                                          p=float(count/len(signs) if exact else (count+1)/(len(signs)+1)))
    prev = 0.
    for i, row in enumerate(sorted(rows.values(), key=lambda x: x['p'])):
        prev = max(prev, min(1., (len(rows)-i)*row['p']))
        row['p_holm'] = prev
    return rows


def assess(model, data, scale, device, arm, split, seed):
    result, scores, by_action = {}, {}, None
    y = data['y'].numpy()
    for mode in ('original', *CONTROLS) if split == 'held' else ('original',):
        # Shuffling independent frame inputs is equivalent to permuting their predictions.
        if mode == 'recording_frame_shuffle':
            p = original.reshape(-1, 17, 3)[shuffle_frames(len(y), seed).numpy()].reshape(y.shape)
        else:
            p = predict(model, data, scale, device, None if mode == 'original' else mode, seed)
        if mode == 'original':
            original = p
        result[mode] = metrics(p, y)
        if result[mode]['root_mm'] != 0:
            raise ValueError('Root output must be exactly zero')
        individual = individual_dynamic(p, y)
        keys = data['keys']
        scores[mode] = {s: float(np.mean([v for k, v in zip(keys, individual) if k[1] == s]))
                        for s in dict.fromkeys(k[1] for k in keys)}
        if arm == 'conj_lag4' and mode == 'original':
            by_action = {a: float(np.mean([v for k, v in zip(keys, individual) if k[2] == a])) for a in ALL_ACTIONS}
    return result, scores, by_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--spectra-root', type=Path, default=HERE/'doppler_cache')
    parser.add_argument('--out', type=Path, default=HERE/'screen_42.json')
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cache-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or (args.out.exists() and not args.cache_only):
        parser.error('Provide positive --workers and a fresh output path')
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    src = args.dataset_root.resolve()
    keys = recording_keys(SOURCE_SUBJECTS)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        built = 0
        for i, made in enumerate(pool.map(lambda k: cache_recording(src, args.spectra_root, k), keys), 1):
            built += made
            if i % 27 == 0:
                print(f'Cache {i}/{len(keys)} recordings ({built} new)', flush=True)
    if args.cache_only:
        return
    device = torch.device(args.device)
    report = dict(protocol=dict(seed=args.seed, epochs=EPOCHS, batch_size=BATCH, learning_rate=LR,
                                optimizer='AdamW', rooms=list(ROOMS), target_frames=TARGET_FRAMES.tolist(),
                                window_packets=64, csi_offsets_frames=[0, 4], nominal_packet_hz=100,
                                axes={'conj_bins': list(range(-16, 0))+list(range(1, 17)), 'amp_bins': list(range(1, 33))},
                                source=str(src), raw_recordings=len(keys), uses_csi_cache=False,
                                normalization='fit only, per channel over all samples and spectral positions',
                                epoch_selection='min select relative MPJPE', device=str(device), torch_version=str(torch.__version__)),
                  folds={})
    for room in ROOMS:
        subjects = split_fold(args.seed, room)
        fold = report['folds'][room] = dict(subjects=subjects, baseline={}, learning={})
        y_fit = labels(args.spectra_root, subjects['fit'])
        mean, median = y_fit.astype(np.float64).mean((0, 1)), geometric_median(y_fit)
        for name, pose in zip(BASELINES, (mean, median)):
            row = fold['baseline'][name] = dict(pose=pose.tolist())
            for split in ('select', 'held'):
                y = labels(args.spectra_root, subjects[split])
                row[split] = metrics(np.broadcast_to(pose, y.shape), y)
        for arm in ARMS:
            print(f'{room} {arm}', flush=True)
            fit = load_split(args.spectra_root, subjects['fit'], arm)
            select = load_split(args.spectra_root, subjects['select'], arm)
            moments = fit_scale(fit['x'])
            scale = tuple(x.to(device) for x in moments)
            model, history = train(fit, select, scale, median, device, args.seed)
            del fit
            row = fold['learning'][arm] = dict(**history, scale={'mu': moments[0].tolist(), 'sigma': moments[1].tolist()},
                                               subject_dynamic={}, by_action={})
            for split in ('select', 'held'):
                data = select if split == 'select' else load_split(args.spectra_root, subjects[split], arm)
                res, by_subject, by_action = assess(model, data, scale, device, arm, split, args.seed)
                row[split] = res
                row['subject_dynamic'][split] = by_subject
                if by_action is not None:
                    row['by_action'][split] = by_action
                del data
            del select, model
            print(f'  Dynamic select/held: {row["select"]["original"][DYN]:+.2f}% / {row["held"]["original"][DYN]:+.2f}%', flush=True)
            atomic_write(args.out.with_name(args.out.stem+'_partial.json'), report)
    folds = list(report['folds'].values())
    summary = report['summary'] = {}
    for arm in (*BASELINES, *ARMS):
        summary[arm] = {s: average([f['baseline'][arm][s] if arm in BASELINES else f['learning'][arm][s]['original'] for f in folds])
                        for s in ('select', 'held')}
    report['delta_vs_geom_median'] = {a: {s: deltas(summary[a][s], summary['constant_geom_median'][s])
                                           for s in ('select', 'held')} for a in ARMS}
    report['delta_lag4_vs_controls'] = {a: {s: deltas(summary['conj_lag4'][s], summary[a][s])
                                          for s in ('select', 'held')} for a in ('conj_lag0', 'amp_lag4')}
    report['held_perturbations'] = {a: {c: average([f['learning'][a]['held'][c] for f in folds]) for c in CONTROLS} for a in ARMS}
    report['held_perturbation_deltas'] = {a: {c: deltas(r, summary[a]['held']) for c, r in d.items()}
                                         for a, d in report['held_perturbations'].items()}
    report['conj_lag4_by_action'] = {s: average([f['learning']['conj_lag4']['by_action'][s] for f in folds]) for s in ('select', 'held')}
    report['exploratory_dynamic_inference'] = exploratory_inference(report['folds'])
    atomic_write(args.out, report)
    args.out.with_name(args.out.stem+'_partial.json').unlink(missing_ok=True)
    print(f'Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
