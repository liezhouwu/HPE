"""Cache-only, recording-local aligned Doppler Seq2Seq screen (step 8)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.AlignedDopplerScreen.screen import (
    BASELINES, CACHE_VERSION, EPS, SPEC_SHAPE, TARGET_FRAMES, atomic_write,
    average, cache_path, fit_scale, geometric_median, recording_keys,
)
from my_method.AlignedDopplerSeqScreen.model import AlignedDopplerSeqPose
from my_method.TemporalDetrendScreen.screen import ALL_ACTIONS, ROOMS, metrics, split_fold

CACHE = HERE.parent / 'AlignedDopplerScreen' / 'doppler_cache'
ARMS = ('seq_conj_lag0', 'seq_conj_lag4', 'seq_amp_lag4')
MAIN = 'seq_conj_lag4'
CONTROLS = ('recording_frame_shuffle', 'time_reverse', 'doppler_flip')
REVERSE_REALIGNED = 'time_reverse_output_realigned'
SMALL = ('A02','A03','A07','A08','A11','A13','A14','A17','A18')
ACTION_GROUPS = {'large_18': tuple(a for a in ALL_ACTIONS if a not in SMALL), 'static_root_9': SMALL}
DYN = 'recording_dynamic_recovery_pct'
POOL = 'pooled_dynamic_recovery_pct'
MPJPE = 'relative_mpjpe_mm'
SPLITS = ('select', 'held')
BATCH = 16


def load_cached(cache, subjects, arm=None):
    if arm is not None and arm not in ARMS:
        raise ValueError(f'Unknown arm: {arm}')
    keys = recording_keys(subjects)  # rejects out-of-scope subjects before any I/O
    y = np.empty((len(keys), 50, 17, 3), dtype=np.float32)
    x = np.empty((len(keys), *SPEC_SHAPE), dtype=np.float32) if arm else None
    for i, key in enumerate(keys):
        path = cache_path(cache, key)
        with np.load(path, allow_pickle=False) as item:
            if item['version'].item() != CACHE_VERSION or tuple(item['key']) != key:
                raise ValueError(f'Unexpected cache version or recording ID: {path}')
            target = item['y']
            if target.shape != (50, 17, 3) or not np.isfinite(target).all() or np.any(target[:, 0]):
                raise ValueError(f'Invalid relative target: {path}')
            y[i] = target
            if arm:
                spectrum = item[arm.removeprefix('seq_')]
                if spectrum.shape != SPEC_SHAPE or not np.isfinite(spectrum).all():
                    raise ValueError(f'Invalid spectrum: {path}')
                x[i] = spectrum
    return {'keys': keys, 'x': torch.from_numpy(x) if arm else None, 'y': y}


def fit_only_scale(fit, subjects):
    if fit['keys'] != recording_keys(subjects['fit']):
        raise ValueError('Standardization must receive exactly the current fold fit recordings')
    return fit_scale(fit['x'])


def frame_permutations(n, seed):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(np.stack([rng.permutation(50) for _ in range(n)]))


def run_forward(model, x, mode='original', permutation=None):
    if mode == 'recording_frame_shuffle':
        if permutation is None or tuple(permutation.shape) != tuple(x.shape[:2]):
            raise ValueError('Provide one temporal permutation per recording')
        x = x[torch.arange(len(x), device=x.device)[:, None], permutation.to(x.device)]
    elif mode in ('time_reverse', REVERSE_REALIGNED):
        x = x.flip((1,))
    elif mode == 'doppler_flip':
        x = x.flip((-1,))
    elif mode != 'original':
        raise ValueError(f'Unknown inference mode {mode}')
    out = model(x)
    return out.flip((1,)) if mode == REVERSE_REALIGNED else out


def normalized(x, scale, device):
    mu, sigma = scale
    return (x.to(device) - mu) / (sigma + EPS)


@torch.inference_mode()
def predict(model, data, scale, device, mode='original', seed=42, amp=True):
    model.eval()
    perm = frame_permutations(len(data['x']), seed) if mode == 'recording_frame_shuffle' else None
    parts = []
    for i in range(0, len(data['x']), BATCH):
        x = normalized(data['x'][i:i+BATCH], scale, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            out = run_forward(model, x, mode, None if perm is None else perm[i:i+BATCH])
        parts.append(out.float().cpu())
    return torch.cat(parts).numpy()


def fit_model(fit, select, scale, median, device, seed, epochs, amp):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = AlignedDopplerSeqPose().to(device)
    model.mean_pose.copy_(torch.as_tensor(median, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(seed)
    best, state, history = np.inf, None, []
    y_fit = torch.from_numpy(fit['y'])
    for epoch in range(1, epochs+1):
        started = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(y_fit), generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            x = normalized(fit['x'][idx], scale, device)
            y = y_fit[idx].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                pred = model(x)
            loss = (pred.float() - y).norm(dim=-1).mean()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        val = predict(model, select, scale, device, amp=amp)
        score = dynamic_metrics(val, select['y'])
        entry = dict(epoch=epoch, lr=optimizer.param_groups[0]['lr'],
                     train_relative_mpjpe_mm=float(total)*1000/len(y_fit),
                     select_relative_mpjpe_mm=score[MPJPE], select_dynamic_recovery_pct=score[DYN],
                     select_pooled_dynamic_recovery_pct=score[POOL], seconds=time.perf_counter()-started)
        if not all(np.isfinite(v) for v in entry.values()):
            raise ValueError(f'Nonfinite training history: {entry}')
        history.append(entry)
        print(f'  {epoch:02d}/{epochs} fit={entry["train_relative_mpjpe_mm"]:.2f} '
              f'select={score[MPJPE]:.2f} dyn={score[DYN]:+.2f}% ({entry["seconds"]:.1f}s)', flush=True)
        if score[MPJPE] < best:
            best, best_epoch = score[MPJPE], epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        scheduler.step()
    model.load_state_dict(state)
    return model, dict(history=history, best_epoch=best_epoch,
                       parameters=sum(p.numel() for p in model.parameters()))


def dynamic_metrics(pred, truth):
    p, y = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    dp, dy = p-p.mean(1, keepdims=True), y-y.mean(1, keepdims=True)
    zero = np.linalg.norm(dy, axis=-1).mean((1, 2))
    err = np.linalg.norm(dp-dy, axis=-1).mean((1, 2))
    ratios = np.divide(zero-err, zero, out=np.zeros_like(zero), where=zero > 0)
    return {MPJPE: float(1000*np.linalg.norm(p-y, axis=-1).mean()),
            DYN: float(100*ratios.mean()), POOL: float(100*(zero.sum()-err.sum())/zero.sum()) if zero.sum() else 0.}


def group_metrics(pred, truth, values, groups):
    out = {}
    for name, members in groups.items():
        mask = np.isin(values, members)
        if not mask.any():
            raise ValueError(f'Empty group {name}')
        out[name] = dynamic_metrics(pred[mask], truth[mask])
    return out


def assess(model, data, scale, device, split, seed, amp, deep):
    keys = data['keys']
    truth = data['y']
    people, actions = zip(*[(s, a) for _, s, a in keys])
    subjects = {s: (s,) for s in sorted(set(people))}
    report = {}
    for mode in ('original', *CONTROLS, REVERSE_REALIGNED) if split == 'held' else ('original',):
        pred = predict(model, data, scale, device, mode, seed, amp)
        if np.any(pred[:, :, 0, :]) or not np.isfinite(pred).all():
            raise ValueError(f'Invalid model prediction at {split}/{mode}')
        row = report[mode] = dict(metrics=metrics(pred, truth), by_subject=group_metrics(pred, truth, people, subjects))
        if mode == 'original' and deep:
            row['by_action'] = group_metrics(pred, truth, actions, {a:(a,) for a in ALL_ACTIONS})
            row['action_groups'] = group_metrics(pred, truth, actions, ACTION_GROUPS)
    return report


def baseline(pose, data):
    truth = data['y']
    pred = np.broadcast_to(np.asarray(pose, dtype=np.float64), truth.shape)
    people = [s for _, s, _ in data['keys']]
    return dict(metrics=metrics(pred, truth), by_subject=group_metrics(pred, truth, people,
                {s:(s,) for s in sorted(set(people))}))


def paired(values):
    values = np.asarray(values, dtype=np.float64)
    obs = float(values.mean())
    rng = np.random.default_rng(42)
    n = len(values)
    exact = n <= 16
    if exact:
        from itertools import product
        signs = np.array(list(product((-1, 1), repeat=n)))
    else:
        signs = rng.choice((-1, 1), size=(100000, n))
    hits = np.count_nonzero(np.abs(signs @ values / n) >= abs(obs) - 1e-10)
    return dict(subjects=n, mean_subject_delta=obs, exact=exact,
                permutations=len(signs), p_two_sided=float((hits + (not exact))/(len(signs) + (not exact))))


def summarize(report):
    folds = list(report['folds'].values())
    arms = (*BASELINES, *ARMS)
    def get(f, a, s, mode='original'):
        entry = f['arms'][a][s]
        return entry if a in BASELINES else entry[mode]
    summary = report['summary'] = {a: {s: average([get(f,a,s)['metrics'] for f in folds])
                                           for s in SPLITS} for a in arms}
    def delta(a,b):
        return {k:a[k]-b[k] for k in a}
    references = ('constant_geom_median','seq_conj_lag0','seq_amp_lag4')
    report['main_deltas'] = {a: {s: {'average': delta(summary[MAIN][s], summary[a][s]),
                                   'by_fold': {room:delta(get(f,MAIN,s)['metrics'],get(f,a,s)['metrics'])
                                               for room,f in report['folds'].items()}} for s in SPLITS}
                             for a in references}
    report['held_controls'] = {a:{c:average([get(f,a,'held',c)['metrics'] for f in folds])
                                      for c in (*CONTROLS, REVERSE_REALIGNED)} for a in ARMS}
    report['held_control_deltas'] = {a:{c:delta(m,summary[a]['held']) for c,m in cs.items()}
                                       for a,cs in report['held_controls'].items()}
    for key in ('by_action','action_groups'):
        report[key] = {s:{a:average([get(f,MAIN,s)[key][a] for f in folds])
                           for a in (ALL_ACTIONS if key == 'by_action' else ACTION_GROUPS)} for s in SPLITS}
    report['action_rankings'] = {}
    for s in SPLITS:
        ranked = sorted(report['by_action'][s].items(), key=lambda e:e[1][DYN], reverse=True)
        report['action_rankings'][s] = dict(top5=ranked[:5], bottom5=list(reversed(ranked[-5:])))
    tests = report['paired_inference'] = {}
    for s in SPLITS:
        for metric in (DYN, POOL, MPJPE):
            cases = [(MAIN, 'original', a, 'original') for a in references]
            if s == 'held':
                cases.extend((a,c,a,'original') for a in ARMS for c in (*CONTROLS, REVERSE_REALIGNED))
            for a,c,b,bc in cases:
                pairs = {}
                for f in folds:
                    left, right = get(f,a,s,c)['by_subject'], get(f,b,s,bc)['by_subject']
                    for name in left:
                        pairs.setdefault(name, []).append(left[name][metric]-right[name][metric])
                label = f'{s}/{metric}/{a}:{c}-{b}:{bc}'
                tests[label] = paired([np.mean(v) for v in pairs.values()])
    for split in SPLITS:
        for metric in (DYN, POOL, MPJPE):
            family = [r for k,r in tests.items() if k.startswith(f'{split}/{metric}/')]
            pmax = 0.
            for i,r in enumerate(sorted(family,key=lambda x:x['p_two_sided'])):
                pmax = max(pmax,min(1.,(len(family)-i)*r['p_two_sided']))
                r['p_holm'] = pmax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--out',type=Path,default=HERE/'screen_42.json')
    parser.add_argument('--fp32',action='store_true')
    args = parser.parse_args()
    if args.out.exists() or args.epochs < 1:
        parser.error('use a fresh output path and positive epochs')
    device = torch.device(args.device)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported() and not args.fp32
    started = time.perf_counter()
    partial = args.out.with_name(args.out.stem+'_partial.json')
    report = dict(protocol=dict(seed=42, epochs=args.epochs, batch_size=BATCH, optimizer='AdamW',
                                lr=1e-3, weight_decay=1e-4, scheduler='CosineAnnealingLR',
                                cache=str(CACHE), cache_version=CACHE_VERSION, raw_reads=0,
                                target_frames=TARGET_FRAMES.tolist(), rooms=ROOMS, device=str(device),
                                torch_version=str(torch.__version__), amp_bfloat16=amp,
                                fit_scale='step 6 fit-only channel moments',
                                epoch_selection='minimum select relative MPJPE; fixed training budget',
                                clips_per_fold=dict(fit=432,select=108,held=270), action_groups=ACTION_GROUPS,
                                inference='subject paired two-sided sign flips, balanced single-seed exploratory; Holm within split/metric',
                                time_reverse='inputs reversed; targets unchanged; optional output-realigned companion'), folds={})
    for room in ROOMS:
        subjects = split_fold(42, room)
        fold = report['folds'][room] = dict(subjects=subjects, arms={})
        y_fit = load_cached(CACHE, subjects['fit'])['y']
        poses = [y_fit.astype(np.float64).mean((0,1)), geometric_median(y_fit)]
        labels = {s:load_cached(CACHE,subjects[s]) for s in SPLITS}
        for name,pose in zip(BASELINES,poses):
            fold['arms'][name] = dict(pose=pose.tolist(), **{s:baseline(pose,labels[s]) for s in SPLITS})
        for arm in ARMS:
            print(f'{room} {arm}', flush=True)
            fit = load_cached(CACHE, subjects['fit'], arm)
            select = load_cached(CACHE, subjects['select'], arm)
            moments = fit_only_scale(fit, subjects)
            scale = tuple(x.to(device) for x in moments)
            model, row = fit_model(fit, select, scale, poses[1], device, 42, args.epochs, amp)
            del fit
            row['scale'] = dict(mu=moments[0].flatten().tolist(),sigma=moments[1].flatten().tolist())
            row['select'] = assess(model, select, scale, device, 'select', 42, amp, arm==MAIN)
            del select
            held = load_cached(CACHE, subjects['held'], arm)
            row['held'] = assess(model, held, scale, device, 'held', 42, amp, arm==MAIN)
            del held, model
            fold['arms'][arm] = row
            print(f'  best={row["best_epoch"]} dynamic select/held: '
                  f'{row["select"]["original"]["metrics"][DYN]:+.2f}% / '
                  f'{row["held"]["original"]["metrics"][DYN]:+.2f}%', flush=True)
            atomic_write(partial, report)
    summarize(report)
    report['elapsed_seconds'] = time.perf_counter()-started
    atomic_write(args.out, report)
    partial.unlink(missing_ok=True)
    print(f'Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
