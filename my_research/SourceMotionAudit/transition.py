'''Separate unsigned motion from signed pose at successive representation stages.'''

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d

from readout import ALPHAS, calibration_split, center, normal_equations, solve, transform
from run import ROOMS, ROOT, load_source, metafi

WINDOW = 11
OFFSETS = (1, 5, 9)
SHIFTS = (5, 8, 13, 19)
STAGES = ('cache_input', 'first_block', 'head_input')
SIGNED_GATE_PCT = 2.0


def temporal_features(windows):
    '''[window, samples, features] -> an odd and an even transition feature.'''
    midpoint = windows.mean(axis=1)
    odd = np.diff(midpoint, axis=0)
    variation = np.abs(np.diff(windows, axis=1)).mean(axis=1)
    even = np.concatenate((np.abs(odd), (variation[1:] + variation[:-1]) / 2), axis=-1)
    return odd, even


def pose_targets(truth):
    mean = truth.reshape(-1, WINDOW, 17, 3).mean(axis=1)
    signed = np.diff(mean - mean.mean(axis=1, keepdims=True), axis=0)
    sq = np.square(signed).sum(axis=-1)
    groups = (slice(1, 7), slice(7, 11), slice(11, 17), slice(0, 17))
    amount = np.stack([np.log1p(np.sqrt(sq[:, g].mean(axis=-1)) / .02) for g in groups], axis=-1)
    return signed.reshape(len(signed), -1), amount


@torch.inference_mode()
def extract(model, ds):
    keys, truth = [], []
    captured = {'first_block': [], 'head_input': []}
    paired = {s: [[], []] for s in STAGES}
    legacy = []
    inds = [i + k for i in range(0, 297, WINDOW) for k in OFFSETS]

    def block_hook(_mod, _args, out):
        captured['first_block'].append(adaptive_avg_pool2d(out, (8, 3)).flatten(1).cpu().numpy())

    def head_hook(_mod, args):
        captured['head_input'].append(args[0].cpu().numpy())

    handles = [model.skunit1.register_forward_hook(block_hook),
               model.regression.fc1.register_forward_pre_hook(head_hook)]
    try:
        for n, (room, subject, action, path) in enumerate(ds.sequences, 1):
            csi, gt = metafi._cached_action(str(path), ds.cache_root)
            vals = np.log(np.maximum(csi[:, 0], 1e-6))
            # Replicate the positive-control feature family on dense cached inputs.
            lagged = vals[np.minimum(np.arange(297) + 4, 296)].reshape(-1, WINDOW, 3, 114, 10).mean(axis=-1)
            j = np.abs(np.diff(lagged.mean(axis=1), axis=0))
            v = np.abs(lagged[:, 4:] - lagged[:, :-4]).mean(axis=1)
            legacy.append(np.log1p(np.concatenate((j.reshape(len(j), -1), ((v[1:]+v[:-1])/2).reshape(len(j), -1)), axis=-1)))
            x = torch.as_tensor(csi[inds], device='cuda', dtype=torch.float32)
            for b in x.split(32):
                model(b)
            for stage in STAGES:
                feat = vals[inds] if stage == 'cache_input' else np.concatenate(captured[stage])
                odd, even = temporal_features(feat.reshape(-1, len(OFFSETS), int(np.prod(feat.shape[1:]))))
                paired[stage][0].append(odd)
                paired[stage][1].append(even)
            for record in captured.values():
                record.clear()
            keys.append((room, subject, action))
            truth.append(pose_targets(gt))
            if n % 162 == 0:
                print(f'extracted {n}/{len(ds.sequences)}', flush=True)
    finally:
        for handle in handles:
            handle.remove()
    targets = [center(np.stack(t)).astype(np.float64) for t in zip(*truth)]
    return keys, paired, legacy, targets


def metrics(y, aligned, controls):
    baseline = np.square(y).mean()
    paired = np.square(aligned - y).mean()
    shifted = np.mean([np.square(c - y).mean() for c in controls])
    return dict(clips=len(y), skill_pct=float(100*(baseline-paired)/baseline),
                vs_mismatch_pct=float(100*(shifted-paired)/baseline),
                mismatch_skill_pct=float(100*(baseline-shifted)/baseline))


def evaluate(features, target, keys, masks, seed, unsigned):
    inner, cal, fit, test = masks
    features = center(np.stack(features))
    if unsigned:
        # Equalize the four regional amount targets using source-fitting scale only.
        y = target / np.maximum(target[inner].std(axis=(0, 1)), 1e-8)
    else:
        y = target
    x, val_x = transform(features, inner, cal, seed)
    g, c = normal_equations(x, y[inner])
    val_y = y[cal].reshape(len(val_x), -1)
    choices = [float(np.square(val_x @ solve(g, c, a) - val_y).mean()) for a in ALPHAS]
    alpha = ALPHAS[int(np.argmin(choices))]
    x, test_x = transform(features, fit, test, seed)
    g, c = normal_equations(x, y[fit])

    def pred(cov):
        return (test_x @ solve(g, cov, alpha)).reshape(y[test].shape)

    prediction = pred(c)
    controls = [pred(normal_equations(x, np.roll(y[fit], shift, axis=1))[1]) for shift in SHIFTS]
    ids = np.asarray(keys)[test]

    def by(split):
        return metrics(y[test][split], prediction[split], [w[split] for w in controls])

    return dict(alpha=alpha, pooled=by(slice(None)),
                by_room={r: by(ids[:, 0] == r) for r in ROOMS},
                by_subject={s: by(ids[:, 1] == s) for s in sorted(set(ids[:, 1]))})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seeds', nargs='+', type=int, choices=(42, 43, 44), default=(42, 43, 44))
    args = cli.parse_args()
    torch.set_num_threads(4)
    output = Path(__file__).with_name('transition_' + '_'.join(map(str, args.seeds)) + '.json')
    report = dict(window=WINDOW, offsets=OFFSETS, shifts=SHIFTS, signed_gate_pct=SIGNED_GATE_PCT, seeds={})
    for seed in args.seeds:
        print(f'seed={seed}', flush=True)
        model, val, info = load_source(seed)
        train = set(json.loads((ROOT / info['manifest']).read_text(encoding='utf-8'))['train_subjects'])
        ds = metafi.MMFiWifiFrames(ROOT.parents[1] / 'my_dataset', ROOMS, sorted(train | set(val)),
                                   cache_root=ROOT / 'csi_cache')
        expected = {(s, a) for s in train | set(val) for a in metafi.ALL_ACTIONS}
        if len(ds.sequences) != len(expected) or {(s, a) for _, s, a, _ in ds.sequences} != expected:
            raise ValueError('incomplete source clip inventory')
        keys, paired, legacy, y = extract(model, ds)
        masks = calibration_split(keys, train)
        info['stages'] = {}
        for stage in STAGES:
            odd, even = paired.pop(stage)
            info['stages'][stage] = dict(signed=evaluate(odd, y[0], keys, masks, seed, unsigned=False),
                unsigned=evaluate(even, y[1], keys, masks, seed, unsigned=True))
        info['legacy_unsigned_control'] = evaluate(legacy, y[1], keys, masks, seed, unsigned=True)
        report['seeds'][str(seed)] = info
        print({s: {t: r['pooled'] for t, r in pair.items()} for s, pair in info['stages'].items()}, flush=True)
        print('legacy', info['legacy_unsigned_control']['pooled'], flush=True)
        stage_path = output.with_suffix('.tmp')
        stage_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        stage_path.replace(output)


if __name__ == '__main__':
    main()
