'''Test whether frozen regression-head activations retain frame-specific pose.'''

import json
from pathlib import Path

import numpy as np
import torch

from run import FRAMES, ROOMS, ROOT, SHIFTS, load_source, metafi, score

STAGES = ('head_input', 'before_gate', 'after_gate')
ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
RANK = 64


def center(x):
    d = x - x[:, :1]
    return d - d.mean(axis=1, keepdims=True)


def calibration_split(ids, train_subjects):
    calibration = set()
    for room in ROOMS:
        members = sorted({s for r, s, _ in ids if r == room and s in train_subjects})
        if len(members) < 2:
            raise ValueError(f'not enough fitting subjects in {room}')
        calibration.add(members[0])
    fit = np.array([s in train_subjects for _, s, _ in ids])
    cal = np.array([s in calibration for _, s, _ in ids])
    return fit & ~cal, cal, fit, ~fit


def transform(features, fit, test, seed):
    # For the wide head input only, compress with a fit-only, seeded PCA.
    a = torch.as_tensor(features[fit].reshape(-1, features.shape[-1]), device='cuda')
    b = torch.as_tensor(features[test].reshape(-1, features.shape[-1]), device='cuda')
    if a.shape[-1] > RANK:
        torch.manual_seed(seed)
        _, _, axes = torch.pca_lowrank(a, q=RANK + 8, center=False, niter=3)
        a, b = a @ axes[:, :RANK], b @ axes[:, :RANK]
    mean = a.mean(dim=0)
    scale = a.std(dim=0, correction=0).clamp_min(1e-7)
    return ((a - mean) / scale).double().cpu().numpy(), ((b - mean) / scale).double().cpu().numpy()


def normal_equations(x, y):
    y = y.reshape(len(x), -1)
    return (x.T @ x) / len(x), (x.T @ y) / len(x)


def solve(gram, covariance, alpha):
    return np.linalg.solve(gram + alpha * np.eye(len(gram)), covariance)


def component(x, name):
    centroid = x.mean(axis=-2, keepdims=True)
    return {'absolute': x, 'centroid': centroid, 'articulation': x - centroid}[name]


def paired_scores(truth, pred, wrong):
    result = {}
    for name in ('absolute', 'centroid', 'articulation'):
        y, p = component(truth, name), component(pred, name)
        target = np.square(y).mean()
        paired = np.square(p-y).mean()
        null = np.mean([np.square(component(w, name)-y).mean() for w in wrong])
        result[name] = dict(skill_pct=float(100*(target-paired)/target),
                            advantage_over_wrong_fit_pct=float(100*(null-paired)/target),
                            wrong_skill_pct=float(100*(target-null)/target),
                            oracle_10pct_skill_pct=float(100*(target-np.square(0.1*y-y).mean())/target))
    return result


@torch.inference_mode()
def extract(model, train, val):
    ds = metafi.MMFiWifiFrames(ROOT.parents[1] / 'my_dataset', ROOMS, sorted(set(train) | set(val)),
                               cache_root=ROOT / 'csi_cache', frame_indices=FRAMES)
    expected = {(s, a) for s in set(train) | set(val) for a in metafi.ALL_ACTIONS}
    if len(ds.sequences) != len(expected) or {(s, a) for _, s, a, _ in ds.sequences} != expected:
        raise ValueError('incomplete source clip inventory')
    features = {k: [] for k in STAGES}
    captured = {k: [] for k in STAGES}

    def capture_input(_mod, args):
        captured['head_input'].append(args[0].cpu().numpy())

    def capture_gate(_mod, _args, out):
        captured['before_gate'].append(out.cpu().numpy())
        captured['after_gate'].append(out.relu().cpu().numpy())

    handles = [model.regression.fc1.register_forward_pre_hook(capture_input),
               model.regression.bn.register_forward_hook(capture_gate)]
    ids, truths, means = [], [], []
    try:
        for i, (room, subject, action, path) in enumerate(ds.sequences, 1):
            csi, truth = metafi._cached_action(str(path), ds.cache_root)
            x = torch.as_tensor(csi[FRAMES], device='cuda', dtype=torch.float32)
            preds = torch.cat([model(b)[0] for b in x.split(32)])
            means.append(preds.mean(0).cpu().numpy())
            truths.append(truth[FRAMES])
            ids.append((room, subject, action))
            for k in STAGES:
                features[k].append(np.concatenate(captured[k]))
                captured[k].clear()
            if i % 162 == 0:
                print(f'extracted {i}/{len(ds.sequences)}', flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return ids, {k: center(np.stack(v)) for k, v in features.items()}, np.stack(truths), np.stack(means)


def probe(features, truth, means, ids, masks, seed):
    inner, cal, fit, val = masks
    target = center(truth.astype(np.float64))
    x, cal_x = transform(features, inner, cal, seed)
    gram, cov = normal_equations(x, target[inner])
    cal_y = target[cal].reshape(len(cal_x), -1)
    errors = [float(np.square(cal_x @ solve(gram, cov, a) - cal_y).mean()) for a in ALPHAS]
    alpha = ALPHAS[int(np.argmin(errors))]
    x, eval_x = transform(features, fit, val, seed)
    gram, cov = normal_equations(x, target[fit])
    y = target[val]
    predict = lambda c: (eval_x @ solve(gram, c, alpha)).reshape(y.shape)
    pred = predict(cov)
    wrong = [predict(normal_equations(x, np.roll(target[fit], shift, axis=1))[1]) for shift in SHIFTS]

    def summarize(index):
        p, gt = pred[index], truth[val][index]
        anchor = means[val][index, None]
        absolute = [score(a + v, t) for a, v, t in zip(anchor, p, gt)]
        base = float(np.linalg.norm(anchor - gt, axis=-1).mean() * 1000)
        return dict(clips=len(p), **paired_scores(y[index], p, [w[index] for w in wrong]),
                    frozen_anchor_mpjpe_mm=base,
                    anchored_mpjpe_mm=float(np.mean([r['mpjpe_mm'] for r in absolute])),
                    anchored_pa_mpjpe_mm=float(np.mean([r['pa_mpjpe_mm'] for r in absolute])))

    labels = np.asarray(ids)[val]
    return dict(alpha=alpha, inner_artifact_mse_by_alpha=errors, pooled=summarize(slice(None)),
                by_room={r: summarize(labels[:, 0] == r) for r in ROOMS},
                by_subject={s: summarize(labels[:, 1] == s) for s in sorted(set(labels[:, 1]))})


def main():
    torch.set_num_threads(4)
    report = dict(frames=FRAMES, shifted_fit_offsets=SHIFTS, alphas=ALPHAS, max_rank=RANK, seeds={})
    output = Path(__file__).with_name('readout_42_43_44.json')
    for seed in (42, 43, 44):
        print(f'seed {seed}', flush=True)
        model, val, info = load_source(seed)
        train = set(json.loads((ROOT / info['manifest']).read_text(encoding='utf-8'))['train_subjects'])
        ids, feats, truth, means = extract(model, train, val)
        masks = calibration_split(ids, train)
        info['calibration_subjects'] = sorted({s for (_, s, _), c in zip(ids, masks[1]) if c})
        info['stages'] = {k: probe(feats.pop(k), truth, means, ids, masks, seed) for k in STAGES}
        report['seeds'][str(seed)] = info
        print({k: v['pooled']['articulation'] for k, v in info['stages'].items()}, flush=True)
        temp = output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        temp.replace(output)


if __name__ == '__main__':
    main()
