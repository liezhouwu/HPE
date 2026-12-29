'''Evaluate source-selected centroid shrinkage on existing GraphPose-Fi E04 predictions.'''

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluate.mmfi_evaluation import evaluate_predictions_mm
from run import ROOT


def gain_from_source(path):
    archive = np.load(path, allow_pickle=False)
    pred = archive['predictions'].astype(np.float64)
    truth = archive['truth'].astype(np.float64)
    p = pred.mean(axis=2)
    y = truth.mean(axis=2)
    d = p - p.mean(axis=1, keepdims=True)
    target = y - p.mean(axis=1, keepdims=True)
    return float(np.clip(np.sum(d * target) / np.maximum(np.sum(d * d), 1e-12), 0, 1))


def transform(pred, gain, smooth=False):
    c = pred.mean(axis=2)
    base = c.mean(axis=1, keepdims=True)
    d = c - base
    if smooth:
        left = np.concatenate((d[:, :1], d[:, :-1]), axis=1)
        right = np.concatenate((d[:, 1:], d[:, -1:]), axis=1)
        d = (left + 2 * d + right) / 4
    return pred - c[:, :, None, :] + (base + gain * d)[:, :, None, :]


def main():
    report = dict(selection='source validation sampled predictions only', seeds={})
    for seed in (42, 43, 44):
        source = ROOT / 'my_method' / 'SourceMotionAudit' / f'graph_source_{seed}.npz'
        if not source.is_file():
            raise FileNotFoundError(source)
        gain = gain_from_source(source)
        e04 = np.load(ROOT / 'GraphPose-Fi' / 'my_work' / 'results' / f'e04_all_seed_{seed}.npz', allow_pickle=False)
        pred = e04['predictions'].astype(np.float64)
        # E04 labels are loaded only after gain selection, for evaluation.
        truth = []
        dataset = ROOT.parents[1] / 'my_dataset'
        for subject in tuple(['S31'] + [f'S{i:02d}' for i in range(32, 41)]):
            scene = f'E{(int(subject[1:]) - 1) // 10 + 1:02d}'
            for action in [f'A{i:02d}' for i in range(1, 28)]:
                truth.append(np.load(dataset / scene / subject / action / 'ground_truth.npy').astype(np.float64))
        truth = np.stack(truth)
        if truth.shape != pred.shape:
            raise ValueError(f'{seed}: prediction/label shape mismatch {pred.shape} vs {truth.shape}')
        methods = {
            'original': pred,
            'constant_centroid': transform(pred, 0.0),
            'source_gain': transform(pred, gain),
            'source_gain_smooth': transform(pred, gain, True),
        }
        scores = {}
        for name, value in methods.items():
            mp, pa = evaluate_predictions_mm(value.reshape(-1, 17, 3), truth.reshape(-1, 17, 3))
            scores[name] = dict(mpjpe_mm=float(mp), pa_mpjpe_mm=float(pa))
        report['seeds'][str(seed)] = dict(source_gain=gain, scores=scores,
                                          source_archive=str(source.relative_to(ROOT)),
                                          target_archive=f'GraphPose-Fi/my_work/results/e04_all_seed_{seed}.npz')
        print(seed, report['seeds'][str(seed)], flush=True)
    out = Path(__file__).with_name('e04_shrink.json')
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
