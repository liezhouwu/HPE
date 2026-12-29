"""Evaluate source GraphPose-Fi timing with same-clip true centroid pairs."""

import argparse
from pathlib import Path
import json

import numpy as np

from run import FRAMES, ROOMS, SHIFTS, score


def pair_accuracy(pred, truth):
    margins = np.stack([np.sum((pred-np.roll(truth, s, axis=1))**2-(pred-truth)**2, axis=-1)
                        for s in SHIFTS])
    return 100*float(np.mean((margins > 0) + 0.5*(margins == 0)))


def pose_pair_accuracy(pred, truth):
    margins = np.stack([np.sum((pred-np.roll(truth, s, axis=1))**2-(pred-truth)**2, axis=(-1, -2))
                        for s in SHIFTS])
    return 100*float(np.mean((margins > 0) + 0.5*(margins == 0)))


def condition(base, dynamic, truth):
    raw = pair_accuracy(base+dynamic, truth)
    fixed = pair_accuracy(base, truth)
    wrong = {str(s): pair_accuracy(base+np.roll(dynamic, s, axis=1), truth) for s in SHIFTS}
    return dict(aligned_pct=raw, constant_pct=fixed, wrong_pct=wrong,
                gain_vs_control_pp=raw-max(fixed, *wrong.values()))


def evaluate(pose, target):
    p, y = pose.mean(2), target.mean(2)
    pm, ym = p.mean(1, keepdims=True), y.mean(1, keepdims=True)
    return dict(pred_anchor=condition(pm, p-pm, y), oracle_anchor=condition(ym, p-pm, y),
                centered_shape_pct=pose_pair_accuracy(pose-p[:, :, None], target-y[:, :, None]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    report = dict(frames=FRAMES, shifts=SHIFTS, seeds={})
    for seed in (42, 43, 44):
        path = Path(__file__).with_name(f'graph_source_{seed}.npz')
        with np.load(path, allow_pickle=False) as archive:
            pred, truth = [archive[k].astype(np.float64) for k in ('predictions', 'truth')]
            ids = archive['ids']
        if (pred.shape != truth.shape or pred.shape != (162, len(FRAMES), 17, 3)
                or not np.isfinite(pred).all() or not np.isfinite(truth).all()
                or set(ids[:, 0]) != set(ROOMS) or len(np.unique(ids, axis=0)) != len(ids)):
            raise ValueError(f'invalid source archive: {path}')
        result = dict(by_room={}, by_subject={})
        for kind, col in [('by_room', 0), ('by_subject', 1)]:
            for item in np.unique(ids[:, col]):
                mask = ids[:, col] == item
                result[kind][item] = evaluate(pred[mask], truth[mask])
        report['seeds'][str(seed)] = result
    rooms = [row for s in report['seeds'].values() for row in s['by_room'].values()]
    report['nine_cell_mean'] = {c: {m: float(np.mean([r[c][m] for r in rooms]))
                                   for m in ('aligned_pct', 'constant_pct', 'gain_vs_control_pp')}
                               for c in ('pred_anchor', 'oracle_anchor')}
    report['nine_cell_mean']['centered_shape_pct'] = float(np.mean([r['centered_shape_pct'] for r in rooms]))
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for seed, row in report['seeds'].items():
        for name, r in row['by_room'].items():
            print(seed, name, *(round(r[c][m], 3) for c in ('pred_anchor', 'oracle_anchor')
                                for m in ('aligned_pct', 'gain_vs_control_pp')))
    print(json.dumps(report['nine_cell_mean'], indent=2))


if __name__ == '__main__':
    main()
