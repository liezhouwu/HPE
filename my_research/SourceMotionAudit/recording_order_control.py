"""Source-only analysis of between-recording placement rank."""

import argparse
import json
from pathlib import Path

import numpy as np

from run import FRAMES, ROOMS, SHIFTS


MINIMUM_MM = 100.0


def analyze(prediction, truth, ids):
    scene, subject, action = ids.T
    prediction = prediction[..., 0].mean(axis=(1, 2), dtype=np.float64)*1000
    truth = truth[..., 0].mean(axis=(1, 2), dtype=np.float64)*1000
    shifted = np.repeat(prediction[None, :], len(SHIFTS), axis=0)
    for person in np.unique(subject):
        orders = np.flatnonzero(subject == person)
        orders = orders[np.argsort(action[orders])]
        if len(orders) != 27 or len(np.unique(action[orders])) != 27:
            raise ValueError('expected 27 distinct actions per subject')
        for row, shift in enumerate(SHIFTS):
            shifted[row, orders] = np.roll(prediction[orders], shift)
    a, b = np.triu_indices(len(ids), 1)
    gap = truth[a]-truth[b]
    eligible = np.abs(gap) >= MINIMUM_MM
    same_room = scene[a] == scene[b]
    same_subject = subject[a] == subject[b]
    same_action = action[a] == action[b]
    out = {}

    def score(p, mask):
        sign = (p[a[mask]]-p[b[mask]])*gap[mask]
        return float(100*np.mean((sign > 0)+.5*(sign == 0)))

    for room in ROOMS:
        includes = (scene[a] == room) | (scene[b] == room)
        comparisons = {'same_subject': same_subject, 'same_room_same_action': same_room & ~same_subject & same_action,
                       'cross_room_same_action': ~same_room & same_action}
        out[room] = {}
        for name, group in comparisons.items():
            mask = includes & group & eligible
            data = dict(pairs=int(mask.sum()))
            if mask.any():
                accuracy = score(prediction, mask)
                wrong = [score(p, mask) for p in shifted]
                difference = prediction[a[mask]]-prediction[b[mask]]
                expected = gap[mask]
                slope = float(np.dot(difference, expected) / np.dot(expected, expected))
                data.update(accuracy=accuracy, wrong=wrong, gain=accuracy-max(wrong), slope=slope)
            out[room][name] = data
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    report = dict(min_gap_mm=MINIMUM_MM, source_frames=FRAMES, seeds={})
    for seed in (42, 43, 44):
        path = Path(__file__).with_name(f'graph_source_{seed}.npz')
        with np.load(path, allow_pickle=False) as a:
            p, y, ids = a['predictions'], a['truth'], a['ids']
        if p.shape != y.shape or p.shape != (162, len(FRAMES), 17, 3) or set(ids[:, 0]) != set(ROOMS):
            raise ValueError(f'invalid source archive {path}')
        report['seeds'][str(seed)] = analyze(p, y, ids)
    cells = [r for seed in report['seeds'].values() for r in seed.values()]
    report['summary'] = {}
    for name in cells[0]:
        available = [c[name] for c in cells if 'accuracy' in c[name]]
        report['summary'][name] = {k: float(np.mean([c[k] for c in available]))
                                   for k in ('accuracy', 'gain', 'slope')}
        report['summary'][name].update(cells=len(available), passed=sum(c['accuracy'] >= 60 and c['gain'] >= 5
                                                                      for c in available))
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
