"""Per-axis displacement comparison on archived source-only GraphPose-Fi output."""

import argparse
import json
from pathlib import Path

import numpy as np

from run import FRAMES, ROOMS, SHIFTS

BANDS_MM = ((50, 100), (100, 200), (200, None))
MIN_PAIRS = 100


def differences(x):
    return np.stack([x - np.roll(x, s, axis=1) for s in SHIFTS])


def describe(pred, truth):
    p = differences(pred.mean(2).astype(np.float64)) * 1000
    y = differences(truth.mean(2).astype(np.float64)) * 1000
    temporal_shams = [np.roll(p, shift, axis=2) for shift in SHIFTS]

    def accuracy(d, mask):
        joint = d[mask] * y[mask]
        return float(100*np.mean((joint > 0)+.5*(joint == 0)))

    result = {}
    for axis, name in enumerate('XYZ'):
        for low, high in BANDS_MM:
            mask = np.zeros(y.shape, dtype=bool)
            ay = np.abs(y[..., axis])
            mask[..., axis] = (ay >= low) & (ay < high if high is not None else np.ones_like(ay, dtype=bool))
            count = int(mask.sum())
            row = dict(pairs=count)
            if count >= MIN_PAIRS:
                raw = accuracy(p, mask)
                wrong = [accuracy(other, mask) for other in temporal_shams]
                fit = y[mask]
                value = p[mask]
                row.update(aligned_pct=raw, shifted_pct=wrong, gap_pp=raw-max(wrong),
                           slope=float(np.dot(value, fit)/np.dot(fit, fit)),
                           pred_to_truth_rms=float(np.linalg.norm(value)/np.linalg.norm(fit)))
            result[f'{name}_{low}_{high or "inf"}'] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    cells = []
    report = dict(frames=FRAMES, min_pairs=MIN_PAIRS, shifts=SHIFTS, bands_mm=BANDS_MM, seeds={})
    for seed in (42, 43, 44):
        with np.load(Path(__file__).with_name(f'graph_source_{seed}.npz'), allow_pickle=False) as a:
            p, y, ids = a['predictions'], a['truth'], a['ids']
        if p.shape != y.shape or p.shape != (162, len(FRAMES), 17, 3) or set(ids[:, 0]) != set(ROOMS):
            raise ValueError('not a source-only GraphPose-Fi audit archive')
        result = {}
        for name, col in [('by_room', 0), ('by_subject', 1)]:
            result[name] = {value: describe(p[ids[:, col] == value], y[ids[:, col] == value])
                            for value in np.unique(ids[:, col])}
        cells.extend(result['by_room'].values())
        report['seeds'][str(seed)] = result
    summary = {}
    for key in cells[0]:
        valid = [c[key] for c in cells if 'aligned_pct' in c[key]]
        summary[key] = dict(valid=len(valid), passed=sum(c['aligned_pct'] >= 60 and c['gap_pp'] >= 5 for c in valid),
                            aligned_pct=float(np.mean([c['aligned_pct'] for c in valid])),
                            gap_pp=float(np.mean([c['gap_pp'] for c in valid])),
                            slope=float(np.mean([c['slope'] for c in valid])))
    report['nine_cell_summary'] = summary
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
