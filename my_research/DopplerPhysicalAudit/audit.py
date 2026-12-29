"""Recording-local MM-Fi packet continuity and motion observability audit."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from scipy import fft, io
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
DATASET_ROOT = HERE.parents[3] / 'my_dataset'
ROOMS = ('E01', 'E02', 'E03')
SUBJECT_ROOM = {f'S{i:02d}': ROOMS[(i - 1) // 10] for i in range(1, 31)}
DEFAULT_SUBJECTS = tuple(f'S{i:02d}' for i in (1, 5, 9, 11, 15, 19, 21, 25, 29))
ACTIONS = tuple(f'A{i:02d}' for i in range(1, 28))
FRAMES, PER_FRAME = 297, 10
PACKETS = FRAMES * PER_FRAME
FRAME_SHAPE = (3, 114, PER_FRAME)
PAIRS = ((0, 1), (1, 2), (0, 2))
CENTERS = np.arange(7, 290)
PACKET_CENTERS = CENTERS * PER_FRAME + PER_FRAME // 2
TARGETS = ('v_rel', 'v_root')
CONTROLS = ('original', 'half_roll', 'reverse')
METHODS = ('spearman', 'pearson')


def recording_keys(subjects):
    subjects = tuple(subjects)
    if (not subjects or len(set(subjects)) != len(subjects)
            or any(s not in SUBJECT_ROOM for s in subjects)):
        raise ValueError('Give distinct subjects from S01 through S30 (E01–E03).')
    return [(SUBJECT_ROOM[s], s, a) for s in sorted(subjects) for a in ACTIONS]


def frame_signals(amp, phase):
    amp = np.array(amp, dtype=np.float32, copy=True)
    phase = np.asarray(phase, dtype=np.float32)
    if amp.shape != FRAME_SHAPE or phase.shape != FRAME_SHAPE:
        raise ValueError(f'Unexpected raw shapes: amp={amp.shape}, phase={phase.shape}')
    if not np.isfinite(phase).all():
        raise ValueError('Nonfinite CSIphase')
    finite = np.isfinite(amp)
    for sub in np.flatnonzero(~finite.all(axis=(0, 2))):
        slab = amp[:, sub, :]
        valid = finite[:, sub, :]
        slab[~valid] = np.median(slab[valid]) if valid.any() else 0.0
    np.maximum(amp, 0, out=amp)
    h = amp * np.exp(np.complex64(1j) * phase)
    conj = np.stack([h[a] * h[b].conj() for a, b in PAIRS])
    if not np.isfinite(conj).all():
        raise ValueError('Nonfinite conjugate product')
    return amp, conj


def read_recording(root, key):
    room, person, action = key
    if SUBJECT_ROOM.get(person) != room or action not in ACTIONS:
        raise ValueError(f'Recording outside allowlist: {key}')
    recording = root.joinpath(*key)
    amp = np.empty((3, 114, PACKETS), np.float32)
    conj = np.empty(amp.shape, np.complex64)
    for t in range(FRAMES):
        path = recording / 'wifi-csi' / f'frame{t + 1:03d}.mat'
        raw = io.loadmat(path, variable_names=('CSIamp', 'CSIphase'))
        try:
            amp[..., t * 10:(t + 1) * 10], conj[..., t * 10:(t + 1) * 10] = frame_signals(raw['CSIamp'], raw['CSIphase'])
        except (KeyError, ValueError) as exc:
            raise ValueError(f'{path}: {exc}') from exc
    gt = np.load(recording / 'ground_truth.npy', allow_pickle=False)
    return amp, conj, gt


def continuity_steps(amp, conj):
    return {
        'dA': np.abs(np.diff(amp, axis=-1)).mean(axis=(0, 1)),
        'dC': np.abs(np.diff(conj, axis=-1)).mean(axis=(0, 1)),
        'dPhi': np.abs(np.angle(conj[..., 1:] * conj[..., :-1].conj())).mean(axis=(0, 1)),
    }


def split_steps(values):
    cross = (np.arange(1, len(values) + 1) % PER_FRAME) == 0
    return values[~cross], values[cross]


def continuity_summary(steps):
    def row(x):
        return dict(n=len(x), median=float(np.median(x)), mean=float(np.mean(x, dtype=np.float64)), p90=float(np.percentile(x, 90)))

    result = {}
    for name, values in steps.items():
        within, cross = zip(*(split_steps(x) for x in values))
        w, c = row(np.concatenate(within)), row(np.concatenate(cross))
        ratios = [float(np.median(b) / np.median(a)) for a, b in zip(within, cross) if np.median(a) > 0]
        result[name] = dict(within_frame=w, cross_boundary=c,
                            ratio=c['median'] / w['median'] if w['median'] > 0 else None,
                            per_recording_ratios=describe(ratios, len(values)))
    return result


def window_indices(n):
    if n not in (64, 128):
        raise ValueError('Expected a 64- or 128-packet window')
    return PACKET_CENTERS[:, None] + np.arange(-n // 2, n // 2)


def rms_diff(seq):
    frame = seq.reshape(*seq.shape[:-1], FRAMES, PER_FRAME).mean(axis=-1)
    return np.sqrt(np.mean(np.abs(frame[..., CENTERS+1] - frame[..., CENTERS-1])**2, axis=(0, 1), dtype=np.float64))


def band_power(seq, n, bands):
    """Average channel powers per window; batch windows to bound memory."""
    indices = window_indices(n)
    hann = np.hanning(n).astype(np.float32)
    is_real = not np.iscomplexobj(seq)
    bins = np.arange(n // 2 + 1) if is_real else np.abs(np.rint(fft.fftfreq(n) * n)).astype(int)
    # Single-sided spectrum with the same summed energy as a two-sided FFT.
    weights = np.ones(len(bins), dtype=np.float32)
    if is_real:
        weights[1:-1] = 2
    masks = {key: (bins >= lo) & (bins <= hi) for key, (lo, hi) in bands.items()}
    result = {key: np.empty(len(indices), dtype=np.float64) for key in bands}
    transform = fft.rfft if is_real else fft.fft
    for start in range(0, len(indices), 32):
        stop = min(start + 32, len(indices))
        # Advanced indices lead the layout; FFT sees a contiguous packet axis.
        window = np.ascontiguousarray(seq[..., indices[start:stop]])
        window -= window.mean(axis=-1, keepdims=True)
        window *= hann
        spectrum = transform(window, axis=-1, workers=1)
        spectrum = (spectrum.real**2 + spectrum.imag**2).mean(axis=(0, 1), dtype=np.float64)
        spectrum *= weights
        for key, mask in masks.items():
            result[key][start:stop] = np.log1p(spectrum[:, mask].sum(axis=-1))
    return result


def features(amp, conj):
    base = 'conj_doppler_100hz'
    return {'amp_diff_10hz': rms_diff(amp), 'conj_diff_10hz': rms_diff(conj),
            **band_power(conj, 64, {base: (2, 32), base+'_low': (2, 10), base+'_high': (11, 31)}),
            **band_power(conj, 128, {base+'_n128': (2, 64)}),
            **band_power(amp, 64, {'amp_doppler_100hz': (2, 32)})}


def speeds(gt):
    gt = np.asarray(gt, dtype=np.float64)
    if gt.shape != (FRAMES, 17, 3) or not np.isfinite(gt).all():
        raise ValueError(f'Invalid ground truth shape or values: {gt.shape}')
    prev, nxt = gt[CENTERS - 1], gt[CENTERS + 1]
    disp = nxt - prev
    root = disp[:, 0]
    rel = (nxt - nxt[:, :1]) - (prev - prev[:, :1])
    return {'v_rel': np.linalg.norm(rel[:, 1:], axis=-1).mean(axis=-1) / 2,
            'v_root': np.linalg.norm(root, axis=-1) / 2}


def correlations(x, y):
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None

    def coefficient(a, b):
        a, b = a - np.mean(a), b - np.mean(b)
        return float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))

    return {'spearman': coefficient(rankdata(x), rankdata(y)), 'pearson': coefficient(x, y)}


def audit_recording(root, key):
    try:
        amp, conj, gt = read_recording(root, key)
        stats, targets = features(amp, conj), speeds(gt)
        conditions = {k: dict(original=y, half_roll=np.roll(y, len(y)//2), reverse=y[::-1]) for k, y in targets.items()}
        coeff = {name: {target: {control: correlations(x, y) for control, y in variants.items()}
                        for target, variants in conditions.items()} for name, x in stats.items()}
        return dict(zip(('room', 'subject', 'action'), key), correlations=coeff), continuity_steps(amp, conj)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'Failed recording: {key}') from exc


def describe(values, total):
    stats = dict(n=len(values), skipped=total-len(values), mean=None, median=None, q25=None, q75=None, iqr=None)
    if len(values):
        q25, median, q75 = (float(x) for x in np.percentile(values, (25, 50, 75)))
        stats.update(mean=float(np.mean(values)), median=median, q25=q25, q75=q75, iqr=q75-q25)
    return stats


def get_coeff(record, feature, target, control, method):
    c = record['correlations'][feature][target][control]
    return None if c is None else c[method]


def summarize(records):
    return {f: {t: {c: {m: describe([x for r in records if (x := get_coeff(r, f, t, c, m)) is not None], len(records))
                        for m in METHODS} for c in CONTROLS}
                for t in TARGETS} for f in records[0]['correlations']}


def compare(records):
    """Paired differences: average over actions within subject before inference."""
    pairs = []
    for target in TARGETS:
        for mode in ('amp', 'conj'):
            doppler, diff = mode+'_doppler_100hz', mode+'_diff_10hz'
            lhs = (doppler, target, 'original')
            pairs += [(lhs, (diff, target, 'original')),
                      *((lhs, (doppler, target, c)) for c in CONTROLS[1:])]
        pairs.append((('conj_doppler_100hz', target, 'original'), ('amp_doppler_100hz', target, 'original')))
    pairs.extend(((f, 'v_rel', 'original'), (f, 'v_root', 'original')) for f in records[0]['correlations'])
    table = {}
    rng = np.random.default_rng(42)
    for left, right in pairs:
        row = table['/'.join(left) + ' minus ' + '/'.join(right)] = {}
        for m in METHODS:
            groups = {}
            for r in records:
                a, b = get_coeff(r, *left, m), get_coeff(r, *right, m)
                if a is not None and b is not None:
                    groups.setdefault(r['subject'], []).append(a-b)
            cluster = np.array([np.mean(g) for g in groups.values()])
            flat = [x for g in groups.values() for x in g]
            stats = row[m] = dict(recording_delta=describe(flat, len(records)), subjects=len(cluster),
                                  subject_mean_delta=None, p_two_sided=None, p_holm=None)
            if len(cluster) < 2:
                continue
            observed = float(cluster.mean())
            if len(cluster) <= 14:
                signs = np.array(list(product((-1, 1), repeat=len(cluster))))
                p = np.mean(np.abs((signs * cluster).mean(axis=1)) >= abs(observed) - 1e-14)
            else:
                signs = rng.choice((-1, 1), size=(20000, len(cluster)))
                p = (1 + np.sum(np.abs((signs * cluster).mean(axis=1)) >= abs(observed) - 1e-14)) / 20001
            stats.update(subject_mean_delta=observed, p_two_sided=float(p))
    for m in METHODS:
        raw = sorted((row[m] for row in table.values() if row[m]['p_two_sided'] is not None), key=lambda s: s['p_two_sided'])
        running = 0.0
        for i, d in enumerate(raw):
            running = max(running, min(1.0, (len(raw)-i)*d['p_two_sided']))
            d['p_holm'] = running
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--subjects', nargs='+', default=DEFAULT_SUBJECTS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path, default=HERE/'doppler_audit_E01_E03.json')
    args = parser.parse_args()
    try:
        keys = recording_keys(args.subjects)
    except ValueError as exc:
        parser.error(str(exc))
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.out.exists():
        parser.error('Use a fresh --out path.')
    stats, steps = [], {}
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for i, (row, increments) in enumerate(executor.map(lambda key: audit_recording(args.dataset_root, key), keys), 1):
            stats.append(row)
            room = steps.setdefault(row['room'], {k: [] for k in increments})
            for k, v in increments.items():
                room[k].append(v)
            if i == 1 or i % 9 == 0 or i == len(keys):
                print(f'{i}/{len(keys)} recordings ({time.perf_counter()-start:.1f}s): '
                      f'{row["room"]}/{row["subject"]}/{row["action"]}', flush=True)
    all_steps = {k: [v for group in steps.values() for v in group[k]] for k in next(iter(steps.values()))}
    seconds = time.perf_counter() - start
    report = dict(protocol=dict(subjects=sorted(args.subjects), rooms=sorted(steps), actions=list(ACTIONS),
                                recordings=len(keys), raw_mat_files=len(keys)*FRAMES, frames=FRAMES,
                                packets_per_frame=PER_FRAME, nominal_packet_hz=100, packet_timestamp_used=False,
                                center_frames=[int(CENTERS[0]), int(CENTERS[-1])],
                                nominal_frame_hz=10, packet_windows=[64, 128], half_roll_frames=len(CENTERS)//2,
                                amp_units='stored CSIamp values; no dB conversion or frame normalization',
                                spectral_power='Hann, mean removed; unnormalized summed FFT powers after averaging channels; log1p',
                                continuity_pooling='within each group, pool steps by type; also summarize recording ratios',
                                correlation_pooling='within recording before equal-recording summary',
                                inference='Two-sided subject-level paired sign flip; exact through 14 subjects, otherwise 20000 draws; Holm per correlation method across all prelisted contrasts; conditional on sampled rooms',
                                uses_csi_cache=False, training=False, seconds=seconds),
                  continuity={**{k: continuity_summary(v) for k, v in steps.items()}, 'global': continuity_summary(all_steps)},
                  global_correlations=summarize(stats),
                  by_room={r: summarize([x for x in stats if x['room'] == r]) for r in steps},
                  by_action={a: summarize([x for x in stats if x['action'] == a]) for a in ACTIONS},
                  paired_contrasts=compare(stats), recordings=stats)
    temp = args.out.with_suffix(args.out.suffix + '.tmp')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(args.out)
    print(f'Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
