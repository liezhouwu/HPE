"""Zero-training signed Doppler audit: stabilized CSI ratios versus conjugate products."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy import fft
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from DopplerPhysicalAudit.audit import (  # noqa: E402
    ACTIONS, DATASET_ROOT, DEFAULT_SUBJECTS, PACKETS, PAIRS, recording_keys,
    frame_signals, SUBJECT_ROOM,
)

FRAMES = 297
TARGET_FRAMES = np.arange(10, 286, dtype=int)
PACKET_CENTERS = TARGET_FRAMES * 10 + 5
WINDOW_INDICES = {lag: (PACKET_CENTERS + 10*lag)[:, None] + np.arange(-32, 32) for lag in (0, 4)}
LAGS = (0, 4)
EPS_SCALE = 0.05
SIGNED_FEATURES = ('signed_asym', 'signed_asym_pair0', 'signed_asym_pair1', 'signed_asym_pair2', 'signed_asym_pc1')
RATIO_SENSITIVITY = 0.10
SIGNALS = ('conj', 'ratio', 'ratio_eps10')
CONTROLS = ('original', 'half_roll')
PAIR_FEATURES = SIGNED_FEATURES[1:4]
READOUTS = ('signed_asym', 'signed_asym_best_pair', 'signed_asym_pc1')
TARGETS = ('v_rel', 'v_root_x', 'v_root_y', 'v_root_z', 'v_hands_y', 'v_torso_y')
METHODS = ('spearman', 'pearson')


def _corr(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) != len(b) or len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    def coef(x, y):
        x, y = x-x.mean(), y-y.mean()
        den = np.linalg.norm(x)*np.linalg.norm(y)
        return None if den == 0 else float(np.clip(np.dot(x, y)/den, -1, 1))
    return {'spearman': coef(rankdata(a), rankdata(b)), 'pearson': coef(a, b)}


def ratio_pairs(h, eps_scale=EPS_SCALE):
    """Per subcarrier stabilization; an identically zero denominator returns zero."""
    h = np.asarray(h, dtype=np.complex64)
    if h.shape != (3, 114, PACKETS) or not np.isfinite(eps_scale) or eps_scale <= 0:
        raise ValueError('expected H [3,114,2970] and positive eps_scale')
    outputs, diagnostics = [], []
    for a, b in PAIRS:
        amp = np.abs(h[b])
        eps = eps_scale * np.median(amp, axis=-1)
        power = amp**2 + eps[:, None]**2
        r = np.divide(h[a] * h[b].conj(), power, where=power > 0,
                      out=np.zeros_like(h[a]))
        if not np.isfinite(r).all():
            raise ValueError('nonfinite stabilized ratio')
        outputs.append(r)
        diagnostics.append(dict(eps_median=float(np.median(eps)),
                                low_denominator_fraction=float(np.mean(amp < eps[:, None])),
                                zero_denominator_fraction=float(np.mean(power == 0))))
    return np.stack(outputs), diagnostics


def spectral_direction(seq, lag):
    seq = np.asarray(seq)
    if seq.shape != (3, 114, PACKETS) or not np.iscomplexobj(seq):
        raise ValueError('expected complex [3,114,2970] sequence')
    w = np.ascontiguousarray(seq[..., WINDOW_INDICES[lag]])
    w = (w - w.mean(axis=-1, keepdims=True)) * np.hanning(64).astype(np.float32)
    spec = fft.fftshift(fft.fft(w, axis=-1, workers=1), axes=-1)
    power = spec.real**2 + spec.imag**2
    pos = power[..., 33:49].sum(axis=-1, dtype=np.float64)
    neg = power[..., 16:32].sum(axis=-1, dtype=np.float64)
    denom = pos + neg + 1e-12
    signed_channels = (pos-neg)/denom
    full_nonzero = (power[..., :31].sum(axis=-1, dtype=np.float64)
                    + power[..., 34:].sum(axis=-1, dtype=np.float64))
    return {
        'doppler_power': np.log1p(full_nonzero.mean(axis=(0,1))),
        'doppler_power_signed_band': np.log1p((pos+neg).mean(axis=(0,1))),
        'asym_abs': np.abs(signed_channels).mean(axis=(0,1)),
        'signed_asym': signed_channels.mean(axis=(0,1)),
        'signed_asym_pair0': signed_channels[0].mean(axis=0),
        'signed_asym_pair1': signed_channels[1].mean(axis=0),
        'signed_asym_pair2': signed_channels[2].mean(axis=0),
        'signed_channels': signed_channels,
    }


def pc1_scores(signed_channels):
    x = np.asarray(signed_channels, dtype=np.float64).reshape(3*114, -1)
    x = x - x.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    score = vt[0]
    reference = x.mean(axis=0)
    if np.dot(score, reference) < 0:
        score = -score
    return score.astype(np.float64)


def signed_targets(gt):
    gt = np.asarray(gt, dtype=np.float64)
    if gt.shape != (FRAMES, 17, 3) or not np.isfinite(gt).all():
        raise ValueError(f'bad ground truth {gt.shape}')
    d = (gt[TARGET_FRAMES+1] - gt[TARGET_FRAMES-1])/2
    rel = gt - gt[:, :1]
    rel_d = (rel[TARGET_FRAMES+1] - rel[TARGET_FRAMES-1])/2
    hands = rel_d[:, (13, 16), :].mean(axis=1)
    torso = rel_d[:, 8, :]
    return {
        'v_rel': np.linalg.norm(rel_d[:, 1:], axis=-1).mean(axis=-1),
        'v_root_x': d[:, 0, 0], 'v_root_y': d[:, 0, 1], 'v_root_z': d[:, 0, 2],
        'v_hands_y': hands[:, 1], 'v_torso_y': torso[:, 1],
    }


def summarize(values, total):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    out = {'n': len(values), 'skipped': total-len(values), 'mean': None, 'median': None, 'q25': None, 'q75': None, 'iqr': None}
    if values:
        q25, med, q75 = (float(x) for x in np.percentile(values, (25,50,75)))
        out.update(mean=float(np.mean(values)), median=med, q25=q25, q75=q75, iqr=q75-q25)
    return out


def recording_correlations(root, key):
    from scipy.io import loadmat
    room, subject, action = key
    if room not in ('E01', 'E02', 'E03') or SUBJECT_ROOM.get(subject) != room or action not in ACTIONS:
        raise ValueError(f'Recording outside allowlist: {key}')
    h = np.empty((3,114,PACKETS), np.complex64)
    for frame in range(FRAMES):
        path = root.joinpath(*key, 'wifi-csi', f'frame{frame+1:03d}.mat')
        mat = loadmat(path, variable_names=('CSIamp','CSIphase'))
        amp_frame, _ = frame_signals(mat['CSIamp'], mat['CSIphase'])
        h[..., frame*10:(frame+1)*10] = amp_frame*np.exp(1j*np.asarray(mat['CSIphase'], dtype=np.float32))
    conj = np.stack([h[a]*np.conj(h[b]) for a,b in PAIRS]).astype(np.complex64)
    gt = np.load(root.joinpath(*key, 'ground_truth.npy'), allow_pickle=False)
    targets = signed_targets(gt)
    nulls = {n: np.roll(y, len(y)//2) for n, y in targets.items()}
    asym, corr, diagnostics = {}, {}, {}
    for signal in SIGNALS:
        if signal == 'conj':
            seq = conj
        else:
            seq, diagnostics[signal] = ratio_pairs(h, EPS_SCALE if signal == 'ratio' else RATIO_SENSITIVITY)
        for lag in LAGS:
            features = spectral_direction(seq, lag)
            features['signed_asym_pc1'] = pc1_scores(features.pop('signed_channels'))
            prefix = f'{signal}_lag{lag}'
            asym[prefix] = float(np.mean(features.pop('asym_abs')))
            for name, values in features.items():
                corr[f'{prefix}_{name}'] = {t: {'original': _corr(values, y),
                                                'half_roll': _corr(values, nulls[t])}
                                            for t, y in targets.items()}
            best = corr[f'{prefix}_signed_asym_best_pair'] = {}
            for t in TARGETS:
                best[t] = {}
                for c in CONTROLS:
                    pairs = [corr[f'{prefix}_{name}'][t][c] for name in PAIR_FEATURES]
                    methods = {}
                    for m in METHODS:
                        eligible = [i for i, row in enumerate(pairs) if row is not None and row[m] is not None]
                        if eligible:
                            i = max(eligible, key=lambda j: abs(pairs[j][m]))
                            methods[m] = pairs[i][m]
                            methods[f'{m}_pair_index'] = i
                    best[t][c] = methods or None
    return dict(room=room, subject=subject, action=action,
                ratio_diagnostics=diagnostics, asym_abs=asym, correlations=corr)


def aggregate(rows, absolute=False):
    features = tuple(rows[0]['correlations']) if rows else ()
    out = {}
    for f in features:
        out[f] = {}
        for t in TARGETS:
            out[f][t] = {}
            for c in ('original', 'half_roll'):
                out[f][t][c] = {m: summarize(
                    [(abs(value) if absolute else value) for r in rows
                     if (value := corr_value(r, f, t, c, m)) is not None], len(rows))
                    for m in METHODS}
    return out


def corr_value(r, feature, target, control, method):
    values = r['correlations'][feature][target][control]
    return None if values is None else values.get(method)


def paired_test(records, get_a, get_b):
    groups = {}
    for r in records:
        a, b = get_a(r), get_b(r)
        if a is not None and b is not None:
            groups.setdefault(r['subject'], []).append(a - b)
    deltas = np.asarray([np.mean(g) for g in groups.values()])
    n = len(deltas)
    if n < 2:
        return dict(subjects=n, paired_recordings=sum(map(len, groups.values())),
                    mean_delta=float(deltas.mean()) if n else None, p_two_sided=None)
    obs = float(deltas.mean())
    if n <= 14:
        signs = np.asarray(list(product((-1, 1), repeat=n)))
        p = float(np.mean(np.abs(signs @ deltas / n) >= abs(obs) - 1e-12))
    else:
        signs = np.random.default_rng(42).choice((-1, 1), size=(50000, n))
        p = float((1 + np.count_nonzero(np.abs(signs @ deltas / n) >= abs(obs) - 1e-12)) / 50001)
    return dict(subjects=n, paired_recordings=sum(map(len, groups.values())),
                mean_delta=obs, p_two_sided=p)


def holm(tests):
    valid = sorted((v for v in tests if v['p_two_sided'] is not None), key=lambda v: v['p_two_sided'])
    adjusted = 0.0
    for i, v in enumerate(valid):
        adjusted = max(adjusted, min(1.0, (len(valid)-i)*v['p_two_sided']))
        v['p_holm'] = adjusted
    return tests


def signed_inference(records):
    rows = []
    for lag in LAGS:
        for method in METHODS:
            for feature in READOUTS:
                for target in TARGETS[1:]:
                    def value(r, signal, control):
                        c = corr_value(r, f'{signal}_lag{lag}_{feature}', target, control, method)
                        return None if c is None else abs(c)
                    def add(signal, reference_signal, reference_control):
                        result = paired_test(records, lambda r: value(r, signal, 'original'),
                                             lambda r: value(r, reference_signal, reference_control))
                        rows.append(dict(lag=lag, feature=feature, target=target, method=method,
                                         signal=signal, reference_signal=reference_signal,
                                         reference_control=reference_control, **result))
                    for signal in SIGNALS:
                        add(signal, signal, 'half_roll')
                    add('ratio', 'conj', 'original')
                    add('ratio_eps10', 'conj', 'original')
    # Main lag4 Spearman and other protocol slices have separate families; both
    # comparator types are included within each family, for all 15 endpoints.
    for lag in LAGS:
        for method in METHODS:
            holm([r for r in rows if r['lag'] == lag and r['method'] == method
                  and 'ratio_eps10' not in (r['signal'], r['reference_signal'])])
            holm([r for r in rows if r['lag'] == lag and r['method'] == method
                  and 'ratio_eps10' in (r['signal'], r['reference_signal'])])
    return rows


def summarize_report(records):
    rooms = {k: [r for r in records if r['room'] == k] for k in ('E01', 'E02', 'E03')}
    actions = {k: [r for r in records if r['action'] == k] for k in ACTIONS}
    action_abs = {k: aggregate(v, absolute=True) for k, v in actions.items()}
    top = {}
    for signal in SIGNALS:
        for lag in LAGS:
            for feature in READOUTS:
                f = f'{signal}_lag{lag}_{feature}'
                top[f] = {}
                for t in TARGETS[1:]:
                    top[f][t] = {}
                    for m in METHODS:
                        candidates = []
                        for action, values in action_abs.items():
                            if not values:
                                continue
                            observed, null = (values[f][t][c][m] for c in CONTROLS)
                            if observed['mean'] is not None:
                                candidates.append(dict(action=action, n=observed['n'],
                                                       mean_abs=observed['mean'], null_mean_abs=null['mean']))
                        top[f][t][m] = sorted(candidates, key=lambda r: (-r['mean_abs'], r['action']))[:5]
    asym_tests = []
    for lag in LAGS:
        for signal in SIGNALS[1:]:
            asym_tests.append(dict(lag=lag, signal=signal, reference_signal='conj', **paired_test(
                records, lambda r: r['asym_abs'][f'{signal}_lag{lag}'],
                lambda r: r['asym_abs'][f'conj_lag{lag}'])))
    return dict(asym_abs_global={k: summarize([r['asym_abs'][k] for r in records], len(records))
                                 for k in records[0]['asym_abs']},
                asym_abs_paired_comparisons=holm(asym_tests),
                ratio_diagnostics_global={s: [{k: summarize([r['ratio_diagnostics'][s][i][k]
                                                             for r in records], len(records))
                                               for k in records[0]['ratio_diagnostics'][s][i]}
                                              for i in range(len(PAIRS))] for s in SIGNALS[1:]},
                correlations_global=aggregate(records), absolute_correlation_global=aggregate(records, absolute=True),
                correlations_by_room={k: aggregate(v) for k, v in rooms.items()},
                correlations_by_action={k: aggregate(v) for k, v in actions.items()},
                absolute_correlations_by_action=action_abs, action_top5=top,
                paired_abs_comparisons=signed_inference(records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    p.add_argument('--subjects', nargs='+', default=DEFAULT_SUBJECTS)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=Path, default=HERE/'signed_doppler_audit_E01_E03.json')
    args = p.parse_args()
    if args.out.exists():
        p.error('Use a fresh --out path')
    keys = recording_keys(args.subjects)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = []
        for i, r in enumerate(pool.map(lambda k: recording_correlations(args.dataset_root,k), keys), 1):
            records.append(r)
            if i == 1 or i % 9 == 0 or i == len(keys):
                print(f'{i}/{len(keys)} {r["room"]}/{r["subject"]}/{r["action"]}', flush=True)
    report = dict(protocol=dict(subjects=sorted(args.subjects), rooms=sorted({key[0] for key in keys}),
                                actions=list(ACTIONS), recordings=len(records), frames=FRAMES, packets=PACKETS,
                                target_frames=TARGET_FRAMES.tolist(), csi_frame_offsets=list(LAGS),
                                lag_definition='offset +4 uses CSI t+4 with GT t (lag=-4 in step 5)',
                                window_packets=64, nominal_sampling_hz=100, pairs=PAIRS,
                                eps_scales={'ratio': EPS_SCALE, 'ratio_eps10': RATIO_SENSITIVITY},
                                ratio_formula='H_m conj(H_n)/(abs(H_n)^2 + eps_n^2); eps per recording/subcarrier',
                                signed_bins={'negative':list(range(-16,0)), 'positive':list(range(1,17))},
                                total_bins='absolute bin >= 2, includes Nyquist once', hands_joints=[13,16],
                                torso_joint=8, best_pair='target/metric/control-specific max abs, descriptive oracle',
                                pc1_sign='orient toward channel mean without GT, no across-recording polarity guarantee',
                                uses_csi_cache=False, training=False), recordings=records, **summarize_report(records))
    tmp = args.out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(args.out)
    print(f'Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
