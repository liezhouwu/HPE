"""Zero-training attribution probe for DC masking versus cross-modal lag."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import fft
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from DopplerPhysicalAudit.audit import (  # noqa: E402
    ACTIONS, CENTERS, DEFAULT_SUBJECTS, PACKET_CENTERS, PACKETS,
    DATASET_ROOT, recording_keys, read_recording, speeds,
)

EVAL_CENTERS = np.arange(37, 260, dtype=int)
LAGS = np.arange(-30, 31, dtype=int)
WINDOW = 64
WINDOW_INDICES = PACKET_CENTERS[:, None] + np.arange(-WINDOW // 2, WINDOW // 2)
SCAN_FEATURES = ('amp_doppler_raw', 'conj_doppler_raw', 'amp_doppler_ratio',
                 'conj_doppler_ratio', 'dc_conj_power')
LAG_METHODS = ('spearman', 'pearson')
TARGETS = ('v_rel', 'v_root')
CONTROLS = ('original', 'half_roll')
FEATURE_INDEX = EVAL_CENTERS - CENTERS[0]
TARGET_INDICES = FEATURE_INDEX[None, :] + LAGS[:, None]


def unit_rows(x):
    x = np.asarray(x, dtype=np.float64)
    z = x - x.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    valid = np.ptp(x, axis=-1, keepdims=True) > 0
    return np.divide(z, norm, out=np.zeros_like(z), where=valid), valid[..., 0]


def correlation_curves(x, y):
    """Match feature rows against equally long, independently ranked target slices."""
    a, valid_a = unit_rows(x)
    b, valid_b = unit_rows(y)
    ra, _ = unit_rows(rankdata(x, axis=-1))
    rb, _ = unit_rows(rankdata(y, axis=-1))
    pearson = np.clip(np.einsum('it,jt->ij', a, b), -1, 1)
    spearman = np.clip(np.einsum('it,jt->ij', ra, rb), -1, 1)
    return [[{'spearman': float(s), 'pearson': float(p)} if valid_a[i] and valid_b[j] else None
             for j, (s, p) in enumerate(zip(row_s, row_p))]
            for i, (row_s, row_p) in enumerate(zip(spearman, pearson))]


def window_features(seq, n=WINDOW):
    """Return DC, raw Doppler, and two relative-power ratios for one recording.

    seq is [channels, subcarriers, packets]. The nonzero spectrum uses the
    same mean-removal + Hann convention as the Step 4 probe. DC is the raw
    per-channel temporal mean squared, so DC and nonzero powers share the same
    amplitude scale before their ratio is formed.
    """
    seq = np.asarray(seq)
    if seq.ndim != 3 or seq.shape[-1] != PACKETS or n != WINDOW:
        raise ValueError(f'expected [channels, subcarriers, {PACKETS}] and a {WINDOW}-packet window')
    real = not np.iscomplexobj(seq)
    hann = np.hanning(n).astype(np.float32)
    # Parseval with Hann mean-square correction: convert FFT sums to power
    # on the same scale as squared unwindowed means. DC is not detrended.
    fft_to_power = n * np.sum(hann**2, dtype=np.float64)
    p_dc, p_raw, ratio, global_ratio = (np.empty(len(CENTERS)) for _ in range(4))
    transform = fft.rfft if real else fft.fft
    bins = np.arange(n // 2 + 1) if real else np.abs(np.rint(fft.fftfreq(n) * n)).astype(int)
    weights = np.ones(len(bins), dtype=np.float32)
    if real:
        weights[1:-1] = 2
    for start in range(0, len(CENTERS), 32):
        batch = slice(start, start + 32)
        windows = np.ascontiguousarray(seq[..., WINDOW_INDICES[batch]])
        mean = windows.mean(axis=-1, keepdims=True)
        dc = np.abs(mean[..., 0]).astype(np.float64)**2
        windows -= mean
        windows *= hann
        spectrum = transform(windows, axis=-1, workers=1)
        power = (spectrum.real**2 + spectrum.imag**2) * weights
        nz = power[..., bins >= 2].sum(axis=-1, dtype=np.float64)
        scaled = nz / fft_to_power
        p_dc[batch] = dc.mean(axis=(0, 1))
        p_raw[batch] = nz.mean(axis=(0, 1))
        ratio[batch] = (scaled / (dc + scaled + 1e-8)).mean(axis=(0, 1))
        g = scaled.mean(axis=(0, 1))
        global_ratio[batch] = g / (p_dc[batch] + g + 1e-8)
    return {'dc_amp_power': np.log1p(p_dc) if real else None,
            'dc_conj_power': None if real else np.log1p(p_dc),
            'doppler_raw': np.log1p(p_raw), 'doppler_ratio': ratio,
            'doppler_global_ratio': global_ratio}


def make_feature_groups(amp, conj):
    a, c = window_features(amp), window_features(conj)
    return {
        'dc_amp_power': a['dc_amp_power'],
        'dc_conj_power': c['dc_conj_power'],
        'amp_doppler_raw': a['doppler_raw'],
        'conj_doppler_raw': c['doppler_raw'],
        'amp_doppler_ratio': a['doppler_ratio'],
        'amp_doppler_global_ratio': a['doppler_global_ratio'],
        'conj_doppler_ratio': c['doppler_ratio'],
        'conj_doppler_global_ratio': c['doppler_global_ratio'],
    }


def lag_curve(feature, target, lags=LAGS):
    """For lag > 0, correlate CSI at t with target at t+lag."""
    lags = np.asarray(lags, dtype=int)
    if (np.shape(feature) != CENTERS.shape or np.shape(target) != CENTERS.shape
            or np.any(np.abs(lags) > 30)):
        raise ValueError('Expected recording-local 283-frame vectors and lags in [-30, 30]')
    values = correlation_curves(feature[None, FEATURE_INDEX], target[FEATURE_INDEX + lags[:, None]])[0]
    return {str(int(lag)): v for lag, v in zip(lags, values)}


def describe(values, total=None):
    values = [float(x) for x in values if x is not None and np.isfinite(x)]
    out = dict(n=len(values), skipped=(total - len(values)) if total is not None else None,
               mean=None, median=None, q25=None, q75=None, iqr=None)
    if values:
        q25, med, q75 = (float(x) for x in np.percentile(values, (25, 50, 75)))
        out.update(mean=float(np.mean(values)), median=med, q25=q25, q75=q75, iqr=q75-q25)
    return out


def summarize_corr(records, features=None):
    features = features or tuple(records[0]['lag0'])
    out = {}
    for feature in features:
        out[feature] = {}
        for target in TARGETS:
            out[feature][target] = {}
            for control in CONTROLS:
                out[feature][target][control] = {}
                for method in LAG_METHODS:
                    vals = [r['lag0'][feature][target][control][method]
                            for r in records if r['lag0'][feature][target][control] is not None]
                    out[feature][target][control][method] = describe(vals, len(records))
    return out


def _best(curve, absolute=False):
    valid = [(int(k), v) for k, v in curve.items() if v is not None]
    if not valid:
        return dict(lag=None, corr=None)
    lag, corr = max(valid, key=lambda x: (abs(x[1]) if absolute else x[1], -abs(x[0]), -x[0]))
    return dict(lag=lag, corr=corr)


def diff(a, b):
    return None if a is None or b is None else a - b


def audit_recording(root, key):
    amp, conj, gt = read_recording(root, key)
    feats = make_feature_groups(amp, conj)
    targets = speeds(gt)
    lag0 = {f: {t: {} for t in TARGETS} for f in feats}
    scan = {c: {f: {} for f in SCAN_FEATURES} for c in CONTROLS}
    x = np.stack([feats[f][FEATURE_INDEX] for f in feats])
    for t, y in targets.items():
        for control, yy in zip(CONTROLS, (y, np.roll(y, len(y)//2))):
            for f, values in zip(feats, correlation_curves(x, yy[TARGET_INDICES])):
                lag0[f][t][control] = values[30]
                if f in SCAN_FEATURES:
                    scan[control][f][t] = {str(int(l)): v for l, v in zip(LAGS, values)}
    lag_stats = {f: {} for f in SCAN_FEATURES}
    for f in SCAN_FEATURES:
        for t in TARGETS:
            curves = [{k: v['spearman'] if v is not None else None for k, v in scan[c][f][t].items()}
                      for c in CONTROLS]
            actual, null = curves
            pos, ab, null_pos = _best(actual), _best(actual, True), _best(null)
            at0 = actual['0']
            lag_stats[f][t] = dict(best_pos_lag=pos['lag'], max_corr=pos['corr'],
                best_abs_lag=ab['lag'], best_abs_corr=ab['corr'], lag0_corr=at0,
                delta_best_pos_vs_lag0=diff(pos['corr'], at0), delta_best_abs_vs_lag0=diff(abs(ab['corr']) if ab['corr'] is not None else None, abs(at0) if at0 is not None else None),
                null_best_pos_lag=null_pos['lag'], null_max_corr=null_pos['corr'],
                delta_best_vs_null=diff(pos['corr'], null_pos['corr']))
    return dict(room=key[0], subject=key[1], action=key[2], lag0=lag0, lag_scan=scan['original'],
                half_roll_lag_scan=scan['half_roll'], lag_stats=lag_stats)


def aggregate_lag_curves(records, field, features=SCAN_FEATURES):
    out = {}
    for feat in features:
        out[feat] = {}
        for target in TARGETS:
            out[feat][target] = {}
            for method in LAG_METHODS:
                curve = {}
                for lag in LAGS:
                    vals = []
                    for r in records:
                        c = r[field][feat][target].get(str(int(lag)))
                        if c is not None and c[method] is not None:
                            vals.append(c[method])
                    curve[str(int(lag))] = describe(vals, len(records))
                out[feat][target][method] = curve
    return out


def aggregate_best(records):
    out = {}
    for f in SCAN_FEATURES:
        out[f] = {}
        for t in TARGETS:
            stats = [r['lag_stats'][f][t] for r in records]
            row = out[f][t] = {k: describe([x[k] for x in stats], len(stats)) for k in stats[0]}
            for k in ('best_pos_lag', 'best_abs_lag', 'null_best_pos_lag'):
                counts = Counter(x[k] for x in stats if x[k] is not None)
                row[k+'_counts'] = dict(sorted(counts.items()))
                row[k+'_modal_5frame_bins'] = lag_modes(counts)
    return out


def lag_modes(counts):
    # Disjoint five-frame bins centered on multiples of five, clipped at endpoints.
    bins = [(max(-30, l-2), min(30, l+2)) for l in range(-30, 31, 5)]
    counts = [(a, b, sum(counts[k] for k in range(a, b+1))) for a, b in bins]
    peak = max(n for a, b, n in counts)
    return [dict(start=a, end=b, count=n) for a, b, n in counts if n == peak and n > 0]


def grouped_subjects(records):
    return [[r for r in records if r['subject'] == s] for s in sorted({r['subject'] for r in records})]


def sign_flips(n):
    if n <= 14:
        return np.asarray(list(product((-1, 1), repeat=n))), True
    return np.random.default_rng(42).choice((-1, 1), size=(20000, n)), False


def p_value(null, observed, exact):
    hits = np.count_nonzero(null >= observed - 1e-12)
    return float(hits / len(null) if exact else (hits+1) / (len(null)+1))


def holm(rows):
    rows = sorted((x for x in rows if x['p'] is not None), key=lambda x: x['p'])
    prev = 0.0
    for i, row in enumerate(rows):
        prev = max(prev, min(1.0, (len(rows)-i)*row['p']))
        row['p_holm'] = prev


def scalar_test(groups, score):
    values = []
    for group in groups:
        x = [v for r in group if (v := score(r)) is not None]
        if x:
            values.append(np.mean(x))
    row = dict(subjects=len(values), mean_delta=float(np.mean(values)) if values else None, p=None, p_holm=None)
    if len(values) >= 2:
        signs, exact = sign_flips(len(values))
        row['p'] = p_value(np.abs(np.mean(signs*values, axis=1)), abs(row['mean_delta']), exact)
    return row


def inference(records):
    groups = grouped_subjects(records)
    def zero(r, f, t, m):
        value = r['lag0'][f][t]['original']
        return value[m] if value is not None else None

    dc, norm, peak, local_peak = {}, {}, {}, {}
    for t in TARGETS:
        for stream in ('amp', 'conj'):
            for m in LAG_METHODS:
                k = f'{stream}/{t}/{m}'
                dc[k] = scalar_test(groups, lambda r: zero(r, f'dc_{stream}_power', t, m))
                norm[k] = scalar_test(groups, lambda r: diff(zero(r, f'{stream}_doppler_ratio', t, m),
                                                           zero(r, f'{stream}_doppler_raw', t, m)))
        for f in SCAN_FEATURES:
            key = f'{f}/{t}'
            local_peak[key] = scalar_test(groups, lambda r: r['lag_stats'][f][t]['delta_best_vs_null'])
            curves = []
            for group in groups:
                paired = []
                for r in group:
                    pair = [[r[field][f][t][str(l)] for l in LAGS] for field in ('lag_scan', 'half_roll_lag_scan')]
                    if all(v is not None for c in pair for v in c):
                        paired.append([[v['spearman'] for v in c] for c in pair])
                if paired:
                    curves.append(np.mean(paired, axis=0))
            row = peak[key] = dict(subjects=len(curves), mean_delta=None, p=None, p_holm=None)
            if len(curves) < 2:
                continue
            a, b = np.asarray(curves).transpose(1, 0, 2)
            mid, contrast = ((a+b)/2).mean(axis=0), (a-b)/2
            signs, exact = sign_flips(len(curves))
            signed = signs @ contrast / len(curves)
            null = (mid+signed).max(axis=1) - (mid-signed).max(axis=1)
            row['mean_delta'] = float(a.mean(axis=0).max() - b.mean(axis=0).max())
            row['p'] = p_value(null, row['mean_delta'], exact)
    for rows in (dc, norm, peak, local_peak):
        holm(rows.values())
    return dict(dc_vs_zero=dc, ratio_minus_raw=norm, global_peak_minus_half_roll_peak=peak,
                recording_peak_minus_half_roll_peak=local_peak)


def curve_peaks(curves):
    return {f: {t: _best({k: v['mean'] for k, v in methods['spearman'].items()})
                for t, methods in targets.items()} for f, targets in curves.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=DATASET_ROOT)
    parser.add_argument('--subjects', nargs='+', default=DEFAULT_SUBJECTS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path, default=HERE / 'lag_norm_audit_E01_E03.json')
    args = parser.parse_args()
    try:
        keys = recording_keys(args.subjects)
    except ValueError as exc:
        parser.error(str(exc))
    if args.workers < 1 or args.out.exists():
        parser.error('Use a positive --workers and a fresh --out path.')
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = []
        for i, r in enumerate(pool.map(lambda k: audit_recording(args.dataset_root, k), keys), 1):
            records.append(r)
            if i == 1 or i % 9 == 0 or i == len(keys):
                print(f'{i}/{len(keys)} recordings ({time.perf_counter()-start:.1f}s): {r["room"]}/{r["subject"]}/{r["action"]}', flush=True)
    groups = {room: [r for r in records if r['room'] == room] for room in sorted({r['room'] for r in records})}
    room_curves = {room: aggregate_lag_curves(xs, 'lag_scan') for room, xs in groups.items()}
    all_lag = aggregate_lag_curves(records, 'lag_scan')
    null_lag = aggregate_lag_curves(records, 'half_roll_lag_scan')
    report = dict(
        protocol=dict(subjects=sorted(args.subjects), rooms=list(groups), actions=list(ACTIONS), recordings=len(records),
                      eval_centers=EVAL_CENTERS.tolist(), feature_centers=CENTERS.tolist(), lags=LAGS.tolist(),
                      window_packets=WINDOW, window_start_formula='10*t+5-32', window_end_exclusive_formula='10*t+5+32',
                      positive_lag='CSI feature at t is correlated with ground-truth speed at t+lag; positive means CSI leads the target.',
                      half_roll='np.roll(target, len(target)//2) within each recording; its own lag curve is scanned.',
                      power_scale='DC=absolute temporal mean squared; ratio nonzero FFT sum divided by N*sum(Hann**2); raw matches step 4',
                      significance='Subject-level paired sign flips (Holm within each family); one-sided global peak comparison swaps each subject’s whole original/null curves, taking maxima over 61 lags in every permutation; conditional on sampled rooms',
                      uses_csi_cache=False, training=False, raw_files=len(records)*297, seconds=time.perf_counter()-start),
        lag0_global=summarize_corr(records),
        lag0_by_room={room: summarize_corr(xs) for room, xs in groups.items()},
        lag0_by_action={a: summarize_corr([r for r in records if r['action'] == a]) for a in ACTIONS},
        lag_curves_global=all_lag,
        half_roll_lag_curves_global=null_lag,
        lag_extrema_global=aggregate_best(records),
        lag_extrema_by_room={room: aggregate_best(xs) for room, xs in groups.items()},
        global_mean_peaks=curve_peaks(all_lag), half_roll_mean_peaks=curve_peaks(null_lag),
        mean_peaks_by_room={room: curve_peaks(curves) for room, curves in room_curves.items()},
        inference=inference(records),
        recordings=[{k: v for k, v in r.items() if k not in ('lag_scan', 'half_roll_lag_scan')} for r in records],
    )
    temp = args.out.with_suffix(args.out.suffix + '.tmp')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(args.out)
    print(f'Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()

