"""Evaluate both Probe Z heads on the fixed E01–E03 LORO protocol."""
import argparse
import json
import os
import sys
from time import perf_counter

sys.dont_write_bytecode = True
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
from scipy.special import softmax

from probe_protocol import (ACTION, ALL, FRAMES, GEMINI, KEYS, LABEL, METRICS, OUT, PERSON, ROOM, ROOMS,
                            SMOKE, safe_input, split, write)

sys.path.insert(0, str(safe_input(GEMINI/'V3_H2c_RouterAlignAudit')))
import audit_common as history
from heads import (DYNAMIC_METRICS, choose_ridge, context, dynamic_targets, fit_classifier, fit_ridge,
                   pca_basis, tune_classifier)
from physics import HOP, NAMES, RATE, get_spectra, transform

BASE, CONST = 'ours_v2', 'const_sentinel'
BEST, BEST_DYN = 'best_single', 'best_dynamic'
NEW = NAMES[1:]
CONTROLS = ('doppler_flip', 'recording_frame_shuffle', 'time_reverse', 'clip_label_shuffle')
MAIN = (*NAMES, 'Z1b_pure', 'Z5a', 'Z5b', 'Z5c', BEST)


def log_time(timings, name, start):
    timings[name] = perf_counter()-start
    print(f'{name}: {timings[name]:.2f}s', flush=True)


def source_banks(gt, inner, fold, anchor, helper):
    groups = []
    for train, val in inner:
        # No row from the other source room may contribute a prototype for this inner validation.
        const_root, root = anchor.root_prototypes(gt[train], np.ones(len(train), bool), PERSON[train], ACTION[train])
        relative = history.relative_bank(gt, train, helper.legacy_rel_median)
        package = dict(fold, bank=(const_root, root, *relative))
        groups.append((val, package, gt[val, :, 1:]-gt[val, :, :1]))
    return groups


def inner_rel(logits, source, groups):
    errors = []
    for idx, fold, gt_rel in groups:
        pred, _ = history.route(logits[np.searchsorted(source, idx)], 'Fused', fold)
        rel = pred[:, :1, 1:]-pred[:, :1, :1]
        errors.append(np.linalg.norm(rel-gt_rel, axis=-1).sum(axis=-1).mean()/17)
    return float(np.mean(errors))


def fit_a(features, source, inner, groups, held, fold, frozen_src, frozen_held):
    records, selected_logits, held_prob = {}, {}, {}
    normal = features['normal']

    def train(name, blocks, configs=None):
        cfg, z = tune_classifier(normal, blocks, source, inner) if configs is None else configs
        cfg.update(blocks=list(blocks), source_rel_mm=inner_rel(z/cfg['t'], source, groups))
        records[name] = cfg
        selected_logits[name] = z/cfg['t']
        held_prob[name] = fit_classifier(normal, blocks, source, held, features, cfg)

    for name in (*NAMES, 'Z1b_pure'):
        train(name, (name,))
    train('Z5a', NEW)
    eligible = tuple(name for name in NEW if records[name]['source_rel_mm'] < records['Z0']['source_rel_mm'])
    if len(eligible) == 1 or not eligible:
        name = eligible[0] if eligible else 'Z0'
        records['Z5b'] = dict(records[name], eligible=list(eligible), fallback=None if eligible else 'Z0')
        selected_logits['Z5b'], held_prob['Z5b'] = selected_logits[name], held_prob[name]
    else:
        train('Z5b', eligible)
        records['Z5b']['eligible'] = list(eligible)
    best = min(NEW, key=lambda name: (records[name]['source_rel_mm'], name))
    records[BEST] = dict(records[best], selected=best)
    selected_logits[BEST], held_prob[BEST] = selected_logits[best], held_prob[best]
    # Frozen references are the cached inner and outer logits for this exact outer fold.
    w = min(np.linspace(0., 1., 11), key=lambda w: inner_rel(w*selected_logits['Z5b']+(1-w)*frozen_src, source, groups))
    records['Z5c'] = dict(weight_probe=float(w), source_rel_mm=inner_rel(w*selected_logits['Z5b']+(1-w)*frozen_src, source, groups))
    packets = {}
    for name, predictions in held_prob.items():
        raw = predictions['normal']
        cal = raw/records[name]['t']
        packets[name] = cal
        packets[name+'/T1'] = raw
    packets['Z5c'] = w*packets['Z5b']+(1-w)*frozen_held
    packets['Z5c/T1'] = w*packets['Z5b/T1']+(1-w)*frozen_held
    for name in (BEST, 'Z5b'):
        for mode in CONTROLS[:3]:
            packets[f'{name}/{mode}'] = held_prob[name][mode]/records[name]['t']
        # Randomize the recording-to-label assignment within each training room.
        shuffled = LABEL.copy()
        rng = np.random.default_rng(42)
        for room in np.unique(ROOM[source]):
            idx = source[ROOM[source] == room]
            shuffled[idx] = rng.permutation(shuffled[idx])
        predicted = fit_classifier(normal, tuple(records[name]['blocks']), source, held,
                                   {'normal':normal}, records[name], labels=shuffled)
        packets[f'{name}/clip_label_shuffle'] = predicted['normal']/records[name]['t']
    for name in (BEST, 'Z5b'):
        np.testing.assert_array_equal(packets[name], packets[f'{name}/doppler_flip'])
    return records, {name: (held, *history.route(z, 'Fused', fold)) for name, z in packets.items()}


def summarize_dynamic(packets, data):
    idx = np.concatenate([p[0] for p in packets])
    pred = np.concatenate([p[1] for p in packets])
    truth = np.concatenate([p[2] for p in packets])
    combined = np.concatenate([p[3] for p in packets])+data['frozen'][BASE][idx]
    metrics = data['metric'].metric_arrays(combined, data['gt'][idx])
    a, b = pred[:, :, :3].copy(), truth[:, :, :3].copy()
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    denominator = np.sqrt((a*a).sum(1)*(b*b).sum(1))
    correlation = np.divide((a*b).sum(1), denominator, out=np.zeros_like(denominator), where=denominator>1e-12)
    squared = np.square(pred[:, :, 3:]-truth[:, :, 3:]).sum((1, 2))
    energy = np.square(truth[:, :, 3:]-truth[:, :, 3:].mean(1, keepdims=True)).sum((1, 2))
    scalar_squared = np.square(pred[:, :, :3]-truth[:, :, :3]).sum(1)
    scalar_energy = np.square(b).sum(1)
    scalar_fields = ('speed_r2', 'extension_r2', 'amplitude_r2')
    subject = {}
    for s in np.unique(PERSON[idx]):
        mask = PERSON[idx] == s
        subject[s] = dict(zip(DYNAMIC_METRICS[:3], correlation[mask].mean(0).tolist()))
        scalar_r2 = 1-scalar_squared[mask].sum(0)/scalar_energy[mask].sum(0).clip(min=1e-12)
        subject[s].update(zip(scalar_fields, scalar_r2.tolist()))
        subject[s]['pca_r2'] = float(1-squared[mask].sum()/energy[mask].sum())
        for key in METRICS[2:]:
            subject[s][key] = float(metrics[key][mask].mean())
    def macro(people):
        return {key: float(np.mean([subject[s][key] for s in people])) for key in (*DYNAMIC_METRICS, *scalar_fields, *METRICS[2:])}
    return dict(overall=macro(subject), by_subject=subject,
                **{r:macro(np.unique(PERSON[idx[ROOM[idx] == r]])) for r in ROOMS})


def fit_b(variants, targets, source, held, inner):
    normal = variants['normal']
    inner_pca = [pca_basis(targets[1], tr) for tr, _ in inner]
    outer_pca = pca_basis(targets[1], source)
    config, out = {}, {}
    for name in (*NAMES, 'Z1b_pure'):
        alpha, loss = choose_ridge(normal[name], targets, inner, inner_pca)
        config[name] = dict(alpha=alpha, source_loss=loss)
        # Frame-level controls share the exact trained coefficients and PCA basis.
        views = {mode: fs[name] for mode, fs in variants.items()}
        results, truth = fit_ridge(normal[name], targets, source, held, outer_pca, alpha, views)
        np.testing.assert_array_equal(results['normal'], results['doppler_flip'])
        for mode, pred in results.items():
            reconstructed = pred[:, :, 3:] @ outer_pca[1].T
            reconstructed -= reconstructed.mean(1, keepdims=True)
            out[name, mode] = held, pred, truth, reconstructed.reshape(-1, 50, 17, 3)
    best = min(NAMES, key=lambda key: (config[key]['source_loss'], key))
    config[BEST_DYN] = dict(config[best], selected=best)
    outputs = {name:item for (name, mode), item in out.items() if mode == 'normal'}
    for mode in variants:
        outputs[BEST_DYN if mode == 'normal' else BEST_DYN+'/'+mode] = out[best, mode]
    return config, outputs


def paired(harness, scores, pairs):
    rows = harness.paired_holm_tests(scores, pairs, seed=42, draws=10_000)
    for row in rows:
        field = row['metric']
        a, b = (scores[row[key]]['by_subject'] for key in ('left', 'right'))
        delta = np.array([a[p][field]-b[p][field] for p in sorted(a)])
        higher = field == 'top1' or field in DYNAMIC_METRICS
        row['wins'] = int(np.sum(delta > 0 if higher else delta < 0))
        row['mean_delta'] = row.pop('mean_delta_mm')
    return rows


def decision(results):
    candidates = [item for family in ('B', 'B_Top1') for item in results[family]
                  if item['right'] == BASE and item['metric'] in ('top1', 'rel_mpjpe_mm')]
    hits = [item for item in candidates if item['p_holm'] < .05 and
            (item['mean_delta'] >= .04 if item['metric'] == 'top1' else item['mean_delta'] <= -2.)]
    return dict(go=bool(hits), reference=BASE, hits=hits)


def run(smoke, workers):
    start = perf_counter()
    active = SMOKE if smoke else ALL
    timings = {}
    elapsed = perf_counter()
    power, acquisition = get_spectra(active, workers)
    log_time(timings, 'spectra', elapsed)
    elapsed = perf_counter()
    data = history.load()
    np.testing.assert_array_equal(KEYS, history.KEYS)
    np.testing.assert_array_equal(FRAMES, history.FRAMES)
    targets = dynamic_targets(data['gt'])
    anchor = history.module(safe_input(GEMINI/'FewShotRoomAnchorCalib/run_room_anchor_calib.py'))
    helper = history.module(safe_input(GEMINI/'V3_H2b_DynResidual/h2b_common.py'))
    log_time(timings, 'history_replay', elapsed)
    elapsed = perf_counter()
    all_frame, all_clip = {}, {}
    for mode in ('normal', *CONTROLS[:3]):
        if mode == 'doppler_flip':
            # Exact equality of folded inputs was verified on every real recording before caching.
            frame_raw, clip = transform(power, active, mode)
            for name, value in frame_raw.items():
                np.testing.assert_array_equal(context(value), all_frame['normal'][name])
            frame = all_frame['normal']
        else:
            frame_raw, clip = transform(power, active, mode)
            frame = {name: context(value) for name, value in frame_raw.items()}
        all_frame[mode], all_clip[mode] = frame, clip
    log_time(timings, 'feature_transforms', elapsed)
    a_packets, b_packets, a_cfg, b_cfg = {}, {}, {}, {}
    for room in ROOMS:
        elapsed = perf_counter()
        source, held, inner = split(active, room)
        fold = data['folds'][room]
        if fold['axis'][0]['gamma'] != 0:
            raise ValueError('Frozen X gate must be zero')
        groups = source_banks(data['gt'], inner, fold, anchor, helper)
        # Smoke prototypes are also fit solely on the smoke source subjects.
        if smoke:
            root = anchor.root_prototypes(data['gt'][source], np.ones(len(source), bool), PERSON[source], ACTION[source])
            fold_route = dict(fold, bank=(*root, *history.relative_bank(data['gt'], source, helper.legacy_rel_median)))
        else:
            fold_route = fold
        inner_base = fold['inner']['Fused'][np.searchsorted(fold['source'], source)]
        held_base = fold['target']['Fused'][np.searchsorted(fold['held'], held)]
        a_cfg[room], a = fit_a(all_clip, source, inner, groups, held, fold_route, inner_base, held_base)
        a[BASE] = held, data['frozen'][BASE][held], softmax(held_base, axis=1)
        if a_cfg[room]['Z5c']['weight_probe'] == 0:
            # A zero probe weight is exactly the archived reference prediction.
            a['Z5c'] = a['Z5c/T1'] = a[BASE]
        a[CONST] = held, data['frozen'][CONST][held], None
        for name, item in a.items():
            a_packets.setdefault(name, []).append(item)
        log_time(timings, room+'_head_a', elapsed)
        elapsed = perf_counter()
        b_cfg[room], b = fit_b(all_frame, targets, source, held, inner)
        for name, item in b.items():
            b_packets.setdefault(name, []).append(item)
        log_time(timings, room+'_head_b', elapsed)
    elapsed = perf_counter()
    # Exact flip equality permits reuse of metric rows after independent feature extraction and inference.
    a_scores = {name:history.collect(value, data) for name, value in a_packets.items() if not name.endswith('/doppler_flip')}
    b_scores = {name:summarize_dynamic(value, data) for name, value in b_packets.items() if not name.endswith('/doppler_flip')}
    for name in (BEST, 'Z5b'):
        a_scores[name+'/doppler_flip'] = a_scores[name]
    b_scores[BEST_DYN+'/doppler_flip'] = b_scores[BEST_DYN]
    a_tests, b_tests = ('rel_mpjpe_mm', 'pa_mpjpe_mm', 'top1'), (*DYNAMIC_METRICS, *METRICS[2:])
    tests = dict(A=paired(data['metric'], a_scores, [(name, 'Z0', a_tests) for name in (*NEW,'Z5a','Z5b')]),
                 B=paired(data['metric'], a_scores, [(name, ref, METRICS) for name in (BEST,'Z5b','Z5c') for ref in (BASE,CONST)]),
                 B_Top1=paired(data['metric'], a_scores, [(name, BASE, ('top1',)) for name in (BEST,'Z5b','Z5c')]),
                 C=paired(data['metric'], b_scores, [(BEST_DYN, reference, b_tests)
                          for reference in (BEST_DYN+'/recording_frame_shuffle', 'Z0')]))
    log_time(timings, 'metrics_and_statistics', elapsed)
    result = dict(smoke=smoke, recordings=len(active), subjects=len(np.unique(PERSON[active])),
                  env_hz=RATE, hop=HOP, acquisition=acquisition, timings=timings, wall_seconds=perf_counter()-start,
                  dimensions={k:{'frame':all_frame['normal'][k].shape[-1]//3,'clip':x.shape[-1]}
                              for k,x in all_clip['normal'].items()},
                  head_a=a_scores, head_b=b_scores, a_config=a_cfg, b_config=b_cfg, tests=tests,
                  baseline_validation=data['validation'], decision=decision(tests))
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--smoke', action='store_true')
    args.add_argument('--workers', type=int, default=8)
    config = args.parse_args()
    if not 1 <= config.workers <= 32:
        args.error('--workers must be between 1 and 32')
    result = run(config.smoke, config.workers)
    name = 'smoke_summary.json' if config.smoke else 'summary.json'
    write(OUT/name, lambda f: f.write(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2).encode('utf8')))
    print(f'{name} in {result["wall_seconds"]:.2f}s', flush=True)
    if config.smoke:
        print(f'Estimated full evaluation from cached smoke run: {5*result["wall_seconds"]:.1f}s, excluding raw extraction', flush=True)


if __name__ == '__main__':
    main()
