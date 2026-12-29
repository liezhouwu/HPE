"""CPU-only Dynamic AoA probe. Direct invocation runs tests then the experiment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import time

OUT = Path(__file__).resolve().parent
DATA = Path('D:/OUC/summer_vocation/dataset/my_dataset')
ROOMS = ('E01', 'E02', 'E03')
PAIRS = ((0, 1), (1, 2), (0, 2))
ALPHAS = (0.01, 0.1, 1., 10., 100., 1000., 10000.)
ARMS = ('constant', 'A_dynamic', 'B_raw', 'C_bartlett')
SHUFFLE = 'A_recording_label_shuffle'
SEED = 42
DRAWS = 10_000
BUDGET_S = 480
WORKERS = 8


def launch():
    start = time.monotonic()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', BLIS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
               PYTHONDONTWRITEBYTECODE='1')
    for stage, args in (
        ('synthetic tests', [str(OUT / 'test_dynamic_aoa.py')]),
        ('extraction and evaluation', [str(Path(__file__).resolve()), '--experiment-worker', str(start)]),
    ):
        remaining = BUDGET_S - (time.monotonic() - start)
        print(f'{stage}: {remaining:.1f} s remaining in shared budget', flush=True)
        try:
            if remaining <= 0:
                raise subprocess.TimeoutExpired(args, BUDGET_S)
            result = subprocess.run([sys.executable, '-B', '-u', *args], env=env,
                                    timeout=remaining, check=False)
        except subprocess.TimeoutExpired:
            print(f'480 s watchdog: stopped during {stage}. No verdict for this run.', file=sys.stderr)
            return 124
        if result.returncode:
            return result.returncode
    return 0


if __name__ == '__main__' and len(sys.argv) == 1:
    raise SystemExit(launch())

import numpy as np
from scipy.io import loadmat

TARGET_FRAMES = np.linspace(10, 285, 50, dtype=int)
GRID = np.linspace(-np.pi / 2, np.pi / 2, 19)


def steering(theta):
    return np.exp(-1j * np.pi * np.sin(theta)[..., None] * np.arange(3))


def demean(h):
    return h - h.mean(axis=0, keepdims=True)


def coherence(a, b):
    return (a * b.conj()).mean() / ((np.abs(a) * np.abs(b)).mean() + 1e-8)


def cross_features(h):
    features, phases = [], []
    for i, j in PAIRS:
        a, b = h[:, i, :], h[:, j, :]
        z = coherence(a, b)
        phase = float(np.angle(z))
        phases.append(phase)
        features.extend((z.real, z.imag, np.cos(phase), np.sin(phase)))
        for k in range(0, 114, 19):
            z = coherence(a[:, k:k+19], b[:, k:k+19])
            features.extend((z.real, z.imag))
    energy = (np.abs(h)**2).sum(axis=(0, 2))
    features.extend(energy / energy.sum() if energy.sum() > 0 else np.zeros(3))
    return np.asarray(features), np.asarray(phases)


def bartlett(dh):
    vectors = dh.transpose(1, 0, 2).reshape(3, -1)
    cov = vectors @ vectors.conj().T / vectors.shape[1]
    a = steering(GRID)
    spectrum = np.einsum('ka,ab,kb->k', a.conj(), cov, a).real.clip(min=0.)
    total = spectrum.sum()
    return spectrum / total if total > 0 else np.zeros(len(GRID))


def packet_mean(amp, phase, path):
    if amp.shape != phase.shape or amp.ndim != 3 or amp.shape[:2] != (3, 114):
        raise ValueError(f'Unexpected CSI shapes at {path}: {amp.shape}, {phase.shape}')
    valid = np.isfinite(amp) & np.isfinite(phase)
    invalid = int(valid.size - valid.sum())
    if not invalid:
        return np.mean(amp * np.exp(1j * phase), axis=-1), 0, 0
    count = valid.sum(axis=-1)
    data = np.where(valid, amp, 0.) * np.exp(1j * np.where(valid, phase, 0.))
    return data.sum(axis=-1) / np.maximum(count, 1), invalid, int((count == 0).sum())


def fetch_clip(key):
    clip = DATA.joinpath(*key)
    gt = np.load(clip / 'ground_truth.npy', allow_pickle=False)
    if gt.shape != (297, 17, 3):
        raise ValueError(f'Unexpected ground truth shape at {clip}: {gt.shape}')
    pelvis = gt[TARGET_FRAMES, 0, :].astype(np.float64) * 1000.
    if not np.isfinite(pelvis).all():
        raise ValueError(f'Invalid ground truth values at {clip}')
    h = np.empty((len(TARGET_FRAMES), 3, 114), dtype=np.complex128)
    invalid = empty = 0
    for idx, frame in enumerate(TARGET_FRAMES + 1):
        path = clip / 'wifi-csi' / f'frame{frame:03d}.mat'
        mat = loadmat(path, variable_names=('CSIamp', 'CSIphase'))
        h[idx], n_invalid, n_empty = packet_mean(mat['CSIamp'], mat['CSIphase'], path)
        invalid += n_invalid
        empty += n_empty
    dh = demean(h)
    a, phases = cross_features(dh)
    b, _ = cross_features(h)
    return a, b, bartlett(dh), phases, pelvis.mean(axis=0), pelvis, invalid, empty


def extract(start):
    keys = [(room, f'S{subject:02d}', f'A{action:02d}')
            for r, room in enumerate(ROOMS) for subject in range(10*r + 1, 10*r + 11)
            for action in range(1, 28)]
    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for n, row in enumerate(pool.map(fetch_clip, keys), 1):
            rows.append(row)
            if n % 54 == 0:
                print(f'Extracted {n}/{len(keys)} recordings ({time.monotonic()-start:.1f} s total)', flush=True)
    a, b, c, phases, targets, pelvis, invalid, empty = (np.asarray(x) for x in zip(*rows))
    rooms, subjects, actions = np.asarray(keys).T
    if (a.shape, b.shape, c.shape) != ((810, 51), (810, 51), (810, 19)):
        raise ValueError('Unexpected dataset/feature shape')
    if not all(np.isfinite(x).all() for x in (a, b, c, phases, targets)):
        raise ValueError('Nonfinite extracted arrays')
    np.savez_compressed(OUT / 'dynamic_aoa_features_e01_e03.npz',
                        rooms=rooms, subjects=subjects, actions=actions,
                        target_frames_zero_based=TARGET_FRAMES, csi_frames_one_based=TARGET_FRAMES + 1,
                        A_dynamic=a, B_raw=b, C_bartlett=c, dynamic_phase_rad=phases,
                        targets_mm=targets, invalid_packet_entries=invalid, all_invalid_frame_cells=empty)
    return rooms, subjects, dict(zip(ARMS[1:], (a, b, c))), phases, targets, pelvis, invalid, empty


def metrics(y, pred):
    err = pred - y
    x, p = y[:, 0], pred[:, 0]
    x_center, p_center = x - x.mean(), p - p.mean()
    if np.ptp(x) > 0 and np.ptp(p) > 0:
        r = float(np.clip(np.dot(x_center, p_center) / (np.linalg.norm(x_center) * np.linalg.norm(p_center)), -1, 1))
    else:
        r = None
    return {'rmse_xyz_mm': np.sqrt(np.mean(err**2, axis=0)).tolist(),
            'mae_xyz_mm': np.mean(np.abs(err), axis=0).tolist(), 'pearson_x': r}


def sign_flip(y, base, pred, subjects, signs):
    delta = (base[:, 0] - y[:, 0])**2 - (pred[:, 0] - y[:, 0])**2
    paired = np.array([delta[subjects == s].mean() for s in np.unique(subjects)])
    observed = float(paired.mean())
    null = signs @ paired / len(paired)
    extreme = np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12)
    return {'p_value': (int(extreme) + 1) / (len(signs) + 1), 'n_subjects': len(paired),
            'mean_paired_mse_gain_mm2': observed}


def evaluate(rooms, subjects, features, phases, y, pelvis, invalid, empty):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    def fit_predict(arm, tr, va, perm=None):
        if arm == 'constant':
            return np.broadcast_to(y[tr].mean(axis=0), (len(va), 3)), None
        x = features['A_dynamic' if arm == SHUFFLE else arm]
        scaler = StandardScaler().fit(x[tr])
        xtr, xva = scaler.transform(x[tr]), scaler.transform(x[va])
        y_train = y[tr] if perm is None else y[tr][perm]
        model = RidgeCV(alphas=ALPHAS, alpha_per_target=True, scoring=None)
        model.fit(xtr, y_train)
        return model.predict(xva), model.alpha_.tolist()

    within = {}
    for room in ROOMS:
        indices = np.flatnonzero(rooms == room)
        preds = {arm: np.full((len(indices), 3), np.nan) for arm in ARMS}
        folds = []
        for train, test in GroupKFold(n_splits=5).split(indices, groups=subjects[indices]):
            tr, va = indices[train], indices[test]
            results = {}
            for arm in ARMS:
                pred, alpha = fit_predict(arm, tr, va)
                preds[arm][test] = pred
                results[arm] = dict(metrics(y[va], pred), alpha_xyz=alpha)
            folds.append({'held_subjects': np.unique(subjects[va]).tolist(), 'arms': results})
        within[room] = {'pooled_oof': {k: metrics(y[indices], v) for k, v in preds.items()}, 'folds': folds}

    arms = (*ARMS, SHUFFLE)
    preds = {arm: np.full_like(y, np.nan) for arm in arms}
    cross_folds, diagnostics = {}, {}
    root_frame_errors = []
    shuffle_rng = np.random.default_rng(SEED)
    for room in ROOMS:
        tr, va = np.flatnonzero(rooms != room), np.flatnonzero(rooms == room)
        perm = shuffle_rng.permutation(len(tr))
        cross_folds[room] = {}
        for arm in arms:
            pred, alpha = fit_predict(arm, tr, va, perm if arm == SHUFFLE else None)
            preds[arm][va] = pred
            cross_folds[room][arm] = dict(metrics(y[va], pred), alpha_xyz=alpha)
        root_frame_errors.extend(np.linalg.norm(pelvis[va] - preds['constant'][va, None, :], axis=2).ravel())
        mean_vector = np.exp(1j * phases[va]).mean(axis=0)
        diagnostics[room] = {
            'mean_x_mm': float(y[va, 0].mean()), 'std_x_mm': float(y[va, 0].std()),
            'dynamic_phase_rad': {f'{i}{j}': {'circular_mean': float(np.angle(z)),
                                               'circular_std': float(np.sqrt(-2 * np.log(np.clip(abs(z), 1e-300, 1.)))),
                                               'resultant_length': float(abs(z))}
                                  for (i, j), z in zip(PAIRS, mean_vector)},
        }
    signs = np.random.default_rng(SEED).choice([-1., 1.], size=(DRAWS, len(np.unique(subjects))))
    pooled = {arm: metrics(y, pred) for arm, pred in preds.items()}
    for arm in arms[1:]:
        pooled[arm]['x_rmse_gain_mm'] = pooled['constant']['rmse_xyz_mm'][0] - pooled[arm]['rmse_xyz_mm'][0]
        pooled[arm]['paired_sign_flip'] = sign_flip(y, preds['constant'], preds[arm], subjects, signs)
    hits = [arm for arm in ('A_dynamic', 'C_bartlett')
            if pooled[arm]['x_rmse_gain_mm'] >= 5. and pooled[arm]['paired_sign_flip']['p_value'] < 0.05]
    control = pooled[SHUFFLE]
    return {'protocol': {'rooms': list(ROOMS), 'recordings': len(y), 'subjects': len(np.unique(subjects)),
                         'mat_frames': len(y) * len(TARGET_FRAMES), 'target_frames_zero_based': TARGET_FRAMES.tolist(),
                         'units': 'ground truth meters converted to millimeters', 'device': 'CPU', 'workers': WORKERS,
                         'alphas': ALPHAS, 'ridge_selection': 'training-only RidgeCV efficient LOOCV, alpha per axis',
                         'test': 'two-sided Monte Carlo sign flips on paired per-subject X MSE gain; add-one p; unadjusted',
                         'random_seed': SEED, 'sign_flip_draws': DRAWS, 'hard_elapsed_limit_s': BUDGET_S,
                         'invalid_packet_entries': int(invalid.sum()), 'all_invalid_frame_cells_zero_filled': int(empty.sum()),
                         'constant_root_frame_mean_3d_error_mm': float(np.mean(root_frame_errors))},
            'level1_within_room': within,
            'level2_loro': {'pooled_oof': pooled, 'by_held_room': cross_folds},
            'level3_room_diagnostics': diagnostics,
            'level4_shuffle_control': {'x_rmse_not_better_than_constant': bool(control['x_rmse_gain_mm'] <= 0),
                                       'meets_h1_numeric_rule': bool(control['x_rmse_gain_mm'] >= 5 and control['paired_sign_flip']['p_value'] < 0.05)},
            'h1': {'supported': bool(hits), 'qualifying_arms': hits, 'min_rmse_gain_mm': 5., 'p_lt': 0.05}}


def fmt(x):
    return '—' if x is None else f'{x:.3f}'


def render(s):
    info = s['protocol']
    rows = ['# Dynamic AoA Probe — E01–E03', '',
            f"{info['recordings']} recordings, {info['subjects']} subjects, {info['mat_frames']} raw CSI frames; CPU, "
            f"{s['elapsed_s']:.1f} s (including tests; before final report write).",
            'GT meters → mm; CSI filenames use GT index + 1. No held-room labels enter LORO model fitting or scaling.',
            f"Framewise constant-root 3D mean error (unit sanity check): {info['constant_root_frame_mean_3d_error_mm']:.2f} mm. "
            'This is not the clip-mean X RMSE.',
            f"Invalid amp/phase packet entries excluded: {info['invalid_packet_entries']}; "
            f"all-invalid frame/antenna/subcarrier cells zero-filled: {info['all_invalid_frame_cells_zero_filled']}.",
            '', 'A: dynamic cross-phase (51-D). B: raw cross-phase (51-D). C: dynamic Bartlett spectrum (19-D).',
            'RidgeCV selects an alpha per axis using training-only LOOCV; its outer validation sets never fit the scaler.',
            '', '## Level 1 — Within-room subject GroupKFold', '',
            '| Room | Arm | Pooled X RMSE (mm) | Pooled Pearson r |', '|---|---|---:|---:|']
    for room, details in s['level1_within_room'].items():
        for arm, m in details['pooled_oof'].items():
            rows.append(f"| {room} | {arm} | {fmt(m['rmse_xyz_mm'][0])} | {fmt(m['pearson_x'])} |")
    rows += ['', 'Each room has five folds. Pearson r is undefined for a constant within a fold; pooled baseline r can reflect changing fold means.',
             '', '## Level 2 — Cross-room LORO (and Level 4 shuffle control)', '',
             '| Arm | Overall X RMSE | Overall X MAE | E01 RMSE / MAE | E02 RMSE / MAE | E03 RMSE / MAE | RMSE gain | Paired p |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    loro = s['level2_loro']
    for arm, m in loro['pooled_oof'].items():
        byroom = ' | '.join(f"{fold[arm]['rmse_xyz_mm'][0]:.3f} / {fold[arm]['mae_xyz_mm'][0]:.3f}"
                            for fold in loro['by_held_room'].values())
        p = m.get('paired_sign_flip', {}).get('p_value')
        p_text = '—' if p is None else f'{p:.5f}'
        rows.append(f"| {arm} | {fmt(m['rmse_xyz_mm'][0])} | {fmt(m['mae_xyz_mm'][0])} | {byroom} | "
                    f"{fmt(m.get('x_rmse_gain_mm'))} | {p_text} |")
    rows += ['', 'All errors and gains above are in mm. Y/Z metrics and fold alphas are in summary.json.',
             'Paired two-sided sign flips use each subject’s mean squared X-error difference (N=30; 10,000 draws, seed 42, add-one p). No multiplicity correction.',
             'The shuffle permutes training-recording XYZ labels independently per LORO fold; it never permutes test labels.',
             'Shuffle X RMSE no better than constant: ' + ('yes.' if s['level4_shuffle_control']['x_rmse_not_better_than_constant'] else 'no; inspect the size and p-value of the apparent gain.'),
             '', '## Level 3 — Room diagnostics', '',
             '| Room | X mean (mm) | X SD (mm) | Pair 01 mean / SD (rad) | Pair 12 mean / SD (rad) | Pair 02 mean / SD (rad) |',
             '|---|---:|---:|---:|---:|---:|']
    for room, d in s['level3_room_diagnostics'].items():
        pairs = ' | '.join(f"{v['circular_mean']:.3f} / {v['circular_std']:.3f}" for v in d['dynamic_phase_rad'].values())
        rows.append(f"| {room} | {fmt(d['mean_x_mm'])} | {fmt(d['std_x_mm'])} | {pairs} |")
    rows += ['', 'Each clip contributes one dynamic phase per pair. Room summaries are descriptive; they do not isolate RF-chain offsets from other room effects.',
             '', '## H1 decision', '',
             'H1 requires A or C to improve pooled LORO X RMSE by at least 5.0 mm versus the constant and have paired p < 0.05.',
             ('**H1 supported under this protocol:** ' + ', '.join(s['h1']['qualifying_arms']) + '.'
              if s['h1']['supported'] else
              '**H1 falsified under this protocol.** Close the tested zero-label cross-room X route; proceed to few-shot target-room calibration or fine-tuning.')]
    return '\n'.join(rows) + '\n'


def experiment(start):
    summary = evaluate(*extract(start))
    summary['elapsed_s'] = time.monotonic() - start
    report = render(summary)
    (OUT / 'report.md').write_text(report, encoding='utf-8')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--experiment-worker':
        raise SystemExit('Run this script without arguments to use the shared watchdog.')
    experiment(float(sys.argv[2]))
