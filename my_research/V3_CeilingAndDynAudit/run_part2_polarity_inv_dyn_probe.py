"""Matched-frame, source-only ridge probes for polarity-invariant Doppler."""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_common import (DATA_ROOT, DRAWS, FRAMES, GEMINI, KEYS, PERSON, ROOM,
                          ROOMS, SEED, loro_splits, safe_input, write_json)

CACHE = GEMINI / 'SpecCNNProtoProbe' / 'spec2d_E01_E03.npz'
ALPHAS = np.logspace(-1, 4, 6)
NFFT = 128
EDGES = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                  15, 16, 18, 22, 26, 31, 38, 45, 54, 64])
LIMBS = (2, 3, 5, 6, 12, 13, 15, 16)
TARGETS = ('T_speed', 'T_limb_ext', 'T_pelvis_y_dyn', 'T_rel_norm_dyn', 'T_signed_rel_xyz')
BLOCKS = tuple(slice(i, i+1) for i in range(4)) + (slice(4, 55),)


def fold_doppler(power):
    """FFT order: DC at zero, unpaired Nyquist included once."""
    n = power.shape[-1]
    k = np.arange(1, (n+1)//2)
    folded = power[..., k] + power[..., -k]
    return folded if n % 2 else np.concatenate((folded, power[..., n//2:n//2+1]), axis=-1)


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def context(x):
    idx = (np.arange(x.shape[1])[:, None] + np.arange(-2, 3)).clip(0, x.shape[1]-1)
    return center(x[:, idx].reshape(len(x), x.shape[1], -1))


def features():
    with np.load(safe_input(CACHE), allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['keys'], KEYS)
        np.testing.assert_array_equal(cache['edges'], EDGES)
        np.testing.assert_array_equal(cache['done'], np.ones(len(KEYS), dtype=bool))
        if cache['version'].item() != 'spec2d-v1' or Path(cache['dataset_root'].item()) != DATA_ROOT:
            raise ValueError('Unexpected spectrum provenance')
        packed = cache['features']
    if packed.shape != (810, 5, 24, 50) or not np.isfinite(packed).all() or (packed < 0).any():
        raise ValueError('Invalid source spectrum')
    # STFT windows use 100 Hz packets; each zero-based GT frame spans ten packets.
    windows = (np.linspace(0, 2970-NFFT, 50).round() + (NFFT-1)/2) / 10
    target = FRAMES + .45  # center of packet offsets 0…9 in GT frame
    hi = np.searchsorted(windows, target)
    w = (target - windows[hi-1]) / (windows[hi] - windows[hi-1])
    power = np.expm1(packed.transpose(0, 3, 1, 2).astype(np.float64))
    power = (1-w[None, :, None, None])*power[:, hi-1] + w[None, :, None, None]*power[:, hi]
    # Channel 0 is actual folded complex-CSI power. Dispersion channels are excluded from energy.
    p = power[:, :, 0, :]
    energy = p.sum(axis=-1)
    f = (EDGES[:-1] + 1 + EDGES[1:]) * (50/NFFT)
    centroid = np.divide(p @ f, energy, out=np.zeros_like(energy), where=energy > 0)
    variance = np.divide(np.sum(p*(f-centroid[..., None])**2, axis=-1), energy,
                         out=np.zeros_like(energy), where=energy > 0)
    bands = [p[..., i:i+8].sum(axis=-1) for i in (0, 8, 16)]
    diff = np.diff(energy, axis=1, prepend=energy[:, :1])
    envelope = np.stack((energy, *bands, diff, centroid, np.sqrt(variance)), axis=-1)
    inputs = {'F_sym_doppler': context(np.log1p(power).reshape(810, 50, -1)),
              'F_energy_env': context(envelope)}
    meta = dict(path=str(CACHE), version='spec2d-v1', nfft=NFFT, sample_hz=100,
                channels=['complex CSI mean','complex CSI SD','cross-antenna conjugate mean',
                          'cross-antenna conjugate SD','amplitude mean'],
                spectrum='Window-local mean removal, Hann, no DC, folded +/- power, Nyquist once. No fitted room normalization.',
                alignment='Interpolate linear-power band statistics from STFT window centers to GT frame packet centers. 128-packet windows overlap; exact single-frame motion is unresolved.',
                window_centers_frame_units=windows.tolist(), target_frame_centers=target.tolist(),
                band_bin_edges=EDGES.tolist(), energy_bin_groups=[EDGES[i:i+9].tolist() for i in (0,8,16)],
                energy='Complex-CSI link-mean power. Low/mid/high split the 24 bands into 8/8/8. Spectral moments use band midpoints.',
                dimensions={k: v.shape[-1] for k, v in inputs.items()})
    return inputs, meta


def dynamic_targets(gt):
    rel = gt - gt[:, :, :1]
    signed = center(rel)
    speed = np.linalg.norm(np.diff(gt, axis=1), axis=-1).mean(axis=-1)
    speed = np.concatenate((speed[:, :1], speed), axis=1)
    extension = np.linalg.norm(rel[:, :, LIMBS], axis=-1).mean(axis=-1)
    scalars = np.stack((speed, extension, gt[:, :, 0, 1],
                        np.linalg.norm(signed.reshape(len(gt), gt.shape[1], -1), axis=-1)), axis=-1)
    return np.concatenate((center(scalars), signed.reshape(len(gt), gt.shape[1], -1)), axis=-1)


def outer_splits():
    for held, train, test in loro_splits():
        yield 'cross_room', held, train, test
    for room in ROOMS:
        ids = np.flatnonzero(ROOM == room)
        for fold, (tr, va) in enumerate(GroupKFold(5).split(ids, groups=PERSON[ids]), 1):
            yield 'within_room', f'{room}/{fold}', ids[tr], ids[va]


def rows(arr, indices):
    return arr[indices].reshape(-1, arr.shape[-1])


def basis(x, y, train):
    xtr = rows(x, train)
    scaler = StandardScaler().fit(xtr)
    a = scaler.transform(xtr)
    ev, vec = eigh(a.T @ a, check_finite=False)
    rhs = a.T @ rows(y, train)
    return scaler, ev.clip(min=0), vec, vec.T @ rhs, a


def tune(x, y, train):
    losses = np.zeros((len(ALPHAS), len(TARGETS)))
    for tr, va in GroupKFold(3).split(train, groups=PERSON[train]):
        source, valid = train[tr], train[va]
        scaler, ev, vec, rhs, _ = basis(x, y, source)
        a, b = scaler.transform(rows(x, valid)) @ vec, rows(y, valid)
        gram, cross = a.T @ a, a.T @ b
        for i, alpha in enumerate(ALPHAS):
            w = rhs / (ev[:, None] + alpha)
            err = (w*(gram @ w - 2*cross)).sum(axis=0)
            losses[i] += [err[s].sum() for s in BLOCKS]
    return ALPHAS[losses.argmin(axis=0)]


def fit_fold(x, y, train, test, alpha, shuffled_labels=None):
    scaler, ev, vec, rhs, a = basis(x, y, train)
    penalties = np.concatenate([np.full(s.stop-s.start, value) for s, value in zip(BLOCKS, alpha)])
    b = scaler.transform(rows(x, test)) @ vec
    def predict(projected):
        pred = b @ (projected / (ev[:, None] + penalties))
        return center(pred.reshape(len(test), x.shape[1], -1))
    regular = predict(rhs)
    shuffled = None if shuffled_labels is None else predict(vec.T @ (a.T @ rows(y, shuffled_labels)))
    return regular, shuffled


def evaluate(pred, truth):
    p, y = pred[:, :, :4], truth[:, :, :4]
    product = (p*y).sum(axis=1)
    denom = np.sqrt((p*p).sum(axis=1)*(y*y).sum(axis=1))
    pearson = np.divide(product, denom, out=np.zeros_like(product), where=denom > 1e-12)
    pvec, yvec = pred[:, :, 4:], truth[:, :, 4:]
    dot = (pvec*yvec).sum(axis=-1)
    norm = np.linalg.norm(pvec, axis=-1)*np.linalg.norm(yvec, axis=-1)
    cos = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 1e-12).mean(axis=1)
    error = (pred-truth)**2
    return dict(correlation=np.column_stack((pearson, cos)),
                sse=np.column_stack([error[:, :, s].sum(axis=(1, 2)) for s in BLOCKS]),
                energy=np.column_stack([(truth[:, :, s]**2).sum(axis=(1, 2)) for s in BLOCKS]))


def summarize(scores):
    def group(mask):
        corr = scores['correlation'][mask].mean(axis=0)
        sse, energy = scores['sse'][mask].sum(axis=0), scores['energy'][mask].sum(axis=0)
        r2 = 1-np.divide(sse, energy, out=np.ones_like(sse), where=energy > 1e-12)
        return {target: {'cosine' if j == 4 else 'pearson_r': float(corr[j]), 'r2': float(r2[j])}
                for j, target in enumerate(TARGETS)}
    by_subject = {s: group(PERSON == s) for s in np.unique(PERSON)}
    def macro(subjects):
        return {t: {m: float(np.mean([by_subject[s][t][m] for s in subjects]))
                    for m in by_subject[subjects[0]][t]} for t in TARGETS}
    return dict(overall=macro(sorted(by_subject)), pooled=group(np.ones(len(KEYS), bool)),
                by_room={r: macro(np.unique(PERSON[ROOM == r])) for r in ROOMS}, by_subject=by_subject)


def paired(results):
    people = np.unique(PERSON)
    assert len(people) == 30
    signs = np.random.default_rng(SEED).choice((-1., 1.), size=(DRAWS, len(people)))
    tests = []
    for feature, protocols in results.items():
        scores = protocols['cross_room']
        left = scores['model']['by_subject']
        right = scores['recording_frame_shuffle']['by_subject']
        for target in TARGETS[:4]:
            for metric in ('pearson_r', 'r2'):
                delta = np.array([left[s][target][metric] - right[s][target][metric] for s in people])
                observed = delta.mean()
                p = (1+np.count_nonzero(np.abs(signs @ delta / len(delta)) >= abs(observed)-1e-12))/(DRAWS+1)
                tests.append(dict(feature=feature, target=target, metric=metric, delta=float(observed),
                                  wins=int((delta > 0).sum()), n=len(people), raw_p=p))
    adjusted = 0.
    for i, row in enumerate(sorted(tests, key=lambda row: row['raw_p'])):
        adjusted = max(adjusted, min(1., (len(tests)-i)*row['raw_p']))
        row['holm_p'] = adjusted
    return tests


def run():
    inputs, meta = features()
    gt = np.stack([np.load(safe_input(DATA_ROOT.joinpath(*key, 'ground_truth.npy')),
                           allow_pickle=False)[FRAMES] for key in KEYS]).astype(float)*1000
    if gt.shape != (810, 50, 17, 3) or not np.isfinite(gt).all():
        raise ValueError('Invalid GT')
    y = dynamic_targets(gt)
    np.testing.assert_allclose(y.mean(axis=1), 0, atol=1e-5)
    results, selected = {}, {}
    for feature, x in inputs.items():
        predictions = {split: {'model': np.full_like(y, np.nan)} for split in ('within_room','cross_room')}
        for control in ('recording_frame_shuffle', 'label_shuffle'):
            predictions['cross_room'][control] = np.full_like(y, np.nan)
        selected[feature] = {}
        for i, (split, label, train, test) in enumerate(outer_splits()):
            assert not (set(PERSON[train]) & set(PERSON[test]))
            alpha = tune(x, y, train)
            selected[feature][label] = dict(zip(TARGETS, alpha.tolist()))
            rng = np.random.default_rng(SEED+i)
            cross = split == 'cross_room'
            # Reassign full training sequences. Use a derangement to eliminate unchanged labels.
            order = rng.permutation(train) if cross else None
            shuffled_labels = np.empty_like(train) if cross else None
            if cross:
                shuffled_labels[np.searchsorted(train, order)] = np.roll(order, 1)
            pred, shuffled = fit_fold(x, y, train, test, alpha, shuffled_labels)
            arms = predictions[split]
            arms['model'][test] = pred
            if cross:
                arms['label_shuffle'][test] = shuffled
                perm = np.array([rng.permutation(y.shape[1]) for _ in test])
                arms['recording_frame_shuffle'][test] = pred[np.arange(len(test))[:, None], perm]
            print(feature, split, label, alpha.tolist(), flush=True)
        results[feature] = {}
        for split, arms in predictions.items():
            results[feature][split] = {}
            for name, p in arms.items():
                if not np.isfinite(p).all():
                    raise ValueError(f'Missing OOF rows in {feature}/{split}/{name}')
                results[feature][split][name] = summarize(evaluate(p, y))
    output = dict(feature_provenance=meta, target_names=TARGETS, limb_joint_indices=LIMBS,
                  alpha_grid=ALPHAS.tolist(), selected_alpha=selected, scores=results,
                  paired_tests=paired(results), seed=SEED, permutations=DRAWS,
                  holm_family='One family of 16 paired tests across two features, four scalar targets and two metrics.',
                  tuning='Inner 3-fold GroupKFold on source subjects, train-only StandardScaler, per-target MSE.',
                  aggregation='Per-clip Pearson or per-frame cosine averaged by subject first. Dynamic R2 relative to zero; subject macro for paired inference, pooled also recorded.',
                  speed_boundary='First frame duplicates the first valid forward displacement. All targets are clip centered.')
    write_json('part2_dynamic.json', output)


if __name__ == '__main__':
    run()
