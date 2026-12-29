"""Step 12b: held-label GT-SSM oracle; no deployable inference claim."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.SSMDecodeScreen import train_eval as step12
from my_method.SSMDecodeScreen.build_cache import validate_key

SCALE_ENV = 'gt_ssm_scale_inv_plus_env'
SCALE_ZERO = 'gt_ssm_scale_inv_zero_env'
METRIC_ENV = 'gt_ssm_metric_plus_env'
ARMS = (SCALE_ENV, SCALE_ZERO, METRIC_ENV)
MODES = ('original', *step12.CONTROLS[1:])
EPS = 1e-8
ARCHIVE = HERE.parent / 'SSMDecodeScreen' / 'ssm_decode_E01_E03.json'


def safe_cosine_ssm(x):
    centered = x - x.mean(0)
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = np.divide(centered, norm, out=np.zeros_like(centered), where=norm > EPS)
    return np.clip(unit @ unit.T, -1., 1.)


def rbf_ssm(dist, sigma=None):
    upper = dist[np.triu_indices(len(dist), k=1)]
    nonzero = upper[upper > EPS]
    if not nonzero.size:
        return np.zeros_like(dist)
    return np.exp(-dist / (np.median(nonzero) if sigma is None else sigma))


def gt_ssms(y_rel, y_root_dyn):
    rel = np.asarray(y_rel, dtype=np.float64)
    root = np.asarray(y_root_dyn, dtype=np.float64)
    if rel.shape != (50, 16, 3) or root.shape != (50, 3):
        raise ValueError('Expected one recording: [50,16,3] and [50,3]')
    if not (np.isfinite(rel).all() and np.isfinite(root).all()):
        raise ValueError('Nonfinite oracle labels')
    dist_rel = np.linalg.norm(rel[:, None] - rel[None, :], axis=-1).mean(-1)
    dist_root = np.linalg.norm(root[:, None] - root[None, :], axis=-1)
    rel_cos = safe_cosine_ssm(rel.reshape(50, 48))
    root_cos = safe_cosine_ssm(root)
    return tuple(np.stack((rel_cos, rbf_ssm(dist_rel, a), root_cos, rbf_ssm(dist_root, b)))
                 .astype(np.float32) for a, b in ((None, None), (0.15, 0.10)))


def oracle_record(key):
    validate_key(key)
    record = step12.load_record(step12.CACHE, key)
    y_rel, root = record['y_rel'], record['y_root_dyn']
    scale_inv, metric = gt_ssms(y_rel, root)
    return record['env_lag4'], scale_inv, metric, np.concatenate((y_rel.reshape(50, 48), root), axis=-1)


def arm_inputs(arm, scaled_env, scale_inv, metric):
    if arm == SCALE_ENV:
        return scaled_env, scale_inv
    if arm == SCALE_ZERO:
        return torch.zeros_like(scaled_env), scale_inv
    if arm == METRIC_ENV:
        return scaled_env, metric
    raise ValueError(arm)


def paired_tests(scores):
    pairs = [(a, 'original', step12.BASE, 'original') for a in ARMS]
    pairs.extend((a, 'original', a, m) for a in ARMS for m in MODES[1:])
    pairs.extend(((METRIC_ENV, 'original', SCALE_ENV, 'original'),
                  (SCALE_ENV, 'original', SCALE_ZERO, 'original')))
    people = sorted(s for group in step12.PEOPLE.values() for s in group)
    signs = np.random.default_rng(step12.SEED).choice((-1., 1.), (10000, len(people)))
    rows = []
    for arm, mode, ref, ref_mode in pairs:
        left, right = (scores[a][m]['by_subject'] for a, m in ((arm, mode), (ref, ref_mode)))
        for metric in step12.ENDPOINTS:
            d = np.array([left[s][metric] - right[s][metric] for s in people])
            obs = d.mean()
            p = (1 + np.count_nonzero(np.abs(signs @ d / len(d)) >= abs(obs)-1e-12)) / (len(signs)+1)
            rows.append(dict(arm=arm, mode=mode, reference=ref, reference_mode=ref_mode,
                             metric=metric, subjects=len(d), mean_delta=float(obs),
                             subject_deltas=dict(zip(people, d.tolist())), p=float(p)))
    prev = 0.
    for i, row in enumerate(sorted(rows, key=lambda row: row['p'])):
        prev = max(prev, min(1., (len(rows)-i)*row['p']))
        row['p_holm'] = prev
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'gt_ssm_oracle_E01_E03.json')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh --out path')
    start = time.perf_counter()
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    archive = json.loads(ARCHIVE.read_text(encoding='utf-8'))
    if archive['protocol']['recordings'] != len(step12.KEYS):
        raise ValueError('Step 12 reference coverage mismatch')
    data = [oracle_record(key) for key in step12.KEYS]
    env, scale_inv, metric, labels = (np.stack(items) for items in zip(*data))
    del data
    env, scale_inv, metric, y = (torch.from_numpy(a).to(device) for a in (env, scale_inv, metric, labels))
    perm = torch.from_numpy(step12.permutations(len(labels))).to(device)
    people = np.asarray(step12.KEYS)[:, 1]
    predictions = {a: {m: np.full_like(labels, np.nan) for m in MODES} for a in ARMS}
    predictions[step12.BASE] = {'original': np.full_like(labels, np.nan)}
    ckpts = args.out.parent / 'checkpoints' / args.out.stem
    ckpts.mkdir(parents=True, exist_ok=True)
    folds = {}
    for room in step12.ROOMS:
        fold = step12.split_fold(room)
        fit, select, held = (np.flatnonzero(np.isin(people, fold[s])) for s in ('fit', 'select', 'held'))
        if (len(fit), len(select), len(held)) != (432, 108, 270):
            raise ValueError('Unexpected fold sizes')
        archived_fold = archive['folds'][room]
        if any(tuple(archived_fold['subjects'][s]) != fold[s] for s in fold):
            raise ValueError('Step 12 reference split mismatch')
        anchor = step12.geometric_median(step12.prepend_root(labels[fit]), tol=1e-6, max_iter=50)[1:]
        np.testing.assert_allclose(anchor, archived_fold['median_rel'], rtol=0, atol=1e-7)
        predictions[step12.BASE]['original'][held] = np.r_[anchor.ravel(), np.zeros(3)]
        mu, sigma = step12.fold_scale(env, fit)
        scaled_env = step12.scale_env(env, mu, sigma)
        folds[room] = dict(subjects=fold, median_rel=anchor.tolist(), env_mu=mu.tolist(),
                           env_sigma=sigma.tolist(), arms={})
        for arm in ARMS:
            print(f'{room} / {arm}', flush=True)
            e, ssm = arm_inputs(arm, scaled_env, scale_inv, metric)
            model, training = step12.train(e, ssm, y, fit, select, anchor,
                                          ckpts/f'{room}_{arm}.pt', step12.EPOCHS)
            if training['parameters'] != 76329:
                raise ValueError('Unexpected decoder parameter count')
            for mode, buf in predictions[arm].items():
                buf[held] = step12.predict(model, e[held], ssm[held], mode, perm[held])
            folds[room]['arms'][arm] = training
            step12.atomic_json(args.out.with_suffix('.progress.json'), dict(folds=folds))
    scores = {a: {m: step12.report(step12.summarize(p, labels)) for m, p in modes.items()}
              for a, modes in predictions.items()}
    result = dict(protocol=dict(oracle_uses_held_labels=True, deployable=False, rooms=step12.ROOMS,
                                recordings=len(labels), seed=step12.SEED, epochs=step12.EPOCHS,
                                batch_size=step12.BATCH, optimizer='AdamW', lr=1e-3, weight_decay=1e-2,
                                schedule='cosine', max_grad_norm=1., root_loss_weight=.25,
                                selection='minimum select relative MPJPE', device=str(device),
                                torch_version=str(torch.__version__), fit_only_env_scale=True,
                                zero_env_after_scaling=True, metric_rbf_sigmas_m=[.15, .10],
                                static_threshold=EPS, cache=str(step12.CACHE), reads_e04=False,
                                reads_raw_mat=False, uses_old_csi_cache=False,
                                inference='30 subjects; 10000 two-sided paired sign flips; joint Holm on 33 tests'),
                  folds=folds, held=scores,
                  archived_step12=dict(path=str(ARCHIVE), arm=step12.PRIMARY,
                                       held=archive['held'][step12.PRIMARY]),
                  paired_tests=paired_tests(scores), elapsed_seconds=time.perf_counter()-start)
    step12.atomic_json(args.out, result)
    print(f'Saved {args.out} ({result["elapsed_seconds"]:.1f} s)', flush=True)


if __name__ == '__main__':
    main()
