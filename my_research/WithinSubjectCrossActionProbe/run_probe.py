"""Nested within-subject leave-one-action Ridge from the Step 14 cache loader."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
# Step 14 uses a directory-local absolute import of model.py.
sys.path.insert(0, str(HERE.parent / 'RoomCalibProbe'))
try:
    from my_method.RoomCalibProbe import run_probe as step14
finally:
    sys.path.pop(0)

shared = step14.shared
data = step14.data
BASE = 'constant_subject_geom_median'
FULL = 'within_subject_loo_full'
AMP = 'within_subject_loo_amp'
PHASE = 'within_subject_loo_cross_phase'
SHUFFLE = 'within_subject_loo_full_test_shuffle'
LOCAL = 'within_recording_35_15_full'
VIEWS = {'full_171': slice(0, 171), 'amp_only': slice(0, 57), 'cross_phase_only': slice(57, 171)}
ARMS = dict(zip(VIEWS, (FULL, AMP, PHASE)))
ALPHAS = (10, 100, 1000, 10000)


def read_record(key):
    data.validate_key(key)
    return step14.read_record(key)


def feature_views(x):
    if x.shape[-1] != 171:
        raise ValueError('Expected 171 cached features')
    return {name: x[..., slab] for name, slab in VIEWS.items()}


@dataclass(frozen=True)
class Ridge:
    mu: np.ndarray
    sigma: np.ndarray
    intercept: np.ndarray
    weights: np.ndarray

    def predict(self, x):
        return ((x - self.mu) / self.sigma) @ self.weights + self.intercept

    def predict_ordered_and_shuffled(self, x, perm):
        return self.predict(x), self.predict(x[perm])


def ridge_grid(x, y, alphas=ALPHAS):
    """One train-only standardization and Gram matrix for the requested alpha grid."""
    x = x.reshape(-1, x.shape[-1]).astype(np.float64)
    y = y.reshape(-1, 51).astype(np.float64)
    mu, sigma = x.mean(0), x.std(0).clip(1e-6)
    center = y.mean(0)
    x = (x-mu)/sigma
    gram, rhs = x.T @ x, x.T @ (y-center)
    eye = np.eye(gram.shape[0])
    return {a: Ridge(mu, sigma, center, cho_solve(cho_factor(gram + a*eye, check_finite=False),
                                                   rhs, check_finite=False)) for a in alphas}


def rel_mpjpe_mm(p, y):
    return float(np.linalg.norm((p-y)[..., :48].reshape(-1, 16, 3), axis=-1).mean() * (16000/17))


def action_splits(test):
    if not 0 <= test < 27:
        raise ValueError('Expected test recording index in [0,26]')
    outer_train = np.delete(np.arange(27), test)
    inner = [(np.setdiff1d(outer_train, valid), valid) for valid in np.array_split(outer_train, 5)]
    return outer_train, inner


def fold_baseline(y_train):
    pose = shared.geometric_median(shared.prepend_root(y_train), tol=1e-6, max_iter=50)
    return np.r_[pose[1:].ravel(), np.zeros(3)]


def fit_loo_view(x, y, test):
    """Select alpha by mean validation MPJPE over 26 recordings (equal clip weights)."""
    if x.shape[:2] != (27,50) or y.shape != (27,50,51):
        raise ValueError('Expected 27 recording-local 50-frame samples')
    outer_train, inner = action_splits(test)
    cv_mm = dict.fromkeys(ALPHAS, 0.)
    for fit, val in inner:
        for a, model in ridge_grid(x[fit], y[fit]).items():
            cv_mm[a] += rel_mpjpe_mm(model.predict(x[val]), y[val]) * len(val) / len(outer_train)
    alpha = min(ALPHAS, key=cv_mm.__getitem__)
    return alpha, cv_mm, ridge_grid(x[outer_train], y[outer_train])


def suffix_stats(pred, truth):
    """Step 12 definitions on 15 frames (its summarize indexes all 50 explicitly)."""
    if pred.shape != truth.shape or pred.shape[1:] != (15,51) or not np.isfinite(pred).all():
        raise ValueError('Expected finite matching 15-frame suffix arrays')
    pred, truth = pred.astype(np.float64), truth.astype(np.float64)
    p, y = shared.prepend_root(pred), shared.prepend_root(truth)
    delta = p-y
    centered = delta-delta.mean(1, keepdims=True)
    zero = y-y.mean(1, keepdims=True)
    return dict(relative=np.linalg.norm(delta, axis=-1).mean((1,2)), pa=shared.pa_per_recording(pred, truth),
                rel_dyn=np.linalg.norm(centered, axis=-1).sum((1,2)), rel_zero=np.linalg.norm(zero, axis=-1).sum((1,2)),
                root_dyn=np.linalg.norm(pred[...,48:]-truth[...,48:], axis=-1).mean(1),
                root_zero=np.linalg.norm(truth[...,48:], axis=-1).mean(1))


def paired_tests(scores):
    pairs = ((FULL,BASE),(FULL,SHUFFLE),(AMP,BASE),(PHASE,BASE),(FULL,AMP))
    people = sorted(step14.SUBJECTS)
    signs = np.random.default_rng(42).choice((-1.,1.), (10000,len(people)))
    rows = []
    for arm, ref in pairs:
        for metric in shared.ENDPOINTS:
            left, right = (scores[k]['by_subject'] for k in (arm,ref))
            d = np.array([left[s][metric]-right[s][metric] for s in people])
            obs = d.mean()
            p = (1+np.count_nonzero(np.abs(signs @ d / len(people)) >= abs(obs)-1e-12))/(len(signs)+1)
            rows.append(dict(arm=arm, reference=ref, metric=metric, mean_delta=float(obs), p=float(p),
                             subjects=len(people), subject_deltas=dict(zip(people,d.tolist()))))
    adjusted = 0.
    for i,row in enumerate(sorted(rows,key=lambda r:r['p'])):
        adjusted = max(adjusted,min(1.,(len(rows)-i)*row['p']))
        row['p_holm'] = adjusted
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'within_subject_probe_E01_E03.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output path')
    start = time.perf_counter()
    x,y = map(np.stack,zip(*(read_record(k) for k in data.KEYS)))
    print(f'Validated {len(x)} records and label agreement', flush=True)
    perm = shared.permutations(len(x))
    pred = {a:np.full(y.shape,np.nan) for a in (BASE,*ARMS.values(),SHUFFLE)}
    fixed = {a:{alpha:np.full(y.shape,np.nan) for alpha in ALPHAS} for a in ARMS.values()}
    suffix = np.full((len(y),15,51),np.nan)
    selections = {}
    hist = {a:dict.fromkeys(ALPHAS,0) for a in ARMS.values()}
    for i,(s,ids) in enumerate(step14.SUBJECTS.items(),1):
        if tuple(data.KEYS[k][2] for k in ids) != data.ACTIONS:
            raise ValueError('Expected exactly one recording per action in canonical order')
        ys = y[ids]
        views = feature_views(x[ids])
        selections[s] = {}
        for test,j in enumerate(ids):
            train,_ = action_splits(test)
            pred[BASE][j] = fold_baseline(ys[train])
            xr = views['full_171'][test]
            mdl = ridge_grid(xr[:35],ys[test,:35],(10,))[10]
            suffix[j] = mdl.predict(xr[35:])
            log = {}
            for view,a in ARMS.items():
                v = views[view]
                alpha, cv, models = fit_loo_view(v,ys,test)
                hist[a][alpha] += 1
                log[a] = dict(alpha=alpha, inner_cv_mpjpe_mm=cv)
                if a == FULL:
                    pred[a][j],pred[SHUFFLE][j] = models[alpha].predict_ordered_and_shuffled(v[test],perm[j])
                else:
                    pred[a][j] = models[alpha].predict(v[test])
                for k,m in models.items():
                    fixed[a][k][j] = pred[a][j] if k == alpha else m.predict(v[test])
            selections[s][data.KEYS[j][2]] = log
        if i % 5 == 0:
            print(f'{i}/30 subjects ({time.perf_counter()-start:.1f}s)', flush=True)
    scores = {a:shared.report(shared.summarize(p,y)) for a,p in pred.items()}
    sensitivity = {a:{k:shared.report(shared.summarize(p,y)) for k,p in by_alpha.items()}
                   for a,by_alpha in fixed.items()}
    reference = shared.report(suffix_stats(suffix,y[:,35:]))
    protocol = dict(seed=42, rooms=data.ROOMS, subjects=len(step14.SUBJECTS), recordings=len(y),
                    fit_recordings=26, test_recordings=1, inner_folds=5,
                    selection='contiguous action-ordered validation folds, pooled validation relative MPJPE; ties choose smallest alpha',
                    alphas=ALPHAS, views={n:[s.start,s.stop] for n,s in VIEWS.items()},
                    loo_uses_same_subject_labels=True, suffix_fit_frames=35, suffix_eval_frames=15, suffix_alpha=10,
                    cached_normalization='Step 13 per-recording unlabeled demean/RMS precedes train-only z-score',
                    root_target='cached root displacement centered over full 297 frames; direct Ridge prediction',
                    tests='30 subjects, 10000 two-sided paired sign flips, joint Holm on 15 tests',
                    reads_e04=False, reads_raw_mat=False, reads_env_lag4=False, reads_old_csi_cache=False)
    result = dict(protocol=protocol, loo_action=scores, fixed_alpha=sensitivity, within_recording={LOCAL:reference},
                  selected_alpha_counts=hist, selections=selections, paired_tests=paired_tests(scores),
                  elapsed_seconds=time.perf_counter()-start)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    shared.atomic_json(args.out,result)
    print(f'Saved {args.out} in {result["elapsed_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
