"""Recording-local complex spatial CSI features and nested closed-form ridge."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import fft, linalg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.DopplerPhysicalAudit.audit import (  # noqa: E402
    ACTIONS, DATASET_ROOT, DEFAULT_SUBJECTS, PACKETS, PAIRS, ROOMS,
    SUBJECT_ROOM, read_recording, recording_keys,
)

TARGET_FRAMES = np.linspace(10, 285, 50, dtype=int)
ALPHAS = (10., 100., 1000., 10000., 100000.)
DIMS = dict(feat_mag=288, feat_dyn_cir=384, feat_cross_phase=288, feat_combined=960)
STATIC = ('A02','A03','A07','A08','A11','A13','A14','A17','A18')
L1_ODD = 'within_recording_interleaved'
L1_BLOCK = 'within_recording_block'
L2 = 'within_room_cross_subject'
L3 = 'cross_room'
LEVELS = (L1_ODD, L1_BLOCK, L2, L3)
REL_DYN = 'recording_dynamic_recovery_pct'
REL_POOL = 'pooled_dynamic_recovery_pct'
ROOT_DYN = 'root_dynamic_recovery_pct'
ROOT_POOL = 'root_pooled_dynamic_recovery_pct'
HANN_TIME = np.hanning(64).astype(np.float32)
HANN_SUB = np.hanning(114).astype(np.float32)


def windows(lag):
    if lag not in (0, 4):
        raise ValueError('Expected CSI offset 0 or +4')
    return (10*(TARGET_FRAMES+lag)+5)[:, None] + np.arange(-32, 32)


def packet_overlap(a, b, lag=4):
    centers = windows(lag)[:,32]
    return np.abs(centers[np.asarray(a)][:, None] - centers[np.asarray(b)][None, :]) < 64


def local_splits(level):
    if level == L1_ODD:
        a, b = np.arange(0, 50, 2), np.arange(1, 50, 2)
    elif level == L1_BLOCK:
        # Centers at indices 24 and 25 are <64 packets apart. Drop index 25.
        a, b = np.arange(25), np.arange(26, 50)
    else:
        raise ValueError(level)
    return ((a,b),(b,a))


def inner_blocks(train, lag):
    for val in np.array_split(train, 5):
        pool = train[~np.isin(train, val)]
        fit = pool[~packet_overlap(pool, val, lag).any(axis=1)]
        if not len(fit):
            raise ValueError('No fit frames after packet-overlap purge')
        yield fit, val


def complex_spectrum(conj, lag):
    if conj.shape != (3, 114, PACKETS) or not np.iscomplexobj(conj):
        raise ValueError('Expected one complex [3,114,2970] recording')
    w = np.ascontiguousarray(conj[..., windows(lag)])
    w -= w.mean(axis=-1, keepdims=True)
    w *= HANN_TIME
    d = fft.fftshift(fft.fft(w, axis=-1, workers=1), axes=-1)
    return np.ascontiguousarray(np.concatenate((d[...,16:32], d[...,33:49]), axis=-1).transpose(2,0,1,3))


def pool_cross(x):
    t, c = x.shape[:2]
    parts = [a.reshape(t,c,a.shape[2],4,8).mean(axis=(2,4))
             for a in np.array_split(x,6,axis=2)]
    pooled = np.stack(parts,axis=2)
    unit = pooled / (np.abs(pooled) + 1e-6)
    return np.stack((unit.real,unit.imag),axis=-1).reshape(t,-1)


def features(d):
    if d.ndim != 4 or d.shape[1:] != (3,114,32) or not np.iscomplexobj(d):
        raise ValueError('Expected complex [T,3,114,32]')
    t = len(d)
    mag = np.log1p(np.abs(d)).reshape(t,3,6,19,16,2).mean(axis=(3,5)).reshape(t,-1)
    cir = fft.fftshift(fft.ifft(d * HANN_SUB[None,None,:,None], n=128, axis=2, workers=1), axes=2)
    cir = np.log1p(np.abs(cir[:,:,48:80])).reshape(t,3,32,4,8).mean(axis=-1).reshape(t,-1)
    gf = d[:,:,1:] * d[:,:,:-1].conj()
    xp = np.stack([d[:,a] * d[:,b].conj() for a,b in ((0,1),(0,2),(1,2))],axis=1)
    cross = np.concatenate((pool_cross(gf),pool_cross(xp)),axis=-1)
    return dict(feat_mag=mag,feat_dyn_cir=cir,feat_cross_phase=cross,
                feat_combined=np.concatenate((mag,cir,cross),axis=-1))


def read_one(root, key):
    room, subject, action = key
    if room not in ROOMS or SUBJECT_ROOM.get(subject) != room or action not in ACTIONS:
        raise ValueError(f'Recording outside E01-E03 allowlist: {key}')
    _, c, gt = read_recording(root,key)
    if gt.shape != (297,17,3) or not np.isfinite(gt).all():
        raise ValueError(f'Invalid target in {key}')
    gt = gt.astype(np.float64)
    target = gt[TARGET_FRAMES]
    rel = target[:,1:] - target[:,:1]
    root_dyn = target[:,0] - gt[:,0].mean(axis=0)
    y = np.concatenate((rel.reshape(50,48),root_dyn),axis=-1)
    x = features(complex_spectrum(c,4))
    for name,v in features(complex_spectrum(c,0)).items():
        if name in ('feat_dyn_cir','feat_cross_phase'):
            x[name+'_lag0'] = v
    if any(not np.isfinite(v).all() for v in x.values()):
        raise ValueError(f'Nonfinite feature in {key}')
    return x,y


class Ridge:
    """Fit-only moments; factor the primal or dual Gram once for the alpha grid."""
    def __init__(self, x, y):
        x, y = np.asarray(x,dtype=np.float64), np.asarray(y,dtype=np.float64)
        self.mu = x.mean(axis=0)
        sigma = x.std(axis=0)
        self.sigma = np.where(sigma > 1e-12,sigma,1.)
        self.y_mu = y.mean(axis=0)
        self.z = self.transform(x)
        self.y = y-self.y_mu
        self.dual = len(x)<x.shape[1]
        gram = self.z @ self.z.T if self.dual else self.z.T @ self.z
        self.eig, self.q = linalg.eigh(gram, check_finite=False)
        self.eig = np.maximum(self.eig,0.)
        self.rhs = self.q.T @ (self.y if self.dual else self.z.T @ self.y)

    def transform(self,x):
        return (x-self.mu)/self.sigma

    def predict(self,x,alphas):
        z = self.transform(x)
        proj = (z @ self.z.T if self.dual else z) @ self.q
        scale = np.broadcast_to(np.asarray(alphas,dtype=float), self.y_mu.shape)
        return proj @ (self.rhs/(self.eig[:,None]+scale[None,:])) + self.y_mu


def select_alpha(ridge_sets, root_masks):
    scores = np.zeros((len(ALPHAS),2))
    counts = np.zeros(2,dtype=int)
    for (model, x, y), mask in zip(ridge_sets,root_masks,strict=True):
        for i,alpha in enumerate(ALPHAS):
            error = model.predict(x,alpha)-y
            scores[i,0] += np.linalg.norm(error[:,:48].reshape(-1,16,3),axis=-1).sum()
            scores[i,1] += np.linalg.norm(error[mask,48:],axis=-1).sum()
        counts += (16*len(y),np.count_nonzero(mask))
    scores = scores/np.maximum(counts,1)
    # One alpha per task; ties prefer greater regularization. When a local
    # recording is static-root the root alpha is a placeholder (not scored).
    idx = [len(ALPHAS)-1-np.argmin(scores[::-1,i]) for i in range(2)]
    best = [ALPHAS[i] for i in idx]
    return np.repeat(best,(48,3)), dict(zip(('relative','root'),best))


def make_ridge(x,y):
    return Ridge(x.reshape(-1,x.shape[-1]),y.reshape(-1,51))


def local_predict(x,y,level,lag,perms,large):
    pred = np.full((len(y),50,51),np.nan)
    shuffled = pred.copy()
    choices = []
    for i in range(len(y)):
        entry = []
        for direction,(fit,test) in enumerate(local_splits(level)):
            inner = [(Ridge(x[i,a],y[i,a]), x[i,b], y[i,b]) for a,b in inner_blocks(fit,lag)]
            masks = [np.full(len(v),large[i],dtype=bool) for _,_,v in inner]
            alphas, info = select_alpha(inner,masks)
            model = Ridge(x[i,fit],y[i,fit])
            pred[i,test] = model.predict(x[i,test],alphas)
            if level==L1_BLOCK:
                shuffled[i,test] = model.predict(x[i,test[perms[direction][i]]],alphas)
            entry.append(info)
        choices.append(entry)
    return pred, shuffled if level==L1_BLOCK else None, choices


def people_folds(keys, level):
    people = sorted({s for _,s,_ in keys})
    if level==L2:
        for held in people:
            fit = [s for s in people if SUBJECT_ROOM[s]==SUBJECT_ROOM[held] and s!=held]
            yield held, fit, [held], [([b],[a]) for a,b in (fit,fit[::-1])]
    elif level==L3:
        for room in ROOMS:
            fit = [s for s in people if SUBJECT_ROOM[s]!=room]
            test = [s for s in people if SUBJECT_ROOM[s]==room]
            val = str(np.random.default_rng(42+ROOMS.index(room)).choice(fit))
            yield room,fit,test,[([s for s in fit if s!=val],[val])]
    else:
        raise ValueError(level)


def generalize(x,y,keys,level,perm,large):
    people = np.array([s for _,s,_ in keys])
    pred = np.empty_like(y)
    shuffled = np.empty_like(y)
    folds = {}
    for name,fit,test,splits in people_folds(keys,level):
        inner, masks = [], []
        for a,b in splits:
            ai, bi = np.isin(people,a), np.isin(people,b)
            inner.append((make_ridge(x[ai],y[ai]),x[bi].reshape(-1,x.shape[-1]),y[bi].reshape(-1,51)))
            masks.append(np.repeat(large[bi],50))
        alphas, chosen = select_alpha(inner,masks)
        fi, ti = np.isin(people,fit), np.isin(people,test)
        model = make_ridge(x[fi],y[fi])
        out = model.predict(x[ti].reshape(-1,x.shape[-1]),alphas).reshape(-1,50,51)
        pred[ti] = out
        # For framewise fixed Ridge, reordering predictions equals pre-fit-feature-order input permutation.
        shuffled[ti] = np.take_along_axis(out,perm[ti,:,None],axis=1)
        folds[name] = dict(train=fit,test=test,inner=[dict(train=a,validate=b) for a,b in splits],alpha=chosen)
    return pred,shuffled,folds


def error_stats(pred, y, level):
    valid = np.isfinite(pred).all(axis=-1)
    if not np.array_equal(valid, np.broadcast_to(valid[0],valid.shape)):
        raise ValueError('Unexpected nonuniform test coverage')
    pp, yy = pred[:,valid[0]],y[:,valid[0]]
    rel_err = np.linalg.norm((pp-yy)[...,:48].reshape(len(y),-1,16,3),axis=-1).mean((1,2))*16/17
    root_err = np.linalg.norm((pp-yy)[...,48:],axis=-1).mean(axis=1)
    root_zero = np.linalg.norm(yy[...,48:],axis=-1).mean(axis=1)
    rel_dyn, rel_zero = np.zeros(len(y)),np.zeros(len(y))
    # Fit intercepts differ between the two cross-fit predictions. Center each
    # held subset separately for Level 1 so intercept shifts cannot count as motion.
    chunks = [b for _,b in local_splits(level)] if level in (L1_ODD,L1_BLOCK) else [np.arange(50)]
    for idx in chunks:
        a,b = pred[:,idx,:48],y[:,idx,:48]
        a,b = a-a.mean(1,keepdims=True),b-b.mean(1,keepdims=True)
        rel_dyn += np.linalg.norm((a-b).reshape(len(y),-1,16,3),axis=-1).sum((1,2))
        rel_zero += np.linalg.norm(b.reshape(len(y),-1,16,3),axis=-1).sum((1,2))
    return dict(relative=rel_err,rel_dyn=rel_dyn,rel_zero=rel_zero,root_dyn=root_err,root_zero=root_zero)


def recovery(err, zero):
    valid = zero > 1e-12
    if not valid.any():
        return None,None,0
    err,zero = err[valid],zero[valid]
    return float(100*np.mean(1-err/zero)),float(100*(1-err.sum()/zero.sum())),int(valid.sum())


def summarize(stats, mask, large):
    root = mask & large
    rel,rel_pool,n_rel = recovery(stats['rel_dyn'][mask],stats['rel_zero'][mask])
    rd,rp,n_root = recovery(stats['root_dyn'][root],stats['root_zero'][root])
    return dict(recordings=int(mask.sum()), relative_mpjpe_mm=float(1000*stats['relative'][mask].mean()),
                **{REL_DYN:rel,REL_POOL:rel_pool,ROOT_DYN:rd,ROOT_POOL:rp},
                root_dyn_err_mm=float(1000*stats['root_dyn'][root].mean()) if root.any() else None,
                root_zero_err_mm=float(1000*stats['root_zero'][root].mean()) if root.any() else None,
                valid_relative_recordings=n_rel,valid_root_recordings=n_root)


def report_scores(pred,y,level,keys,large):
    stats = error_stats(pred,y,level)
    people = np.array([s for _,s,_ in keys]); rooms = np.array([r for r,_,_ in keys]); actions = np.array([a for _,_,a in keys])
    return dict(overall=summarize(stats,np.ones(len(y),bool),large),
                large_18=summarize(stats,large,large),static_root_9=summarize(stats,~large,large),
                by_subject={s:summarize(stats,people==s,large) for s in sorted(set(people))},
                by_room={r:summarize(stats,rooms==r,large) for r in ROOMS},
                by_action={a:summarize(stats,actions==a,large) for a in ACTIONS})


def paired(a,b=None):
    if b is not None and set(a)!=set(b):
        raise ValueError('Mismatched subject sets')
    delta = np.array([v-(b[s] if b is not None else 0.) for s,v in a.items()])
    signs = np.asarray(list(product((-1,1),repeat=len(delta))))
    m = float(delta.mean())
    p = float(np.mean(np.abs(signs@delta/len(delta)) >= abs(m)-1e-12))
    return dict(subjects=len(delta),mean_subject_delta_pp=m,p_two_sided=p)


def inference(arms):
    rows = []
    def add(name, mode, reference, refmode):
        left = arms[name][mode]['by_subject']
        right = arms[reference][refmode]['by_subject'] if reference is not None else None
        for metric in (REL_DYN,REL_POOL,ROOT_DYN,ROOT_POOL):
            a = {s:v[metric] for s,v in left.items()}
            b = None if right is None else {s:v[metric] for s,v in right.items()}
            rows.append(dict(feature=name,mode=mode,reference=reference or 'zero_dynamic',
                             reference_mode=refmode,metric=metric,**paired(a,b)))
    for name in DIMS:
        if name != 'feat_mag':
            add(name,'original','feat_mag','original')
        add(name,'original',None,None)
        add(name,'original',name,'recording_frame_shuffle')
        if name+'_lag0' in arms:
            add(name,'original',name+'_lag0','original')
    prev = 0.
    for i,row in enumerate(sorted(rows,key=lambda r:r['p_two_sided'])):
        prev = max(prev,min(1.,(len(rows)-i)*row['p_two_sided']))
        row['p_holm'] = prev
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,default=DATASET_ROOT)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--out',type=Path,default=HERE/'complex_spatial_probe_E01_E03.json')
    args = parser.parse_args()
    if args.workers<1 or args.out.exists():
        parser.error('Provide positive workers and a fresh output path')
    start = time.perf_counter()
    keys = recording_keys(DEFAULT_SUBJECTS)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = []
        for i,result in enumerate(pool.map(lambda key:read_one(args.dataset_root,key),keys),1):
            records.append(result)
            if i==1 or i%27==0:
                print(f'Loaded {i}/{len(keys)} raw recordings',flush=True)
    x = {k:np.stack([r[0][k] for r in records]) for k in records[0][0]}
    y = np.stack([r[1] for r in records]); del records
    large = np.array([a not in STATIC for _,_,a in keys]); assert large.sum()==162
    rng = np.random.default_rng(42)
    full_perms = np.stack([rng.permutation(50) for _ in keys])
    local_perms = [np.stack([rng.permutation(len(b)) for _ in keys]) for _,b in local_splits(L1_BLOCK)]
    report = dict(protocol=dict(rooms=ROOMS,subjects=DEFAULT_SUBJECTS,actions=ACTIONS,recording_keys=keys,
                                target_frames=TARGET_FRAMES.tolist(),window_packets=64,window_center='10*(t+offset)+5',
                                csi_offsets_frames=[4,0],pairs=PAIRS,doppler_bins=list(range(-16,0))+list(range(1,17)),
                                static_root_actions=STATIC,alpha_grid=ALPHAS,feature_dims={k:v.shape[-1] for k,v in x.items()},
                                block_dropped_sample=25,block_fold_lengths=[25,24],uses_csi_cache=False,raw_mat_per_recording=297,
                                inner_selection='Euclidean validation error; task-specific alpha; ties prefer stronger regularization',
                                local_inner='5 contiguous folds of outer train indices; purge shared raw packets',
                                level2_inner='swap the 2 source subjects for train/validation, refit both',
                                level3_inner='one source subject seeded by held room, refit all 6 source subjects',
                                root_center='GT mean of all 297 frames; retrospective target gauge; zero predicts this mean',
                                shuffle='seed 42, per recording; block shuffle restricted to each test block',
                                inference='512 exact two-sided paired subject sign flips; Holm across all comparisons and dynamic metrics within level'),
                  levels={})
    for level in LEVELS:
        arms = report['levels'][level] = {}
        for name,values in x.items():
            lag = 0 if name.endswith('_lag0') else 4
            if level in (L1_ODD,L1_BLOCK):
                pred,shuf,selection = local_predict(values,y,level,lag,local_perms,large)
            else:
                pred,shuf,selection = generalize(values,y,keys,level,full_perms,large)
            row = arms[name] = dict(original=report_scores(pred,y,level,keys,large),alpha_selection=selection)
            if shuf is not None:
                row['recording_frame_shuffle'] = report_scores(shuf,y,level,keys,large)
            print(f'{level} {name}: rel {row["original"]["overall"][REL_DYN]:+.2f}%, root {row["original"]["overall"][ROOT_DYN]:+.2f}%',flush=True)
    report['paired_inference'] = {level:inference(report['levels'][level]) for level in (L2,L3)}
    report['elapsed_seconds'] = time.perf_counter()-start
    tmp = args.out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(args.out)
    print(f'Saved {args.out} in {report["elapsed_seconds"]:.1f}s',flush=True)


if __name__ == '__main__':
    main()
