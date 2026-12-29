"""Step 10: SSM structural invariance and same-subject cross-action probe."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.DopplerPhysicalAudit.audit import (  # noqa: E402
    ACTIONS, DATASET_ROOT, DEFAULT_SUBJECTS, PAIRS, ROOMS, SUBJECT_ROOM,
    recording_keys, read_recording,
)
from my_method.ComplexSpatialProbe.probe import (  # noqa: E402
    ALPHAS, STATIC, TARGET_FRAMES, complex_spectrum, features, Ridge,
    error_stats, summarize, paired, report_scores, windows, packet_overlap,
)

FEATURES = ('feat_mag', 'feat_dyn_cir', 'feat_cross_phase', 'feat_combined')
FEATURE_LAG0 = tuple(f'{f}_lag0' for f in FEATURES)
ALL_FEATURES = FEATURES + FEATURE_LAG0
T = len(TARGET_FRAMES)
CENTERS = (10 * TARGET_FRAMES + 5).astype(int)


def feature_recording(root, key):
    room, subject, action = key
    if room not in ROOMS or SUBJECT_ROOM.get(subject) != room or action not in ACTIONS:
        raise ValueError(f'Recording outside E01-E03 allowlist: {key}')
    _, conj, gt = read_recording(root, key)
    d4 = complex_spectrum(conj, 4)
    d0 = complex_spectrum(conj, 0)
    f4, f0 = features(d4), features(d0)
    out = {name: f4[name] for name in FEATURES}
    out.update({f'{name}_lag0': f0[name] for name in FEATURES})
    gt = np.asarray(gt, dtype=np.float64)
    target = gt[TARGET_FRAMES]
    rel = target[:, 1:] - target[:, :1]
    root_dyn = target[:, 0] - gt[:, 0].mean(axis=0)
    y = np.concatenate((rel.reshape(T, 48), root_dyn), axis=-1)
    if any(v.shape[0] != T or not np.isfinite(v).all() for v in out.values()):
        raise ValueError(f'Nonfinite feature in {key}')
    return out, y


def normalize_blocks(x, combined=False):
    x = np.asarray(x, dtype=np.float64)
    if combined:
        parts, start = [], 0
        widths = (288, 384, 288) if x.shape[1] == 960 else (x.shape[1]//3,)*3
        if sum(widths) != x.shape[1]: raise ValueError('combined feature must split into 3 equal blocks')
        for width in widths:
            parts.append(normalize_block(x[:, start:start+width]))
            start += width
        return np.concatenate(parts, axis=1)
    return normalize_block(x)


def normalize_block(x):
    c = x - x.mean(axis=0, keepdims=True)
    rms = np.sqrt(np.mean(c*c) + 1e-12)
    return c / rms


def cosine_ssm(x, combined=False):
    z = normalize_blocks(x, combined)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return (z @ z.T) / (norms @ norms.T + 1e-12)


def pair_masks(n=T):
    if n != T:
        raise ValueError('This protocol uses exactly 50 target frames')
    ii, jj = np.triu_indices(n, 1)
    non = (jj - ii) >= 2
    long = (jj - ii) >= 5
    return dict(non_overlap=(ii[non], jj[non]), long_range=(ii[long], jj[long]))


def ssm_truth(y, target='relative'):
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (T, 51):
        raise ValueError(y.shape)
    if target == 'relative':
        p = y[:, :48].reshape(T, 16, 3)
        return -np.linalg.norm(p[:, None] - p[None, :], axis=-1).mean(axis=-1)
    if target == 'root':
        return -np.linalg.norm(y[:, None, 48:] - y[None, :, 48:], axis=-1)
    raise ValueError(target)


def corr_pairs(a, b, mask):
    i, j = pair_masks()[mask]
    x = np.asarray(a)[i, j]
    y = np.asarray(b)[i, j]
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    v = spearmanr(x, y).statistic
    return None if not np.isfinite(v) else float(v)


def ssm_row(x, y, mask, target):
    sx = cosine_ssm(x, x.shape[1] == 960)
    sy = ssm_truth(y, target)
    return corr_pairs(sx, sy, mask)


def subject_sign_test(left, right=None):
    names = sorted(left)
    delta = np.array([left[s] - (right[s] if right is not None else 0.) for s in names], dtype=float)
    signs = np.asarray(list(product((-1, 1), repeat=len(delta))))
    obs = float(delta.mean()) if len(delta) else None
    p = None if not len(delta) else float(np.mean(np.abs(signs @ delta / len(delta)) >= abs(obs) - 1e-12))
    return dict(subjects=len(delta), mean_subject_delta=obs, p_two_sided=p)


def summarize_corr(rows):
    vals = [float(v) for v in rows if v is not None and np.isfinite(v)]
    if not vals:
        return dict(n=0, skipped=len(rows), mean=None, median=None, q25=None, q75=None,
                    iqr=None, positive_rate=None)
    q25, med, q75 = np.percentile(vals, (25, 50, 75))
    return dict(n=len(vals), skipped=len(rows)-len(vals), mean=float(np.mean(vals)),
                median=float(med), q25=float(q25), q75=float(q75), iqr=float(q75-q25),
                positive_rate=float(np.mean(np.asarray(vals) > 0)))


def ssm_summary(records, feature, lag, mask, target, selector=lambda r: True, control='original'):
    vals = []
    for r in records:
        if not selector(r):
            continue
        x = r[feature if lag == 4 else f'{feature}_lag0']
        if control == 'half_roll': x = np.roll(x, 25, axis=0)
        elif control == 'recording_frame_shuffle': x = x[r['shuffle']]
        vals.append(ssm_row(x, r['y'], mask, target) if target != 'root' or r['large'] else None)
    return summarize_corr(vals)


def split_actions():
    large = tuple(a for a in ACTIONS if a not in STATIC)
    folds = []
    for held in range(3):
        test = tuple(a for group in (large, STATIC) for i, a in enumerate(group) if i % 3 == held)
        train = tuple(a for a in ACTIONS if a not in test)
        folds.append(dict(train=train, test=test, held_fold=held))
    return folds


def alpha_scores(model, x_val, y_val):
    candidates = []
    for alpha in ALPHAS:
        pred = model.predict(x_val, alpha)
        rel = np.linalg.norm((pred[:, :48] - y_val[:, :48]).reshape(-1, 16, 3), axis=-1).mean()
        root = np.linalg.norm(pred[:, 48:] - y_val[:, 48:], axis=-1).mean()
        candidates.append((float(alpha), float(rel), float(root)))
    return candidates


def predict_two_task(model, x, alphas):
    pr = model.predict(x, alphas[0])
    pt = model.predict(x, alphas[1])
    return np.concatenate((pr[:, :48], pt[:, 48:]), axis=1)


def action_probe(records, feature, lag, target_mode='original'):
    groups = {}
    for r in records:
        groups.setdefault(r['subject'], []).append(r)
    pred = np.full((len(records), T, 51), np.nan)
    shuffle_pred = np.full_like(pred, np.nan)
    selections = {}
    keys = [(r['room'], r['subject'], r['action']) for r in records]
    for subject, rs in groups.items():
        index = {r['action']: i for i, r in enumerate(rs)}
        for fold in split_actions():
            train_actions, test_actions = fold['train'], fold['test']
            inner = []
            for val_fold in range(3):
                if val_fold == fold['held_fold']:
                    continue
                tr_actions = tuple(a for a in train_actions if a in split_actions()[val_fold]['test'])
                val_actions = tuple(a for a in train_actions if a not in tr_actions)
                # The two outer training folds are used as the two inner swaps.
                xa = np.concatenate([rs[index[a]][feature if lag == 4 else f'{feature}_lag0'] for a in tr_actions])
                ya = np.concatenate([rs[index[a]]['y'] for a in tr_actions])
                xb = np.concatenate([rs[index[a]][feature if lag == 4 else f'{feature}_lag0'] for a in val_actions])
                yb = np.concatenate([rs[index[a]]['y'] for a in val_actions])
                inner.append(alpha_scores(Ridge(xa,ya), xb, yb))
            rel_alpha = min(ALPHAS, key=lambda a: (np.mean([next(z[1] for z in row if z[0]==a) for row in inner]), -a))
            root_alpha = min(ALPHAS, key=lambda a: (np.mean([next(z[2] for z in row if z[0]==a) for row in inner]), -a))
            train_rows = [rs[index[a]] for a in train_actions]
            xtr = np.concatenate([q[feature if lag == 4 else f'{feature}_lag0'] for q in train_rows])
            ytr = np.concatenate([q['y'] for q in train_rows])
            model = Ridge(xtr, ytr)
            for action in test_actions:
                j = index[action]; q = rs[j]
                xte = q[feature if lag == 4 else f'{feature}_lag0']
                pred[j] = predict_two_task(model, xte, (rel_alpha, root_alpha)).reshape(T, 51)
                shuffle_pred[j] = predict_two_task(model, xte[q['shuffle']], (rel_alpha, root_alpha)).reshape(T, 51)
            selections.setdefault(fold['held_fold'], []).append(dict(subject=subject, alpha_relative=rel_alpha, alpha_root=root_alpha))
    return pred, shuffle_pred, selections


def holm(rows):
    valid=[r for r in rows if r.get('p_two_sided') is not None]
    prev=0.
    for i,r in enumerate(sorted(valid,key=lambda z:z['p_two_sided'])):
        prev=max(prev,min(1.,(len(valid)-i)*r['p_two_sided']))
        r['p_holm']=prev
    return rows


def aggregate_ssm(records):
    rows=[]
    for feat in FEATURES:
        for lag in (4,0):
            name=feat if lag==4 else feat+'_lag0'
            for mask in ('non_overlap','long_range'):
                for target in ('relative','root'):
                    for control in ('original','half_roll','recording_frame_shuffle'):
                        chosen=[r for r in records if target!='root' or r['large']]
                        values=[r['ssm'][f'{feat}|{lag}|{mask}|{target}|{control}'] for r in chosen]
                        rows.append(dict(feature=feat,lag=lag,mask=mask,target=target,control=control,
                            overall=summarize_corr(values),
                            by_room={room:summarize_corr([v for r,v in zip(chosen,values) if r['room']==room]) for room in ROOMS},
                            by_subject={s:summarize_corr([v for r,v in zip(chosen,values) if r['subject']==s]) for s in DEFAULT_SUBJECTS},
                            by_action={a:summarize_corr([v for r,v in zip(chosen,values) if r['action']==a]) for a in ACTIONS}))
    tests=[]
    for feat in FEATURES:
        for mask in ('non_overlap','long_range'):
            for target in ('relative','root'):
                for ref in ('zero','feat_mag','half_roll','lag0','recording_frame_shuffle'):
                    if ref=='feat_mag' and feat=='feat_mag': continue
                    if ref=='lag0' and feat=='feat_mag': continue
                    left={s:np.mean([r['ssm'][f'{feat}|4|{mask}|{target}|original'] for r in records
                                    if r['subject']==s and (target!='root' or r['large'])]) for s in DEFAULT_SUBJECTS}
                    if ref=='zero': right=None
                    else:
                        rf='feat_mag' if ref=='feat_mag' else feat
                        rl=0 if ref=='lag0' else 4
                        ctl='half_roll' if ref=='half_roll' else ('recording_frame_shuffle' if ref=='recording_frame_shuffle' else 'original')
                        right={s:np.mean([r['ssm'][f'{rf}|{rl}|{mask}|{target}|{ctl}'] for r in records
                                         if r['subject']==s and (target!='root' or r['large'])]) for s in DEFAULT_SUBJECTS}
                    tests.append(dict(feature=feat,mask=mask,target=target,reference=ref,**subject_sign_test(left,right)))
    for mask in ('non_overlap','long_range'): holm([r for r in tests if r['mask']==mask])
    return rows,tests


def action_probe_one(records,feat,control='original'):
    pred=np.full((len(records),T,51),np.nan); selections={}
    groups={s:[i for i,r in enumerate(records) if r['subject']==s] for s in DEFAULT_SUBJECTS}
    splits=split_actions()
    for subject,indices in groups.items():
        rs=[records[i] for i in indices]; amap={r['action']:j for j,r in enumerate(rs)}
        for outer,fold in enumerate(splits):
            train_actions,test_actions=fold['train'],fold['test']
            inner_scores=[]
            for val_fold in range(3):
                if val_fold==outer: continue
                val_actions=splits[val_fold]['test']
                tr_actions=tuple(a for a in train_actions if a not in val_actions)
                tr=[rs[amap[a]] for a in tr_actions]; va=[rs[amap[a]] for a in val_actions]
                xtr=np.concatenate([r[feat] for r in tr]); ytr=np.concatenate([r['y'] for r in tr])
                xva=np.concatenate([r[feat] for r in va]); yva=np.concatenate([r['y'] for r in va])
                large_tr=np.concatenate([np.full(T,r['large']) for r in tr])
                rel_model=Ridge(xtr,ytr[:,:48].reshape(-1,48))
                root_model=Ridge(xtr[large_tr],ytr[large_tr,48:])
                scores=[]
                for alpha in ALPHAS:
                    rp=rel_model.predict(xva,alpha)
                    large_va=np.concatenate([np.full(T,r['large']) for r in va])
                    root_ids=np.flatnonzero(large_va)
                    zp=root_model.predict(xva[root_ids],alpha)
                    scores.append((float(alpha),float(np.linalg.norm((rp-yva[:,:48]).reshape(-1,16,3),axis=-1).mean()),
                                   float(np.linalg.norm(zp-yva[root_ids,48:],axis=-1).mean())))
                inner_scores.append(scores)
            ar=min(ALPHAS,key=lambda a:(np.mean([next(z[1] for z in row if z[0]==a) for row in inner_scores]),-a))
            at=min(ALPHAS,key=lambda a:(np.mean([next(z[2] for z in row if z[0]==a) for row in inner_scores]),-a))
            tr=[rs[amap[a]] for a in train_actions]
            xtr=np.concatenate([r[feat] for r in tr]); ytr=np.concatenate([r['y'] for r in tr])
            large_tr=np.concatenate([np.full(T,r['large']) for r in tr])
            rel_model=Ridge(xtr,ytr[:,:48].reshape(-1,48))
            root_model=Ridge(xtr[large_tr],ytr[large_tr,48:])
            for action in test_actions:
                j=amap[action]; r=rs[j]; xx=r[feat]
                if control=='recording_frame_shuffle': xx=xx[r['shuffle']]
                out=np.zeros((T,51));out[:,:48]=rel_model.predict(xx,ar);out[:,48:]=root_model.predict(xx,at)
                pred[indices[j]]=out
            selections[f'{subject}/fold{outer}']=dict(alpha_relative=ar,alpha_root=at,
                train_actions=train_actions,test_actions=test_actions,inner_validation_folds=[i for i in range(3) if i!=outer])
    return pred,selections


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,default=DATASET_ROOT)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--out',type=Path,default=HERE/'structural_invariance_E01_E03.json')
    args=parser.parse_args()
    if args.workers<1 or args.out.exists(): parser.error('positive workers and fresh output path required')
    started=time.perf_counter();keys=recording_keys(DEFAULT_SUBJECTS)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        raw=list(pool.map(lambda key:feature_recording(args.dataset_root,key),keys))
    rng=np.random.default_rng(42); records=[]
    for key,(x,y) in zip(keys,raw,strict=True):
        records.append(dict(room=key[0],subject=key[1],action=key[2],large=key[2] not in STATIC,
                            y=y,shuffle=rng.permutation(T),**x))
    del raw
    print(f'Extracted {len(records)} recordings; computing recording-local SSMs',flush=True)
    for ri,r in enumerate(records,1):
        for feat in FEATURES:
            for lag in (4,0):
                name=feat if lag==4 else feat+'_lag0'; x=r[name]
                for mask in ('non_overlap','long_range'):
                    for target in ('relative','root'):
                        if target=='root' and not r['large']: continue
                        sy=ssm_truth(r['y'],target)
                        r.setdefault('ssm',{})[f'{feat}|{lag}|{mask}|{target}|original']=corr_pairs(cosine_ssm(x,x.shape[1]==960),sy,mask)
                        r['ssm'][f'{feat}|{lag}|{mask}|{target}|half_roll']=corr_pairs(cosine_ssm(np.roll(x,25,axis=0),x.shape[1]==960),sy,mask)
                        r['ssm'][f'{feat}|{lag}|{mask}|{target}|recording_frame_shuffle']=corr_pairs(cosine_ssm(x[r['shuffle']],x.shape[1]==960),sy,mask)
        if ri%27==0: print(f'SSM {ri}/{len(records)}',flush=True)
    ssm_rows,ssm_tests=aggregate_ssm(records)
    report_level={}; level_tests=[]; y=np.stack([r['y'] for r in records]); large=np.array([r['large'] for r in records])
    for feat in ALL_FEATURES:
        print(f'Level 1.5 {feat}',flush=True)
        pred,selection=action_probe_one(records,feat)
        shuffled,shuffle_selection=action_probe_one(records,feat,'recording_frame_shuffle')
        report_level[feat]={}
        for mode,pp,sel in (('original',pred,selection),('recording_frame_shuffle',shuffled,shuffle_selection)):
            stats=error_stats(pp,y,'cross_room')
            people=np.array([r['subject'] for r in records]);rooms=np.array([r['room'] for r in records]);actions=np.array([r['action'] for r in records])
            report_level[feat][mode]=dict(overall=summarize(stats,np.ones(len(records),bool),large),
                large_18=summarize(stats,large,large),static_root_9=summarize(stats,~large,large),
                by_subject={s:summarize(stats,people==s,large) for s in DEFAULT_SUBJECTS},
                by_room={room:summarize(stats,rooms==room,large) for room in ROOMS},
                by_action={a:summarize(stats,actions==a,large) for a in ACTIONS},alpha_selection=sel)
        # Paired test family includes recovery metrics and all 8 feature/control contrasts.
    for feat in ALL_FEATURES:
        for metric in ('recording_dynamic_recovery_pct','pooled_dynamic_recovery_pct','root_dynamic_recovery_pct','root_pooled_dynamic_recovery_pct'):
            base=report_level[feat]['original']['by_subject']
            level_tests.append(dict(feature=feat,metric=metric,reference='zero_dynamic',**subject_sign_test({s:base[s][metric] for s in DEFAULT_SUBJECTS})))
            if feat in FEATURES[1:]:
                mag=report_level['feat_mag']['original']['by_subject']
                level_tests.append(dict(feature=feat,metric=metric,reference='feat_mag',**subject_sign_test({s:base[s][metric] for s in DEFAULT_SUBJECTS},{s:mag[s][metric] for s in DEFAULT_SUBJECTS})))
            sh=report_level[feat]['recording_frame_shuffle']['by_subject']
            level_tests.append(dict(feature=feat,metric=metric,reference='recording_frame_shuffle',**subject_sign_test({s:base[s][metric] for s in DEFAULT_SUBJECTS},{s:sh[s][metric] for s in DEFAULT_SUBJECTS})))
            if feat in FEATURES[1:]:
                lag0=report_level[feat+'_lag0']['original']['by_subject']
                level_tests.append(dict(feature=feat,metric=metric,reference='lag0',**subject_sign_test({s:base[s][metric] for s in DEFAULT_SUBJECTS},{s:lag0[s][metric] for s in DEFAULT_SUBJECTS})))
    for metric in ('recording_dynamic_recovery_pct','pooled_dynamic_recovery_pct','root_dynamic_recovery_pct','root_pooled_dynamic_recovery_pct'):
        holm([r for r in level_tests if r['metric']==metric])
    report=dict(protocol=dict(subjects=DEFAULT_SUBJECTS,rooms=ROOMS,actions=ACTIONS,recordings=len(records),
        target_frames=TARGET_FRAMES.tolist(),lag4_window_center='10*(t+4)+5',lag0_window_center='10*t+5',window_packets=64,
        feature_dims={name:int(records[0][name].shape[1]) for name in ALL_FEATURES},static_root_actions=STATIC,
        block_split='front 25 vs back 24; frame index 25 purged; zero packet overlap in both directions',
        level15='per subject, leave one balanced action fold out; inner select uses swaps of the other two action folds',
        alpha_grid=ALPHAS,shuffle_seed=42,uses_csi_cache=False,reads_e04=False,
        ridge_targets='relative 48D fit on all train frames; root 3D fit only on large_18 actions'),
        ssm=dict(rows=ssm_rows,paired_tests=ssm_tests),level15=report_level,level15_paired_tests=level_tests,
        elapsed_seconds=time.perf_counter()-started)
    tmp=args.out.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8');tmp.replace(args.out)
    print(f'Saved {args.out}',flush=True)


if __name__=='__main__': main()
