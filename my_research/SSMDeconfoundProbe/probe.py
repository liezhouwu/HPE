"""Step 11: SSM deconfounding and centered same-subject cross-action probe."""
from __future__ import annotations
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.DopplerPhysicalAudit.audit import (  # noqa: E402
    ACTIONS, DATASET_ROOT, DEFAULT_SUBJECTS, ROOMS, SUBJECT_ROOM, recording_keys,
    read_recording,
)
from my_method.ComplexSpatialProbe.probe import (  # noqa: E402
    ALPHAS, STATIC, TARGET_FRAMES, complex_spectrum, features, Ridge,
    error_stats, summarize,
)
from my_method.StructuralInvarianceProbe.probe import (  # noqa: E402
    FEATURES, T, pair_masks, ssm_truth, cosine_ssm, packet_overlap,
)

ALPHAS_EXT = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7)
MAIN_ENDPOINTS = (
    'dyn_relative_partial_full_pos', 'dyn_root_partial_full_pos',
    'dyn_vs_mag_relative_partial_full', 'dyn_vs_mag_root_partial_full',
    'combined_vs_mag_relative_partial_full', 'combined_vs_mag_root_partial_full',
    'dyn_same_speed_relative_pos', 'dyn_same_speed_root_pos',
)
CENTERS = 10 * np.asarray(TARGET_FRAMES, dtype=int) + 5


def check_key(key):
    room, subject, action = key
    if room not in ROOMS or subject not in DEFAULT_SUBJECTS or SUBJECT_ROOM.get(subject) != room or action not in ACTIONS:
        raise ValueError(f'outside E01-E03 allowlist: {key}')


def speed_targets(gt):
    gt = np.asarray(gt, dtype=float)
    v = (gt[2:] - gt[:-2]) / 2.0
    rel = gt[:, :, :] - gt[:, :1, :]
    vrel = np.linalg.norm(v[:, 1:] - v[:, :1], axis=-1).mean(axis=1)
    vroot = np.linalg.norm(v[:, 0], axis=-1)
    return vrel, vroot


def feature_recording(root, key):
    check_key(key)
    _, conj, gt = read_recording(root, key)
    gt = np.asarray(gt, dtype=np.float64)
    if gt.shape != (297, 17, 3) or not np.isfinite(gt).all():
        raise ValueError(f'bad gt {key}')
    d4 = complex_spectrum(conj, 4)
    d0 = complex_spectrum(conj, 0)
    f4, f0 = features(d4), features(d0)
    out = {name: f4[name] for name in FEATURES}
    out.update({name + '_lag0': f0[name] for name in FEATURES})
    target = gt[TARGET_FRAMES]
    rel = target[:, 1:] - target[:, :1]
    root_dyn = target[:, 0] - gt[:, 0].mean(axis=0)
    y = np.concatenate((rel.reshape(T, 48), root_dyn), axis=1)
    vrel_full, vroot_full = speed_targets(gt)
    vrel = vrel_full[np.asarray(TARGET_FRAMES) - 1]
    vroot = vroot_full[np.asarray(TARGET_FRAMES) - 1]
    energy = np.log1p(np.mean(np.sum(np.abs(d4) ** 2, axis=-1), axis=(1, 2)))
    if any(v.shape[0] != T or not np.isfinite(v).all() for v in out.values()):
        raise ValueError(f'nonfinite feature {key}')
    return dict(features=out, y=y, vrel=vrel, vroot=vroot, energy=energy,
                gt=gt, key=key)


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return None
    z = spearmanr(x, y).statistic
    return float(z) if np.isfinite(z) else None


def partial_corr(x, y, controls=()):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return None
    xr, yr = rankdata(x), rankdata(y)
    if controls:
        c = np.column_stack([rankdata(np.asarray(q, float)) for q in controls])
        c = np.column_stack([np.ones(len(x)), c])
        rx = xr - c @ np.linalg.lstsq(c, xr, rcond=None)[0]
        ry = yr - c @ np.linalg.lstsq(c, yr, rcond=None)[0]
    else:
        rx, ry = xr, yr
    if np.ptp(rx) <= 1e-12 or np.ptp(ry) <= 1e-12:
        return None
    z = np.corrcoef(rx, ry)[0, 1]
    return float(z) if np.isfinite(z) else None


def pair_vectors(r, target, mask='non_overlap', subset=None):
    i, j = pair_masks()[mask]
    if subset is not None:
        keep = np.zeros(T, dtype=bool); keep[np.asarray(subset, dtype=int)] = True
        m = keep[i] & keep[j]
        i, j = i[m], j[m]
    if target == 'relative':
        sy = ssm_truth(r['y'], 'relative')[i, j]
        speed = r['vrel']
    else:
        sy = ssm_truth(r['y'], 'root')[i, j]
        speed = r['vroot']
    return i, j, sy, -np.abs(speed[i] - speed[j]), -np.abs(r['energy'][i] - r['energy'][j]), -np.abs(i-j)


def ssm_metrics(x, r, target, mask='non_overlap', subset=None):
    i, j, sy, ss, se, st = pair_vectors(r, target, mask, subset)
    sxmat = cosine_ssm(x, x.shape[1] == 960)
    sx = sxmat[i, j]
    return dict(raw=corr(sx, sy), partial_speed=partial_corr(sx, sy, (ss,)),
                partial_full=partial_corr(sx, sy, (ss, se, st)),
                energy_raw=corr(se, sy), n=int(len(sy)))


def same_speed(x, r, target, mask='non_overlap'):
    i, j, sy, ss, se, st = pair_vectors(r, target, mask)
    speed_gap = np.abs(r['vrel' if target == 'relative' else 'vroot'][i] - r['vrel' if target == 'relative' else 'vroot'][j])
    if len(speed_gap) == 0: return dict(raw=None, partial_full=None, n=0)
    keep = speed_gap <= np.percentile(speed_gap, 25)
    sx = cosine_ssm(x, x.shape[1] == 960)[i[keep], j[keep]]
    yy = sy[keep]
    return dict(raw=corr(sx, yy), partial_full=partial_corr(sx, yy, (ss[keep], se[keep], st[keep])), n=int(keep.sum()))


def active_metrics(x, r, target):
    speed = r['vrel' if target == 'relative' else 'vroot']
    # exactly the top 25 frames, with non-overlap pairs enforced downstream
    active = np.argsort(speed, kind='stable')[-25:]
    return ssm_metrics(x, r, target, 'non_overlap', active)


def summary(vals):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    if not len(a): return dict(n=0, mean=None, median=None, q25=None, q75=None, iqr=None, positive_rate=None)
    q25, med, q75 = np.percentile(a, [25, 50, 75])
    return dict(n=int(len(a)), mean=float(a.mean()), median=float(med), q25=float(q25), q75=float(q75),
                iqr=float(q75-q25), positive_rate=float(np.mean(a > 0)))


def sign_test(left, right=None):
    names = sorted(left)
    d = np.asarray([left[s] - (right[s] if right is not None else 0.) for s in names], float)
    d = d[np.isfinite(d)]
    if not len(d): return dict(subjects=0, mean_subject_delta=None, p_two_sided=None)
    signs = np.asarray(list(product((-1, 1), repeat=len(d))), float)
    obs = float(d.mean())
    p = float(np.mean(np.abs(signs @ d / len(d)) >= abs(obs) - 1e-12))
    return dict(subjects=int(len(d)), mean_subject_delta=obs, p_two_sided=p)


def holm(rows):
    valid = [r for r in rows if r.get('p_two_sided') is not None]
    prev = 0.0
    for k, r in enumerate(sorted(valid, key=lambda z: z['p_two_sided'])):
        prev = max(prev, min(1.0, (len(valid)-k) * r['p_two_sided']))
        r['p_holm'] = prev
    return rows


def mismatch_map(records):
    by = {}
    for idx, r in enumerate(records): by.setdefault((r['room'], r['subject'], r['large']), []).append(idx)
    out = {}
    for idx, r in enumerate(records):
        cand = [j for j in by[(r['room'], r['subject'], r['large'])] if records[j]['action'] != r['action']]
        if not cand: raise ValueError('no cross-recording mismatch candidate')
        out[idx] = cand[0]
    return out


def getattr_key(r, field):
    return r[field]

def aggregate_ssm(records, mismatch):
    rows = []
    controls = ('original', 'recording_frame_shuffle', 'cross_recording_mismatch')
    for feat in FEATURES:
        for lag in (4, 0):
            name = feat if lag == 4 else feat + '_lag0'
            for mask in ('non_overlap', 'long_range'):
                for target in ('relative', 'root'):
                    subset_records = [r for r in records if target != 'root' or r['large']]
                    for control in controls:
                        vals = {m: [] for m in ('raw','partial_speed','partial_full','energy_raw')}
                        active_vals = {m: [] for m in ('raw','partial_full','energy_raw')}
                        same_vals = {'raw': [], 'partial_full': []}
                        for ri, r in enumerate(records):
                            if target == 'root' and not r['large']: continue
                            x = r['features'][name]
                            if control == 'recording_frame_shuffle': x = x[r['shuffle']]
                            elif control == 'cross_recording_mismatch': x = records[mismatch[ri]]['features'][name]
                            m = ssm_metrics(x, r, target, mask)
                            for k in vals: vals[k].append(m[k])
                            if control == 'original' and mask == 'non_overlap':
                                a = active_metrics(x, r, target)
                                for k in active_vals: active_vals[k].append(a[k])
                                q = same_speed(x, r, target)
                                same_vals['raw'].append(q['raw']); same_vals['partial_full'].append(q['partial_full'])
                        row = dict(feature=feat, lag=lag, mask=mask, target=target, control=control,
                                   metrics={k: summary(v) for k,v in vals.items()})
                        if control == 'original' and mask == 'non_overlap':
                            row['active_top25'] = {k: summary(v) for k,v in active_vals.items()}
                            row['same_speed'] = {k: summary(v) for k,v in same_vals.items()}
                        def grouped(field, values):
                            out = {}
                            for group in values:
                                vv = {k: [] for k in vals}
                                for ri, rr in enumerate(records):
                                    if getattr_key(rr, field) != group or (target == 'root' and not rr['large']): continue
                                    xx = rr['features'][name]
                                    if control == 'recording_frame_shuffle': xx = xx[rr['shuffle']]
                                    elif control == 'cross_recording_mismatch': xx = records[mismatch[ri]]['features'][name]
                                    q = ssm_metrics(xx, rr, target, mask)
                                    for k in vv: vv[k].append(q[k])
                                out[group] = {k: summary(v) for k,v in vv.items()}
                            return out
                        row['by_room'] = grouped('room', ROOMS)
                        row['by_subject'] = grouped('subject', DEFAULT_SUBJECTS)
                        row['by_action'] = grouped('action', ACTIONS)
                        rows.append(row)
    return rows


def split_actions():
    large = tuple(a for a in ACTIONS if a not in STATIC)
    return [dict(train=tuple(a for a in ACTIONS if a not in tuple(x for group in (large, STATIC) for i,x in enumerate(group) if i%3==held)), held=held,
                 test=tuple(a for group in (large, STATIC) for i,a in enumerate(group) if i%3==held)) for held in range(3)]


def centered_data(r, feat, centered):
    x = r['features'][feat]
    if centered: x = x - x.mean(axis=0, keepdims=True)
    y = r['y'].copy()
    if centered: y[:, :48] -= y[:, :48].mean(axis=0, keepdims=True)
    return x, y


def fit_predict_subject(rs, feat, centered=True):
    pred = np.full((len(rs), T, 51), np.nan); selections = {}
    amap = {r['action']: i for i, r in enumerate(rs)}
    folds = split_actions()
    for outer, fold in enumerate(folds):
        train_actions, test_actions = fold['train'], fold['test']
        inner_scores = []
        for val_fold in range(3):
            if val_fold == outer: continue
            val_actions = folds[val_fold]['test']
            tr_actions = tuple(a for a in train_actions if a not in val_actions)
            tr = [rs[amap[a]] for a in tr_actions]; va = [rs[amap[a]] for a in val_actions]
            xtr = np.concatenate([centered_data(q, feat, centered)[0] for q in tr]); ytr = np.concatenate([centered_data(q, feat, centered)[1] for q in tr])
            xva = np.concatenate([centered_data(q, feat, centered)[0] for q in va]); yva = np.concatenate([centered_data(q, feat, centered)[1] for q in va])
            lm = Ridge(xtr, ytr[:, :48]); large_tr = np.concatenate([np.full(T, q['large']) for q in tr])
            rm = Ridge(xtr[large_tr], ytr[large_tr, 48:])
            large_va = np.concatenate([np.full(T, q['large']) for q in va])
            vals=[]
            for alpha in ALPHAS_EXT:
                rp = lm.predict(xva, alpha); ids=np.flatnonzero(large_va)
                zp = rm.predict(xva[ids], alpha) if len(ids) else np.zeros((0,3))
                vals.append((float(alpha), float(np.linalg.norm((rp-yva[:,:48]).reshape(-1,16,3),axis=-1).mean()),
                             float(np.linalg.norm(zp-yva[ids,48:],axis=-1).mean()) if len(ids) else np.inf))
            inner_scores.append(vals)
        ar = min(ALPHAS_EXT, key=lambda a:(np.mean([next(z[1] for z in row if z[0]==a) for row in inner_scores]), -a))
        at = min(ALPHAS_EXT, key=lambda a:(np.mean([next(z[2] for z in row if z[0]==a) for row in inner_scores]), -a))
        tr=[rs[amap[a]] for a in train_actions]
        xtr=np.concatenate([centered_data(q,feat,centered)[0] for q in tr]); ytr=np.concatenate([centered_data(q,feat,centered)[1] for q in tr])
        lmod=Ridge(xtr,ytr[:,:48]); lmasks=np.concatenate([np.full(T,q['large']) for q in tr]); rmod=Ridge(xtr[lmasks],ytr[lmasks,48:])
        for action in test_actions:
            j=amap[action]; q=rs[j]; xx=centered_data(q,feat,centered)[0]
            out=np.zeros((T,51)); out[:,:48]=lmod.predict(xx,ar); out[:,48:]=rmod.predict(xx,at); pred[j]=out
        selections[f'{rs[0]["subject"]}/fold{outer}']=dict(alpha_relative=ar,alpha_root=at,train_actions=train_actions,test_actions=test_actions)
    return pred, selections


def evaluate_level(records, feat, centered, shuffle=False):
    out=np.full((len(records),T,51),np.nan); selection={}
    groups={s:[] for s in DEFAULT_SUBJECTS}
    for i,r in enumerate(records): groups[r['subject']].append(i)
    for s, inds in groups.items():
        rs=[records[i] for i in inds]; pp, sel=fit_predict_subject(rs,feat,centered)
        if shuffle:
            # preserve the learned fold selections, but input perturbation must happen before forward prediction
            # refit predictions with shuffled input under the same protocol for an exact input-side control
            pp=np.full_like(pp,np.nan)
            for outer,fold in enumerate(split_actions()):
                train_actions,test_actions=fold['train'],fold['test']; amap={r['action']:j for j,r in enumerate(rs)}
                chosen=sel[f'{s}/fold{outer}']; tr=[rs[amap[a]] for a in train_actions]
                xtr=np.concatenate([centered_data(q,feat,centered)[0] for q in tr]); ytr=np.concatenate([centered_data(q,feat,centered)[1] for q in tr]); lm=Ridge(xtr,ytr[:,:48]); mask=np.concatenate([np.full(T,q['large']) for q in tr]); rm=Ridge(xtr[mask],ytr[mask,48:])
                for a in test_actions:
                    j=amap[a]; xx=centered_data(rs[j],feat,centered)[0][rs[j]['shuffle']]; oo=np.zeros((T,51)); oo[:,:48]=lm.predict(xx,chosen['alpha_relative']); oo[:,48:]=rm.predict(xx,chosen['alpha_root']); pp[j]=oo
        for j, i in enumerate(inds): out[i]=pp[j]
        selection.update(sel)
    return out, selection


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset-root',type=Path,default=DATASET_ROOT); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--out',type=Path,default=HERE/'ssm_deconfound_E01_E03.json'); args=ap.parse_args()
    if args.out.exists(): ap.error('fresh output path required')
    started=time.perf_counter(); keys=recording_keys(DEFAULT_SUBJECTS)
    with ThreadPoolExecutor(max_workers=max(1,args.workers)) as pool: raw=list(pool.map(lambda k:feature_recording(args.dataset_root,k),keys))
    rng=np.random.default_rng(42); records=[]
    for key, item in zip(keys,raw,strict=True):
        records.append(dict(room=key[0],subject=key[1],action=key[2],large=key[2] not in STATIC,shuffle=rng.permutation(T),**item))
    mismatch=mismatch_map(records)
    print(f'Extracted {len(records)} recordings; computing deconfounded SSM',flush=True)
    # compute summaries directly (including controls) and main endpoint subject values
    ssm_rows=aggregate_ssm(records,mismatch)
    endpoint_values={k:{} for k in MAIN_ENDPOINTS}
    # keyed per-subject aggregation from original non-overlap rows
    for feat in FEATURES:
        for target in ('relative','root'):
            if target=='root': recs=[r for r in records if r['large']]
            else: recs=records
            for metric, endpoint in [('partial_full', None),('raw',None)]:
                vals={s:[] for s in DEFAULT_SUBJECTS}
                for r in recs:
                    q=ssm_metrics(r['features'][feat],r,target,'non_overlap')
                    vals[r['subject']].append(q[metric])
                if feat=='feat_dyn_cir' and metric=='partial_full': endpoint_values['dyn_relative_partial_full_pos' if target=='relative' else 'dyn_root_partial_full_pos']={s:float(np.nanmean(v)) for s,v in vals.items()}
                if feat=='feat_dyn_cir' and metric=='raw': endpoint_values['dyn_same_speed_relative_pos' if target=='relative' else 'dyn_same_speed_root_pos']={s:float(np.nanmean([same_speed(r['features'][feat],r,target)['raw'] for r in recs if r['subject']==s])) for s in DEFAULT_SUBJECTS}
            if feat in ('feat_dyn_cir','feat_combined') and target in ('relative','root'):
                vals={s:[] for s in DEFAULT_SUBJECTS}; magvals={s:[] for s in DEFAULT_SUBJECTS}
                for r in recs:
                    vals[r['subject']].append(ssm_metrics(r['features'][feat],r,target)['partial_full']); magvals[r['subject']].append(ssm_metrics(r['features']['feat_mag'],r,target)['partial_full'])
                key=f'{"dyn" if feat=="feat_dyn_cir" else "combined"}_vs_mag_{target}_partial_full'; endpoint_values[key]={s:float(np.nanmean(vals[s])-np.nanmean(magvals[s])) for s in DEFAULT_SUBJECTS}
    tests=[]
    for name in MAIN_ENDPOINTS:
        v=endpoint_values[name]
        tests.append(dict(endpoint=name, **sign_test(v)))
    holm(tests)
    # centered level 1.5
    level={}; alpha_counts={}
    for feat in ('feat_mag','feat_dyn_cir'):
        for centered,label in ((True,feat+'_centered'),(False,feat+'_raw_ext')):
            print(f'Level 1.5 {label}',flush=True)
            pred,sel=evaluate_level(records,feat,centered,False); shuf,_=evaluate_level(records,feat,centered,True)
            y=np.stack([r['y'] for r in records]); large=np.array([r['large'] for r in records]); people=np.array([r['subject'] for r in records]); rooms=np.array([r['room'] for r in records]); actions=np.array([r['action'] for r in records])
            level[label]=dict(original=dict(**summarize(error_stats(pred,y,'cross_room'),np.ones(len(records),bool),large)), recording_frame_shuffle=dict(**summarize(error_stats(shuf,y,'cross_room'),np.ones(len(records),bool),large)))
            # expand standard grouping
            for mode,pp in [('original',pred),('recording_frame_shuffle',shuf)]:
                stats=error_stats(pp,y,'cross_room'); level[label][mode]=dict(overall=summarize(stats,np.ones(len(records),bool),large),large_18=summarize(stats,large,large),static_root_9=summarize(stats,~large,large),by_subject={s:summarize(stats,people==s,large) for s in DEFAULT_SUBJECTS},by_room={r:summarize(stats,rooms==r,large) for r in ROOMS},by_action={a:summarize(stats,actions==a,large) for a in ACTIONS},alpha_selection=sel)
            alpha_counts[label]={'relative':{},'root':{}}
            for z in sel.values():
                for k in ('relative','root'): alpha_counts[label][k][str(z['alpha_'+k])]=alpha_counts[label][k].get(str(z['alpha_'+k]),0)+1
    report=dict(protocol=dict(subjects=DEFAULT_SUBJECTS,rooms=ROOMS,actions=ACTIONS,recordings=len(records),target_frames=TARGET_FRAMES.tolist(),lag4=True,lag0=True,features={f:int(records[0]['features'][f].shape[1]) for f in FEATURES},static_root_actions=STATIC,uses_csi_cache=False,reads_e04=False,main_endpoint_family=list(MAIN_ENDPOINTS),alpha_grid_ext=ALPHAS_EXT,centered_definition='x and relative y centered independently per recording; root y is already recording-centered',cross_recording_mismatch='same room, same subject, same large/static group, different action'),ssm=dict(rows=ssm_rows,main_tests=tests),level15=level,alpha_selection_counts=alpha_counts,elapsed_seconds=time.perf_counter()-started)
    tmp=args.out.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(args.out); print(f'Saved {args.out}',flush=True)

if __name__=='__main__': main()
