"""Oracle topology, within-clip signal truth, and subject-equal reporting."""
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from core import (GROUPS, ACTIONS, SEED, OFFSET, REVERSE, HALF_ROLL, SAMPLE, pair_mask, permute_ssm, csv_out, text)
from features import ARMS
from frozen_math import align_pose, corr, similarity

MASKS = ('all_pairs','active_only_clipmed','active_only_60mm')


def mpjpe_matrix(a):
    return np.linalg.norm(a[:,None]-a[None,:],axis=-1).mean(-1)


def active_frames(d_init,mode):
    if mode=='all_pairs':
        return np.ones(50,bool)
    keep = np.zeros(50,bool)
    threshold = np.median(d_init[5:45]) if mode=='active_only_clipmed' else 60.
    keep[5:45] = d_init[5:45]>=threshold
    return keep


def masks(gt, mode):
    ok = pair_mask(active_frames(gt.d_init,mode),10)
    up = np.triu(ok,1)
    return ok,up,int(up.sum())


def rho(x,y):
    return corr(rankdata(x),rankdata(y))


def rank_partial(values,confounds):
    x = rankdata(values,axis=0); x -= x.mean(axis=0)
    c = rankdata(confounds,axis=0); c -= c.mean(axis=0)
    return x-c@np.linalg.lstsq(c,x,rcond=None)[0]


def aggregate(rows, key_fields, metric_fields):
    """Actions are averaged within each subject before group-level aggregation."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in key_fields)].append(row)
    def average(bucket, field):
        v = [r[field] for r in bucket if isinstance(r.get(field),(int,float,np.integer,np.floating)) and np.isfinite(r[field])]
        return float(np.mean(v)) if v else ''
    return [dict(zip(key_fields,key),n_rows=len(bucket),**{f:average(bucket,f) for f in metric_fields})
            for key,bucket in sorted(buckets.items())]


def group_rows(rows):
    return [dict(r,group=g) for r in rows for g,a in GROUPS.items() if r['action'] in a]


def oracle_symmetry(keys, ground, out):
    rows, topology = [], []
    for (room,subject,action),gt in zip(keys,ground):
        s = -mpjpe_matrix(gt.rel)
        topology.append(s)
        cosine = similarity((gt.rel-gt.rel.mean(axis=0)).reshape(50,-1))
        for mode in MASKS:
            _,up,n = masks(gt,mode)
            head = dict(room=room,subject=subject,action=action,mask=mode,n_pairs=n,skipped=int(n<20))
            if n>=20:
                d = -s[up]
                head.update(gt_rev_rho=rho(s[up],permute_ssm(s,REVERSE)[up]),
                            gt_hroll_rho=rho(s[up],permute_ssm(s,HALF_ROLL)[up]),
                            gt_cos_dyn_rev_rho=rho(cosine[up],permute_ssm(cosine,REVERSE)[up]),
                            gt_cos_dyn_hroll_rho=rho(cosine[up],permute_ssm(cosine,HALF_ROLL)[up]),
                            gt_dist_mean_mm=float(d.mean()),gt_dist_q25_mm=float(np.quantile(d,.25)),
                            gt_dist_median_mm=float(np.median(d)),gt_dist_q75_mm=float(np.quantile(d,.75)),active_frames=int(active_frames(gt.d_init,mode).sum()))
            rows.append(head)
    fields = tuple(dict.fromkeys(k for r in rows for k in r if k not in ('room','subject','action','mask')))
    csv_out(out/'oracle_gt_symmetry_per_action.csv',aggregate(rows,('action','mask'),fields))
    return np.stack(topology)


def nn_errors(score,allowed,rel,pa):
    valid_queries = np.flatnonzero(allowed.any(1))
    order = np.argsort(-np.where(allowed,score,-np.inf),axis=-1,kind='stable')
    result = {}
    for k in (1,3):
        q = valid_queries[allowed.sum(1)[valid_queries]>=k]
        idx = order[q,:k]
        result.update({f'nn{k}_rel_mm':float(rel[q[:,None],idx].mean()) if len(q) else '',
                       f'nn{k}_pa_mm':float(pa[q[:,None],idx].mean()) if len(q) else ''})
    return result


def module_b(keys,ground,packs,out,deadline):
    by_key = dict(zip(keys,packs))
    people = defaultdict(list)
    for r,s,a in keys:
        people[r,a].append(s)
    detail = []
    for ix,((room,subject,action),gt,pack) in enumerate(zip(keys,ground,packs)):
        deadline.check()
        rel = mpjpe_matrix(gt.rel)
        norm = align_pose(gt.rel, np.broadcast_to(gt.med,gt.rel.shape))
        py = -mpjpe_matrix(norm)
        pa = np.linalg.norm(align_pose(gt.rel[None,:],gt.rel[:,None])-gt.rel[:,None],axis=-1).mean(-1)
        raw_speed = np.expm1(gt.velocity[SAMPLE])
        vd = np.abs(np.subtract.outer(raw_speed,raw_speed)); vs = np.add.outer(raw_speed,raw_speed)*.5
        candidates = people[room,action]
        cross = by_key[room,candidates[(candidates.index(subject)+1)%len(candidates)],action] if len(candidates)>1 else None
        perm = np.random.default_rng(SEED+ix).permutation(50)
        for lag in (-4,0):
            suffix = '_lag0' if lag==0 else ''
            energy = pack['energy'+suffix].astype(float)
            ed = np.abs(np.subtract.outer(energy,energy))
            score = {}
            for arm in ARMS:
                field = 'S_'+arm+suffix
                s = pack[field].astype(float)
                score[arm,'normal'] = s
                score.update({(arm,c):permute_ssm(s,p) for c,p in (('time_reverse',REVERSE),('half_roll',HALF_ROLL),('shuffle',perm))})
                if cross is not None:
                    score[arm,'cross_clip_same_action_diff_subj'] = cross[field].astype(float)
            for mode in MASKS:
                ok,up,count = masks(gt,mode)
                common = dict(room=room,subject=subject,action=action,lag=lag,mask=mode,n_pairs=count,
                              n_active_frames=int(active_frames(gt.d_init,mode).sum()),skipped=int(count<20))
                if count>=20:
                    normal_r, normal_h = [rho((-rel)[up],permute_ssm(-rel,p)[up]) for p in (REVERSE,HALF_ROLL)]
                    common.update(rand_rel_mm=float(rel[ok].mean()),rand_pa_mm=float(pa[ok].mean()),
                                  gt_rev_residual=1-normal_r,gt_hroll_residual=1-normal_h)
                    res = rank_partial(np.column_stack([s[up] for s in score.values()]+[(-rel)[up],py[up]]),
                                       np.column_stack([v[up] for v in (OFFSET,ed,vd,vs)]))
                performance = {}
                for i,((arm,c),s) in enumerate(score.items()):
                    row = dict(common,arm=arm,control=c,status='ok' if count>=20 else 'skipped_lt20_pairs')
                    if count>=20:
                        row.update(partial_rho_rel=corr(res[:,i],res[:,-2]),partial_rho_pa=corr(res[:,i],res[:,-1]),
                                   **nn_errors(s,ok,rel,pa))
                        row['gain_mm'] = row['rand_rel_mm']-row['nn1_rel_mm']
                        if c in ('time_reverse','half_roll'):
                            row['wifi_self_residual'] = 1-rho(score[arm,'normal'][up],s[up])
                            row['partial_rho_drop_rel'] = performance[arm]-row['partial_rho_rel']
                        if c=='normal':
                            performance[arm] = row['partial_rho_rel']
                    detail.append(row)
                if cross is None:
                    detail.extend(dict(common,arm=a,control='cross_clip_same_action_diff_subj',status='unavailable_no_same_room_peer') for a in ARMS)
    csv_out(out/'modB_per_action_detail.csv',detail)
    fields = ('n_pairs','n_active_frames','skipped','partial_rho_rel','partial_rho_pa','nn1_rel_mm','nn3_rel_mm','nn1_pa_mm','nn3_pa_mm',
              'rand_rel_mm','rand_pa_mm','gain_mm','wifi_self_residual','partial_rho_drop_rel','gt_rev_residual','gt_hroll_residual')
    g = group_rows(detail)
    sub = aggregate(g,('group','subject','lag','mask','arm','control'),fields)
    summary = aggregate(sub,('group','lag','mask','arm','control'),fields)
    csv_out(out/'modB_active_only_summary.csv',summary)
    symmetry = ('wifi_self_residual','partial_rho_drop_rel','gt_rev_residual','gt_hroll_residual')
    csv_out(out/'modB_symmetry.csv',[r for r in summary if r['control'] in ('time_reverse','half_roll') and r['arm'] in ('unit_full','dyn_cir')])
    lines = ['Action ranking by median subject partial Rel rho, lag=-4 / min_gap=10 / normal. Gain = random eligible-pair mean minus NN-1.',
             'periodic_4 is explicitly flagged; rows may overlap if fewer than 10 scored actions.']
    for arm in ARMS:
        for mode in ('all_pairs','active_only_clipmed','active_only_60mm'):
            takes = [r for r in detail if r['lag']==-4 and r['mask']==mode and r['arm']==arm and r['control']=='normal' and r['status']=='ok']
            order = []
            for action in GROUPS['large_18']:
                part = [r for r in takes if r['action']==action]
                if part:
                    order.append((float(np.median([r['partial_rho_rel'] for r in part])),action,float(np.mean([r['gain_mm'] for r in part])),len(part)))
            order.sort(reverse=True)
            lines.append(f'\n{arm} / {mode} (scored actions={len(order)})')
            for label,rows in [('Top-5',order[:5]),('Bottom-5',order[-5:][::-1])]:
                lines.append(label)
                for pr,a,gain,n in rows:
                    tag = 'periodic_4' if a in GROUPS['periodic_4'] else 'non_periodic_14'
                    lines.append(f'{a} {tag} partial_rho_rel={pr:.6f} gain_mm={gain:.6f} n={n}')
    text(out/'modB_top5_bottom5.txt','\n'.join(lines)+'\n')
    skipped = {m:sum(r['skipped'] for r in detail if (r['mask'],r['lag'],r['arm'],r['control'])==(m,-4,'dyn_cir','normal')) for m in MASKS}
    return sub,skipped
