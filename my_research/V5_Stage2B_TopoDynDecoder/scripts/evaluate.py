"""Held-out clip evaluation, subject-equal summaries, and preregistered full tests."""
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from core import GROUPS, OFFSET, csv_out, text
from frozen_math import align_pose, holm, paired
from model import BONES

METRICS = ('rel_mpjpe_mm','pa_mpjpe_mm','rigid_pa_mpjpe_mm','bone_len_mae_mm',
           'dyn_cos','topo_rho','speed_rho','mean_g_dyn')
REL, _, RIGID, _, DYN, TOPO, SPEED, _ = METRICS
EDGE0, EDGE1 = np.array(BONES).T
U, V = np.triu_indices(50, k=10)
OFFSET_RANK = rankdata(OFFSET[U,V]); OFFSET_RANK -= OFFSET_RANK.mean()
OFFSET_NORM = OFFSET_RANK @ OFFSET_RANK


def cosine(a,b):
    den = np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.divide((a*b).sum(-1), den, out=np.zeros_like(den), where=den>1e-12).clip(-1,1)


def rank_center(x):
    ranks = rankdata(x, axis=-1)
    return ranks - ranks.mean(-1,keepdims=True)


def partial(x):
    x = rank_center(x)
    return x - ((x@OFFSET_RANK)/OFFSET_NORM)[..., None]*OFFSET_RANK


def measure(pred, gt, gates=None):
    pred, gt = np.asarray(pred, dtype=np.float64), np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 4 or pred.shape[1:] != (50,17,3):
        raise ValueError('Expected predictions and truth with shape (B,50,17,3)')
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise FloatingPointError('Nonfinite evaluation coordinates')
    def mpjpe(p):
        return np.linalg.norm(p-gt, axis=-1).mean((1,2))
    def bones(p):
        return np.linalg.norm(p[:,:,EDGE0]-p[:,:,EDGE1], axis=-1)
    def graph(p):
        return -np.linalg.norm(p[:,U]-p[:,V],axis=-1).mean(-1)
    def dynamic(p):
        return (p-p.mean(1,keepdims=True)).reshape(len(p),-1)
    def speed(p):
        return np.linalg.norm(np.diff(p,axis=1).reshape(len(p),49,-1),axis=-1)/np.sqrt(17.)
    raw = (mpjpe(pred), mpjpe(align_pose(pred,gt)), mpjpe(align_pose(pred,gt,False)),
           np.abs(bones(pred)-bones(gt)).mean((1,2)), cosine(dynamic(pred),dynamic(gt)),
           cosine(partial(graph(pred)),partial(graph(gt))), cosine(rank_center(speed(pred)),rank_center(speed(gt))))
    if not all(np.isfinite(values).all() for values in raw):
        raise FloatingPointError('Nonfinite evaluation statistic')
    return [dict(zip(METRICS, (float(values[i]) for values in raw)),
                 mean_g_dyn='' if gates is None else float(gates[i])) for i in range(len(pred))]


def aggregate(rows, keys):
    bins = defaultdict(list)
    for r in rows:
        bins[tuple(r[k] for k in keys)].append(r)
    result = []
    for key, values in sorted(bins.items()):
        row = dict(zip(keys,key))
        row['n_rows'] = len(values)
        for name in METRICS:
            valid = [r[name] for r in values if r[name]!='']
            row[name] = float(np.mean(valid)) if valid else ''
        result.append(row)
    return result


def output(out, protocol, raw, clips, *, full):
    if not raw:
        return []
    rows = [dict(r, room=clips[r['clip_index']][0], subject=clips[r['clip_index']][1],
                 action=clips[r['clip_index']][2]) for r in raw]
    strata = [dict(r,group=g) for r in rows for g,members in GROUPS.items() if r['action'] in members]
    keys = ['arm','condition','group']
    by_seed = aggregate(strata, keys+['seed','subject','room'])
    by_person = aggregate(by_seed, keys+['subject','room'])
    for r in by_seed:
        r['seed'] = str(r['seed'])
    for r in by_person:
        r['seed'] = 'mean'
    seeds = aggregate(by_seed, keys+['seed'])
    combined = aggregate(by_person, keys+['seed'])
    table = seeds + combined
    indexed = defaultdict(list)
    for row in seeds:
        indexed[tuple(row[k] for k in keys)].append(row)
    for row in table:
        row['n_subjects'] = row.pop('n_rows')
        if row['seed'] == 'mean':
            other = indexed[tuple(row[k] for k in keys)]
            row['n_seeds'] = len(other)
            for name in METRICS:
                result = [x[name] for x in other if x[name]!='']
                row[name+'_seed_sd'] = float(np.std(result,ddof=1)) if len(result)>1 else ''
    csv_out(out/f'{protocol}_summary.csv', table)
    csv_out(out/f'{protocol}_per_subject.csv', by_seed + by_person)
    if protocol == 'loro':
        csv_out(out/'loro_anticheat.csv', [row for row in table if row['arm']=='full_topo_dyn' or row['condition']!='normal'])
        if full:
            per_seed_action = aggregate(rows, ['arm','condition','action','subject','seed'])
            per_subject_action = aggregate(per_seed_action,['arm','condition','action','subject'])
            csv_out(out/'loro_per_action.csv', aggregate(per_subject_action,['arm','condition','action']))
    return by_seed + by_person


def statistics(out, loro, loao):
    main = ('full_topo_dyn','normal')
    def c(name): return ('full_topo_dyn',name)
    def arm(name): return (name,'normal')
    specs = {
        'F1': ('loro','all_27','mean', [(arm('const_sentinel'),REL),(c('gmed_self'),REL),
               (c('output_time_reverse'),REL),(c('input_frame_shuffle'),REL),
               (arm('amp_topo_dyn'),REL),(arm('spec_only_no_S'),REL)]),
        'F2': ('loro','large_18','mean',[(c('gmed_self'),REL),(arm('lag0_misaligned'),REL),
               (arm('amp_topo_dyn'),RIGID),(c('input_frame_shuffle'),DYN),(arm('no_topo_loss'),TOPO)]),
        'F3': ('loao', None,'42',[(arm('loao_const_gmed'),REL,'all_27'),(c('gmed_self'),REL,'large_18'),
               (c('input_frame_shuffle'),TOPO,'large_18'),(c('input_frame_shuffle'),SPEED,'large_18')])}
    index = {(protocol,r['seed'],r['group'],r['arm'],r['condition'],r['subject']):r
             for protocol,rows in (('loro',loro),('loao',loao)) for r in rows}
    results, messages = [], ['Stage 2B directional evidence (delta > 0 and family Holm p < .05); not a next-stage unlock.']
    subjects = [f'S{i:02}' for i in range(1,31)]
    for family,(protocol,group,seed,tests) in specs.items():
        rows = []
        for i,(control,metric,*subset) in enumerate(tests,1):
            g = group if group is not None else subset[0]
            a,b = ([index.get((protocol,seed,g,*method,s),{}).get(metric) for s in subjects] for method in (main,control))
            row = dict(family=family, test=i, protocol=protocol, seed=seed, group=g, metric=metric,
                       main='/'.join(main), control='/'.join(control))
            matched = [(x,y) for x,y in zip(a,b) if isinstance(x,(int,float)) and isinstance(y,(int,float))]
            row['n'] = len(matched)
            if len(matched)==30:
                x,y = np.asarray(matched).T
                row.update(main_mean=float(x.mean()), control_mean=float(y.mean()),
                           **paired(y-x if metric in (REL,RIGID) else x-y))
            rows.append(row)
        if all('p' in row for row in rows):
            holm(rows)
        for row in rows:
            row['directional_pass'] = int(row.get('delta',0)>0 and row.get('holm_p',1)<.05) if 'holm_p' in row else ''
        passed = sum(row['directional_pass']==1 for row in rows)
        incomplete = sum('holm_p' not in row for row in rows)
        messages.append(f'{family}: {passed}/{len(rows)} pass; {incomplete} incomplete')
        results.extend(rows)
    csv_out(out/'holm_stats.csv', results)
    text(out/'gate_decision.txt', '\n'.join(messages)+'\n')

