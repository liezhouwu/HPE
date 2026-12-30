"""Clip diagnostics, subject-equal summaries, preregistered paired comparisons."""
from collections import defaultdict

import numpy as np

from core import GROUPS, csv_out, text
from model import AMP, DIST, MAIN, PROTO, SPEC, centers
from primitives import base_metrics, holm, paired

BASE = ('rel_mpjpe_mm','pa_mpjpe_mm','rigid_pa_mpjpe_mm','bone_len_mae_mm','dyn_cos','topo_rho','speed_rho')
METRICS = BASE+('pred_dyn_rms_mm','gt_dyn_rms_mm','dyn_rms_ratio','static_err_mm','dyn_res_err_mm',
                'proto_entropy_norm','proto_max_weight')
REL,RIGID,TOPO = BASE[0],BASE[2],BASE[5]
BANNER = 'SMOKE_ONLY_N3_NOT_FOR_STATS'


def measure(pred,gt,weights=None,*,pred_center=None,gt_center=None):
    pred,gt = np.asarray(pred,dtype=float),np.asarray(gt,dtype=float)
    raw = base_metrics(pred,gt)
    pred_center = centers(pred) if pred_center is None else pred_center
    gt_center = centers(gt) if gt_center is None else gt_center
    def rms(x):
        # Equivalent to subtracting the time mean, with exact zero for constant clips.
        x = x[:,:,1:] - x[:,:1,1:]
        x -= x.mean(1,keepdims=True)
        return np.sqrt(np.square(x).sum(-1).mean((1,2)))
    p,g = rms(pred),rms(gt)
    static = np.linalg.norm(pred_center-gt_center,axis=-1).mean(-1)
    residual = (pred-pred_center[:,None])-(gt-gt_center[:,None])
    dyn = np.linalg.norm(residual,axis=-1).mean((1,2))
    values = (*raw,p,g,p/(g+1e-6),static,dyn)
    if weights is not None:
        w = np.asarray(weights,dtype=float)
        if not np.isfinite(w).all() or (w<0).any() or not np.allclose(w.sum(-1),1,atol=1e-6):
            raise FloatingPointError('Invalid prototype weights')
        values += (-(w*np.log(np.maximum(w,np.finfo(float).tiny))).sum(-1)/np.log(w.shape[-1]),w.max(-1))
    if not all(np.isfinite(v).all() for v in values):
        raise FloatingPointError('Nonfinite diagnostics')
    return [dict(zip(METRICS,map(float,row))) for row in zip(*values)]


def aggregate(rows,keys):
    bins = defaultdict(list)
    for r in rows:
        bins[tuple(r[k] for k in keys)].append(r)
    result = []
    for key,values in sorted(bins.items()):
        row=dict(zip(keys,key),n_rows=len(values))
        for metric in METRICS:
            x=[r[metric] for r in values if r.get(metric,'')!='']
            row[metric] = float(np.mean(x)) if x else ''
        result.append(row)
    return result


def output(out,raw,clips,*,smoke):
    rows = [dict(r,room=clips[r['clip_index']][0],subject=clips[r['clip_index']][1],
                 action=clips[r['clip_index']][2]) for r in raw]
    group_rows = [dict(r,group=g) for r in rows for g,acts in GROUPS.items() if r['action'] in acts]
    keys=['arm','condition','group']
    seed_subject = aggregate(group_rows,keys+['subject','room','seed'])
    subject = aggregate(seed_subject,keys+['subject','room'])
    for r in subject:
        r['seed']='mean'
    seed_summary = aggregate(seed_subject,keys+['seed'])
    summary = aggregate(subject,keys+['seed'])
    seed_index=defaultdict(list)
    for r in seed_summary:
        seed_index[tuple(r[k] for k in keys)].append(r)
    for r in summary:
        by_seed = seed_index[tuple(r[k] for k in keys)]
        r['n_seeds']=len(by_seed)
        for m in METRICS:
            valid = [x[m] for x in by_seed if x[m]!='']
            r[m+'_seed_sd'] = float(np.std(valid,ddof=1)) if len(valid)>1 else ''
    table = seed_summary+summary
    for r in table:
        r['n_subjects']=r.pop('n_rows')
    if smoke:
        for r in table+seed_subject+subject:
            r['scope']=BANNER
    csv_out(out/'loro_summary.csv',table)
    csv_out(out/'loro_anticheat.csv',table)  # Keep each arm's normal reference next to its controls.
    csv_out(out/'loro_per_subject.csv',seed_subject+subject)
    if not smoke:
        action_keys = ['arm','condition','action']
        one = aggregate(rows,action_keys+['subject','seed'])
        means = aggregate(one,action_keys+['subject'])
        for r in means:
            r['seed']='mean'
        # Aggregate homogeneous numeric seeds and the textual mean separately.
        by_action_seed = aggregate(one,action_keys+['seed'])
        by_action_mean = aggregate(means,action_keys+['seed'])
        csv_out(out/'loro_per_action.csv',by_action_seed+by_action_mean)
    return seed_subject+subject,summary


def statistics(out,rows):
    def normal(a): return (a,'normal')
    def test(a,b,g='all_27',m=REL): return (normal(a),b,g,m)
    const = normal('const_sentinel')
    families = {
        'F1': [test(MAIN,b) for b in (const,(MAIN,'gmed_self'),(MAIN,'output_time_reverse'),
                                    (MAIN,'input_frame_shuffle'),normal(AMP),normal(SPEC))],
        'F2': [test(PROTO,const),test(PROTO,(PROTO,'gmed_self')),
               test(DIST,(DIST,'gmed_self'),'large_18'),test(DIST,normal(MAIN),'large_18',TOPO),
               test(MAIN,const,m=RIGID)],
    }
    index = {(r['seed'],r['group'],r['arm'],r['condition'],r['subject']):r for r in rows}
    results=[]
    messages=['Stage 2B Fix: directional evidence (delta > 0 and family Holm p < .05); not a next-stage unlock.']
    for seed in ('mean',42):
        for family, contrasts in families.items():
            block=[]
            for i,(main,control,group,metric) in enumerate(contrasts,1):
                matched=[]
                for j in range(1,31):
                    s=f'S{j:02}'
                    a,b=(index.get((seed,group,*arm,s),{}).get(metric) for arm in (main,control))
                    if isinstance(a,(float,int)) and isinstance(b,(float,int)):
                        matched.append((a,b))
                r=dict(family=family,test=i,seed=seed,group=group,metric=metric,main='/'.join(main),
                       control='/'.join(control),n=len(matched))
                if r['n']==30:
                    a,b=np.asarray(matched).T
                    r.update(main_mean=float(a.mean()),control_mean=float(b.mean()),**paired(a-b if metric==TOPO else b-a))
                block.append(r)
            if all('p' in r for r in block):
                holm(block)
            for r in block:
                r['directional_pass'] = int(r['delta']>0 and r['holm_p']<.05) if 'holm_p' in r else ''
            passes=sum(r['directional_pass']==1 for r in block)
            incomplete=sum('holm_p' not in r for r in block)
            messages.append(f'{family}, seed={seed}: {passes}/{len(block)} pass, {incomplete} incomplete')
            results+=block
    csv_out(out/'holm_stats.csv',results)
    text(out/'gate_decision.txt','\n'.join(messages)+'\n')
