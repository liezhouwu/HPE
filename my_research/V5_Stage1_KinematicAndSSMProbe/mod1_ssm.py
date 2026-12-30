"""Within-recording SSM metrics with matched temporal and cross-person controls."""
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from config import DENSE_FRAMES, LAGS, PERIODIC, ROOMS, STATIC, TARGET_FRAMES, write_csv
from stats_utils import align_pose, corr, distances, distribution, holm, paired
from io_and_csi import ARMS


def rank_residualize(v, confounds):
    c = rankdata(confounds,axis=0)
    c = c-c.mean(0)
    ranks = rankdata(v,axis=0)
    ranks = ranks-ranks.mean(0)
    return ranks-c@np.linalg.lstsq(c,ranks,rcond=None)[0]


def partial_spearman(x,y,c):
    residual = rank_residualize(np.column_stack((x,y)),c)
    return corr(residual[:,0],residual[:,1])


def retrieval_indices(s, gap, k):
    mask = np.abs(np.subtract.outer(np.arange(len(s)),np.arange(len(s))))>=gap
    if mask.sum(1).min() < k:
        raise ValueError('Insufficient distinct retrieval candidates')
    return np.argsort(-np.where(mask,s,-np.inf),axis=1,kind='stable')[:,:k]


def aggregate(rows, values, groups):
    bins = defaultdict(list)
    for row in rows:
        bins[tuple(row[k] for k in groups)].append([row[k] for k in values])
    return [dict(zip(groups,key),**dict(zip(values,np.asarray(v).mean(0))),n_clips=len(v)) for key,v in sorted(bins.items())]


def analyze(records,out):
    rows, examples = [], []
    subjects = defaultdict(list)
    for r in records:
        subjects[r.key[0],r.key[2]].append(r.key[1])
    lookup = {r.key:r for r in records}
    sample = TARGET_FRAMES-DENSE_FRAMES[0]
    for idx,r in enumerate(records):
        room,subject,action = r.key
        pool = subjects[room,action]
        other = lookup[room,pool[(pool.index(subject)+1)%len(pool)],action]
        y = r.pose
        y_metric = np.stack((-distances(y.rel),-distances(y.pa),-distances(y.root[sample])),axis=-1)
        rel_error = np.linalg.norm(y.rel[:,None]-y.rel[None,:],axis=-1).mean(-1)
        aligned = align_pose(y.rel[None,:],y.rel[:,None])
        pa_error = np.linalg.norm(aligned-y.rel[:,None],axis=-1).mean(-1)
        velocity = y.speed[sample]
        vd = np.abs(np.subtract.outer(velocity,velocity))
        vs = np.add.outer(velocity,velocity)*.5
        td = np.abs(np.subtract.outer(np.arange(50),np.arange(50)))
        perm = np.random.default_rng(42+idx).permutation(50)
        controls = dict(recording_frame_shuffle=perm,time_reverse=np.arange(49,-1,-1),half_roll=np.roll(np.arange(50),25))
        for lag in LAGS:
            wifi = r.wifi[lag,'normal']
            cross = other.wifi[lag,'normal'].ssm
            ed = np.abs(np.subtract.outer(wifi.energy,wifi.energy))
            mats = [('rand_mean','baseline',np.zeros_like(vd)),('gt_speed_matched_topK','baseline',-vd),
                    ('doppler_topK','baseline',wifi.ssm[ARMS[-1]])]
            for arm in ARMS:
                s = wifi.ssm[arm]
                mats.extend([(arm,'normal',s),(arm,'negative_euclidean',wifi.euclid[arm]),
                             (arm,'cross_clip_same_action_diff_subj',cross[arm])])
                mats.extend((arm,c,s[np.ix_(p,p)]) for c,p in controls.items())
            if lag == -4 and action in PERIODIC and not any(z[0]==action for z in examples):
                examples.append((action,*r.key[:2],y_metric[...,0],wifi.ssm[ARMS[2]],cross[ARMS[2]]))
            for gap in (5,10):
                i,j = np.triu_indices(50,gap)
                npairs = np.column_stack([s[i,j] for _,_,s in mats]+[y_metric[i,j]])
                confounds = np.column_stack((td[i,j],ed[i,j],vd[i,j],vs[i,j]))
                ranks = rankdata(npairs,axis=0)
                residual = rank_residualize(npairs,confounds)
                for m,(arm,control,s) in enumerate(mats):
                    ind = retrieval_indices(s,gap,3)
                    masked = td>=gap
                    row = dict(room=room,subject=subject,action=action,lag=lag,min_gap=gap,arm=arm,control=control)
                    for k in (1,3):
                        for tag,error in (('rel',rel_error),('pa',pa_error)):
                            row[f'{tag}_top{k}_mm'] = float(error[masked].mean() if arm=='rand_mean' else error[np.arange(50)[:,None],ind[:,:k]].mean())
                    for t,name in enumerate(('rel','pa','root_dyn')):
                        row[f'rho_{name}'] = corr(ranks[:,m],ranks[:,-3+t])
                        row[f'partial_{name}'] = corr(residual[:,m],residual[:,-3+t])
                    rows.append(row)
    metrics = tuple(k for k in rows[0] if k.startswith(('rel_','pa_','rho_','partial_')))
    per_subject = []
    common = ('subject','room','lag','min_gap','arm','control')
    for group, acts in [('all_27',None),('large_18',lambda a:a not in STATIC),('static_root_9',lambda a:a in STATIC),
                        ('periodic',lambda a:a in PERIODIC)]:
        selected = rows if acts is None else [r for r in rows if acts(r['action'])]
        per_subject.extend(dict(group=group,**r) for r in aggregate(selected,metrics,common))
    write_csv(out/'mod1_ssm_per_subject.csv',per_subject)
    buckets = defaultdict(list)
    for row in per_subject:
        keys = (row['group'],row['lag'],row['min_gap'],row['arm'],row['control'])
        for room in ('all',row['room']):
            buckets[(*keys,room)].append(row)
    summary = []
    for key, group in sorted(buckets.items()):
        head = dict(zip(('group','lag','min_gap','arm','control','room'),key),n_subjects=len(group))
        summary.extend(dict(**head,metric=m,**distribution([r[m] for r in group])) for m in metrics)
    write_csv(out/'mod1_ssm_summary.csv',summary)
    sensitivity = [r for r in summary if r['control']=='negative_euclidean' and r['room']=='all']
    tests = []
    for group in ('all_27','large_18'):
        for lag in LAGS:
            for arm in ARMS[1:-1]:
                for ctrl in ('cross_clip_same_action_diff_subj','recording_frame_shuffle','doppler_topK'):
                    a = buckets[group,lag,10,arm,'normal','all']
                    b = buckets[group,lag,10,'doppler_topK','baseline','all'] if ctrl=='doppler_topK' else buckets[group,lag,10,arm,ctrl,'all']
                    assert [r['subject'] for r in a]==[r['subject'] for r in b]
                    for metric in ('partial_rel','rel_top1_mm','rel_top3_mm','pa_top1_mm','pa_top3_mm'):
                        sign = 1 if metric=='partial_rel' else -1
                        primary_scope = (group=='large_18' and lag==-4 and
                                         arm in ('ssm_conj_unit_full','ssm_conj_log_cir_dyn'))
                        family = (('M1' if not metric.startswith('pa_') else 'M1_secondary_PA')
                                  if primary_scope else 'M1_sensitivity')
                        tests.append(dict(group=group,lag=lag,min_gap=10,arm=arm,control=ctrl,metric=metric,family=family,
                                          **paired([sign*(x[metric]-y[metric]) for x,y in zip(a,b)])))
    for family in ('M1','M1_secondary_PA','M1_sensitivity'):
        subset = [r for r in tests if r['family']==family]
        for row in subset:
            row['family_n'] = len(subset)
        holm(subset)
    write_csv(out/'mod1_paired_holm.csv',tests)
    gate = []
    for group in ('all_27','large_18'):
        for lag in LAGS:
            for arm in ARMS[1:-1]:
                group_rows = buckets[group,lag,10,arm,'normal','all']
                q = [r for r in tests if (r['group'],r['lag'],r['arm'])==(group,lag,arm)]
                rho = float(np.median([r['rho_rel'] for r in group_rows]))
                partial = float(np.median([r['partial_rel'] for r in group_rows]))
                primary = [r for r in q if r['family']=='M1' and r['metric']=='partial_rel' and r['control']!='doppler_topK']
                significant = len(primary)==2 and all(r['holm_p']<.01 and r['delta']>0 for r in primary)
                gain = min(r['delta'] for r in q if r['metric'] in ('rel_top1_mm','rel_top3_mm') and r['control']!='recording_frame_shuffle')
                state = ('GO' if significant and rho>=.20 and partial>=.15 and gain>=8 else
                         'WEAK' if significant and (.07<=partial<.15 or 3<=gain<8) else 'NO-GO')
                gate.append(dict(group=group,arm=arm,lag=lag,rho=rho,partial_rho=partial,min_retrieval_gain_mm=gain,
                                 primary_family=bool(primary),significant_against_both=significant,state=state))
    if examples:
        from matplotlib import pyplot as plt
        fig,axes = plt.subplots(len(examples),3,figsize=(8,2.5*len(examples)),squeeze=False,layout='constrained')
        for row,(action,room,subject,y,x,c) in enumerate(examples):
            for col,(matrix,title) in enumerate(zip((y,x,c),('GT relative (negative mm L2)','Same-clip CIR cosine','Cross-subject CIR cosine'))):
                im = axes[row,col].imshow(matrix,cmap='viridis',aspect='equal')
                axes[row,col].set_title(title,fontsize=8); fig.colorbar(im,ax=axes[row,col],shrink=.72)
            axes[row,0].set_ylabel(f'{room}/{subject}/{action}')
        fig.savefig(out/'ssm_examples.png',dpi=145); plt.close(fig)
    return dict(gate=gate,negative_euclidean=sensitivity,stats=tests)
