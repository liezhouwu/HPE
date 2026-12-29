"""Within-clip guarded lag probe; no validation/query packet intersection."""
from collections import defaultdict
import numpy as np
from config import LAGS,ROOMS
from features import FIT,QUERY,check_overlap
from metrics import median,paired,temporal

ALPHAS=10.**np.arange(1,7)


def ridge_grid(x,y,q,alphas=ALPHAS):
    mu=x.mean(0); sd=x.std(0).clip(1e-8); a=(x-mu)/sd; b=(q-mu)/sd
    ym=y.mean(0); val,u=np.linalg.eigh(a@a.T); left=(b@a.T)@u; right=u.T@(y-ym)
    return [(left*(1/(val.clip(0)+w)))@right+ym for w in alphas]


def scores(p,y):
    e=p.reshape(-1,17,3)-y.reshape(-1,17,3)
    return np.array([np.linalg.norm(e[:,0],axis=-1).mean(),np.linalg.norm(e[:,1:],axis=-1).sum(-1).mean()/17.])


def features_fit(x,train_target,query_target):
    # No test-side statistics or tuning; prefix holdout blocks are chronological.
    blocks=np.array_split(np.arange(len(FIT)),4); loss=np.zeros((len(ALPHAS),2))
    for k in range(1,len(blocks)):
        tr=np.concatenate(blocks[:k]); va=blocks[k]
        pp=ridge_grid(x[FIT[tr]],train_target[tr],x[FIT[va]])
        loss+=np.stack([scores(p,train_target[va]) for p in pp])
    root,rel=loss.argmin(0); preds=ridge_grid(x[FIT],train_target,x[QUERY],ALPHAS[[root,rel]])
    return scores(np.c_[preds[0][:,:3],preds[1][:,3:]],query_target)


def run_a(records,keys):
    check_overlap(); rows=[]
    for i,(r,key) in enumerate(zip(records,keys)):
        if not r['A']:continue
        name=dict(zip(('room','subject','action'),map(str,key)))
        gt=r['y']; root=gt[:,0]; y=np.concatenate(((root-root[FIT].mean(0))[:,None],(gt-root[:,None])[:,1:]),axis=1).reshape(len(gt),-1)
        tr,te=y[FIT],y[QUERY]
        base={k:scores(np.broadcast_to(v,te.shape),te) for k,v in (('static_median',median(tr.reshape(-1,17,3)).ravel()),('static_mean',tr.mean(0)))}
        for mode,groups in r['A'].items():
            for lg,lag in enumerate(LAGS):
                def append(arm,s,window):
                    rows.append(dict(**name,mode=mode,lag=lag,arm=arm,window=window,d_root_err_mm=float(s[0]),rel_mpjpe_mm=float(s[1])))
                for wd,window in enumerate(('full31','first15','last15')):
                    x=groups[wd,lg]; append('ridge',features_fit(x,tr,te),window)
                if lag in (-4,0):
                    for k,v in base.items(): append(k,v,'full31')
                    for control in ('time_reverse','half_roll','recording_frame_shuffle'):
                        xx=groups[0,lg].copy(); xx[QUERY]=temporal(xx[QUERY].T[None],control,42+i)[0].T
                        append(control,features_fit(xx,tr,te),'full31')
    by=defaultdict(list); bins=defaultdict(list)
    for r in rows:
        label=tuple(r[k] for k in ('mode','window','lag','arm')); by[label].append(r)
        if r['arm']=='ridge': bins[r['mode'],r['window'],r['room'],r['subject'],r['action']].append(r)
    curve=[]; data={}
    mnames=('d_root_err_mm','rel_mpjpe_mm')
    for (mode,w,lag,arm),rs in by.items():
        pe=defaultdict(list)
        for r in rs: pe[r['subject']].append([r[k] for k in mnames])
        p={s:dict(zip(mnames,np.mean(v,0).tolist())) for s,v in pe.items()}
        data[f'{mode}/{w}/{lag}/{arm}']={'subjects':p}
        for scope in ('all',*ROOMS):
            ids={r['subject'] for r in rs if scope=='all' or r['room']==scope}
            if ids: curve.append(dict(mode=mode,window=w,lag=lag,arm=arm,scope=scope,n=len(ids),**{k:float(np.mean([p[s][k] for s in sorted(ids)])) for k in mnames}))
    distribution=[]; best=[]; person=[]
    ps=defaultdict(lambda:defaultdict(list))
    for (mode,w,room,s,a),r in bins.items():
        for z in r: ps[mode,w,room,s][z['lag']].append(z['d_root_err_mm'])
        z=min(r,key=lambda z:(z['d_root_err_mm'],abs(z['lag']),z['lag']))
        best.append(dict(mode=mode,window=w,room=room,subject=s,action=a,best_lag=z['lag'],d_root_err_mm=z['d_root_err_mm']))
    for (mode,w,room,s),q in ps.items():
        v={k:float(np.mean(x)) for k,x in q.items()}; lag=min(v,key=lambda z:(v[z],abs(z),z)); person.append(dict(mode=mode,window=w,room=room,subject=s,best_lag=lag,d_root_err_mm=v[lag]))
    for name,arr in [('clip',best),('subject',person)]:
        groups=defaultdict(list)
        for z in arr: groups[z['mode'],z['window'],z['room']].append(z['best_lag'])
        for (mode,w,room),v in groups.items():
            dist={lag:v.count(lag) for lag in LAGS}; peak=max(dist.values())
            distribution.append(dict(unit=name,mode=mode,window=w,room=room,n=len(v),mode_lags=[k for k,n in dist.items() if n==peak],
                                     median=float(np.median(v)),iqr=np.quantile(v,[.25,.75]).tolist(), frac_minus5_to_minus3=float(np.mean(np.isin(v,[-5,-4,-3]))),counts=dist))
    contrasts=[]
    for mode in ('legacy_db','linear_amp'):
        contrasts.append((f'{mode}/full31/-4/ridge',f'{mode}/full31/0/ridge',mnames))
        for lg in (-4,0):
            for arm in ('static_median','static_mean','recording_frame_shuffle','time_reverse','half_roll'):
                contrasts.append((f'{mode}/full31/{lg}/ridge',f'{mode}/full31/{lg}/{arm}',mnames))
    contrasts.extend((f'linear_amp/full31/{lag}/ridge',f'legacy_db/full31/{lag}/ridge',mnames) for lag in (-4,0))
    return dict(curve=curve,per_clip=best,per_subject_lag=person,distribution=distribution,arm_subjects=data,tests=paired(data,contrasts),packet_overlap=0)
