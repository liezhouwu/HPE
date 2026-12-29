"""Equal-person tables and paired double-sided sign-flip families."""
import numpy as np
from guard_and_io import ROOMS,METRICS
FIELDS=(*METRICS,'root_mse_x','root_mse_y','root_mse_z','top1','top3','entropy')


def vector_dict(x):
    return {k:float(v) for k,v in zip(FIELDS,x) if np.isfinite(v) and not k.startswith('root_mse_')}|{'root_rmse_xyz_mm':np.sqrt(x[4:7]).tolist()}


def summarize(book,ids):
    by={}; result={}; anchors={}
    for name,entries in book.items():
        p={i:[] for i in ids}; a={}
        for q,arr,anchor in entries:
            for i,v in zip(q,arr): p[i].append(v)
            if anchor is not None: a.setdefault(anchor,[]).append(arr.mean(0))
        if any(not p[i] for i in ids): raise ValueError(f'Incomplete subject coverage: {name}')
        x=np.stack([np.mean(p[i],axis=0) for i in ids]); by[name]=x
        result[name]=dict(overall=vector_dict(x.mean(0)),rooms={r:vector_dict(x[np.asarray(ids)//10==j].mean(0)) for j,r in enumerate(ROOMS)},
                          predictions_per_subject={f'S{i+1:02d}':len(p[i]) for i in ids})
        anchors[name]={i:np.mean(v,axis=0) for i,v in a.items()}
    return result,by,anchors


def tests(by,comparisons):
    n=len(next(iter(by.values()))); signs=np.random.default_rng(42).choice([-1.,1.],size=(10000,n)); result={}
    for name,pairs in comparisons.items():
        out=[]
        for a,b,fields in pairs:
            for f in fields:
                col=FIELDS.index(f); d=by[a][:,col]-by[b][:,col]
                if not np.isfinite(d).all(): continue
                obs=float(d.mean()); p=float((1+np.count_nonzero(np.abs(signs@d/n)>=abs(obs)-1e-12))/10001)
                wins=int((d<0).sum() if f not in ('top1','top3') else (d>0).sum())
                out.append(dict(left=a,right=b,metric=f,delta=obs,p=p,wins=wins,n=n))
        running=0.
        for i,r in enumerate(sorted(out,key=lambda v:v['p'])):
            running=max(running,min(1.,r['p']*(len(out)-i))); r['holm_p']=running
        result[name]=out
    return result
