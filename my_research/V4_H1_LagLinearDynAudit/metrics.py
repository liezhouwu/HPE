"""Common subject-level pose metrics and reproducible paired tests."""
import numpy as np
from config import GEMINI, module

H=module('h1_readonly_eval',GEMINI/'UnifiedDualHeadRouter/eval_harness.py')


def median(x):
    # Modified Weiszfeld (handles a geometric median on a repeated observation).
    x=np.asarray(x,np.float64); y=x.mean(0)
    for _ in range(100):
        d=x-y; n=np.linalg.norm(d,axis=-1); valid=n>1e-12
        w=np.divide(1.,n,where=valid,out=np.zeros_like(n)); den=w.sum(0)
        grad=(w[...,None]*d).sum(0); g=np.linalg.norm(grad,axis=-1)
        shrink=1-np.divide((~valid).sum(0),g,where=g>0,out=np.ones_like(g)).clip(0,1)
        step=np.divide(grad,den[...,None],where=den[...,None]>0,out=np.zeros_like(grad))*shrink[...,None]
        y+=step
        if np.max(np.abs(step))<1e-7:break
    return y


def split(keys,room):
    fit=np.flatnonzero(keys[:,0]!=room); held=np.flatnonzero(keys[:,0]==room)
    assert not set(keys[fit,1])&set(keys[held,1]) and len(np.unique(keys[fit,0]))==2
    return fit,held


def temporal(x,mode,seed=42):
    # All transformations are on the last (time) axis and retain clip identity.
    if mode=='time_reverse': return x[...,::-1].copy()
    if mode=='half_roll': return np.roll(x,x.shape[-1]//2,axis=-1)
    if mode=='recording_frame_shuffle':
        rng=np.random.default_rng(seed); return np.stack([v[...,rng.permutation(v.shape[-1])] for v in x])
    if mode=='static_input_control': return np.broadcast_to(x.mean(-1,keepdims=True),x.shape).copy()
    raise ValueError(mode)


def pose_values(pred,gt,d=None,logits=None,labels=None,d_ref=None):
    # Historical PA alignment is per frame, padding the pelvis with zero.
    v=H.metric_arrays(pred,gt)
    if d is not None:
        target=gt[:,:,0]-gt[:,:,0].mean(1,keepdims=True); e=d-target
        v.update(d_root_err_mm=np.linalg.norm(e,axis=-1).mean(1),d_root_mse_xyz_mm2=(e**2).mean(1),
                 d_center_ref_mse_xyz_mm2=((target-d_ref)**2).mean(1),
                 d_center_ref_mm=np.linalg.norm(target-d_ref,axis=-1).mean(1))
    if logits is not None:
        rank=np.argsort(-logits,axis=1,kind='stable')
        v.update(top1=100*(rank[:,0]==labels),top3=100*(rank[:,:3]==labels[:,None]).any(1))
    return v


def aggregation(raw,keys):
    def group(ix):
        return {k:np.mean([v[ix&(keys[:,1]==s)].mean(0) for s in np.unique(keys[ix,1])],axis=0) for k,v in raw.items()}
    def tidy(d):
        z={k:(float(v) if np.ndim(v)==0 else v.tolist()) for k,v in d.items()}
        z['root_rmse_xyz_mm']=np.sqrt(d['root_mse_xyz_mm2']).tolist()
        if 'd_root_mse_xyz_mm2' in d:
            mse,ref=d['d_root_mse_xyz_mm2'],d['d_center_ref_mse_xyz_mm2']
            z.update(d_root_rmse_xyz_mm=np.sqrt(mse).tolist(),d_r2_xyz=[float(1-a/b) if b>0 else None for a,b in zip(mse,ref)],
                     d_root_gain_mm=float(d['d_center_ref_mm']-d['d_root_err_mm']))
        return z
    return {**{name:tidy(group((keys[:,0]==name) if name!='all' else np.ones(len(keys),bool))) for name in ('all',*np.unique(keys[:,0]).tolist())},
            'subjects':{s:tidy(group(keys[:,1]==s)) for s in np.unique(keys[:,1]).tolist()}}


def paired(data,contrasts):
    rows=[]
    for a,b,fields in contrasts:
        x,y=data[a]['subjects'],data[b]['subjects']; assert set(x)==set(y)
        n=len(x); signs=np.random.default_rng(42).choice((-1.,1.),size=(10000,n))
        for k in fields:
            if k not in next(iter(x.values())) or k not in next(iter(y.values())): continue
            ds=np.array([x[s][k]-y[s][k] for s in sorted(x)]); obs=float(ds.mean())
            p=float((1+np.count_nonzero(abs(signs@ds/n)>=abs(obs)-1e-12))/10001)
            rows.append(dict(left=a,right=b,metric=k,delta=obs,n=n,wins=int(np.sum(ds>0 if k in ('top1','top3') else ds<0)),raw_p=p))
    hi=0.
    for i,r in enumerate(sorted(rows,key=lambda r:r['raw_p'])):
        hi=max(hi,min(1.,r['raw_p']*(len(rows)-i))); r['holm_p']=hi
    return rows
